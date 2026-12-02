"""Plot paired tissue Dice scores from a MIA Lab results.csv."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np


ROOT = Path(__file__).resolve().parent
VALIDATION = ROOT / "mia-result" / "registered-validation" / "results.csv"
TISSUES = {
    "WhiteMatter": "White matter",
    "GreyMatter": "Grey matter",
    "Hippocampus": "Hippocampus",
    "Amygdala": "Amygdala",
    "Thalamus": "Thalamus",
}
RAW = "#355a82"
POST = "#b65421"
INK = "#1e3545"


def read_subject_scores(path, swap_white_grey=False):
    """Return subject IDs and their tissue x condition scores, paired by ID."""
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        if not {"SUBJECT", "LABEL", "DICE"}.issubset(reader.fieldnames or []):
            raise ValueError("Expected a semicolon-separated SUBJECT;LABEL;DICE results.csv.")
        for row in reader:
            subject, label = row["SUBJECT"].strip(), row["LABEL"].strip()
            if swap_white_grey:
                label = {"WhiteMatter": "GreyMatter", "GreyMatter": "WhiteMatter"}.get(label, label)
            post = subject.endswith("-PP")
            subject = subject[:-3] if post else subject
            key = (subject, label, post)
            score = float(row["DICE"])
            if not subject or label not in TISSUES or key in scores or not 0 <= score <= 1:
                raise ValueError(f"Invalid subject, tissue, duplicate or Dice on line {reader.line_num}: {row}")
            scores[key] = score

    subjects = sorted({subject for subject, _, _ in scores})
    if not subjects:
        raise ValueError("No subject scores found.")
    try:
        return subjects, np.array([[[scores[subject, label, post] for post in (False, True)]
                          for label in TISSUES] for subject in subjects])
    except KeyError as error:
        raise ValueError(f"Missing subject/tissue/condition: {error.args[0]}") from error


def read_paired_scores(path, swap_white_grey=False):
    return read_subject_scores(path, swap_white_grey)[1]


def plot_scores(scores, post_name, registered=False):
    order = np.argsort(-scores[:, :, 0].mean(axis=0), kind="stable")
    scores = scores[:, order, :]
    tissue_names = np.array(list(TISSUES.values()))[order]
    n = len(scores)
    x = np.arange(len(order))
    jitter = np.linspace(-.065, .065, n) if n > 1 else np.zeros(1)
    fig, (absolute, change) = plt.subplots(2, 1, sharex=True, figsize=(7.8, 8.6),
                                          gridspec_kw={"height_ratios": [1.18, 1]})
    fig.subplots_adjust(left=.13, right=.97, top=.80, bottom=.13, hspace=.30)
    fig.text(.09, .945, "Tissue segmentation before and after " + post_name,
             fontsize=19, weight="bold", color=INK)
    context = (f"{n} validation subjects   ·   Native-space Dice   ·   Registered 100-tree forest"
               if registered else f"{n} paired subjects")
    fig.text(.09, .91, context, fontsize=10, color="#526473")
    for ax in (absolute, change):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dee5e9", lw=.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b7c3ca")
        ax.tick_params(length=0, colors=INK, pad=5)
    for i, (color, marker, shift) in enumerate(((RAW, "o", -.18), (POST, "s", .18))):
        values = scores[:, :, i]
        absolute.boxplot(values, positions=x+shift, widths=.27, patch_artist=True,
                         manage_ticks=False, showfliers=False,
                         boxprops={"facecolor":color, "alpha":.2, "edgecolor":color},
                         medianprops={"color":color, "linewidth":2},
                         whiskerprops={"color":color}, capprops={"color":color})
        for j in x:
            absolute.scatter(j+shift+jitter, values[:, j], s=20, c=color, marker=marker, zorder=3)
    absolute.set(ylim=(-.015, 1.015), yticks=np.arange(0, 1.01, .2), ylabel="3D Dice")
    absolute.set_title("Segmentation accuracy", loc="left", fontsize=13, weight="bold", color=INK)
    delta = scores[:, :, 1] - scores[:, :, 0]
    means = delta.mean(axis=0)
    low, high = min(0., delta.min()), max(0., delta.max())
    pad = max((high-low)*.15, .001)
    change.set_ylim(low-pad, high+pad)
    change.axhline(0, color="#83939d", lw=1)
    for j in x:
        change.scatter(j+2*jitter, delta[:, j], facecolors="white", edgecolors=POST,
                       s=28, linewidths=1.3, zorder=3)
        change.scatter(j, means[j], marker="D", s=36, color=INK, zorder=4)
    change.set(xticks=x, xticklabels=tissue_names, xlim=(-.53, len(x)-.47), ylabel="Change in Dice")
    absolute.tick_params(axis="x", labelbottom=True)
    change.yaxis.set_major_locator(MaxNLocator(nbins=5))
    change.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    change.set_title("Paired change by subject", loc="left", fontsize=13, weight="bold", color=INK)
    handles = [Line2D([], [], ls="", marker=m, color=c, markerfacecolor=f, label=name)
               for m,c,f,name in [("o", RAW, RAW, "Baseline"), ("s", POST, POST, post_name),
                                  ("o", POST, "white", "Individual change"), ("D", INK, INK, "Mean change")]]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.075,.864), ncol=4,
               frameon=False, columnspacing=1.5, fontsize=9)
    fig.text(.09,.060,"Each point represents one subject. Boxes show the median and middle 50%.",
             fontsize=9, color="#526473")
    if registered:
        fig.text(.09,.036,"Filtering parameters were selected on these four validation subjects.",
                 fontsize=9, color="#526473")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=VALIDATION,
                        help="Paired course-format CSV (default: frozen CCA validation run).")
    parser.add_argument("--output", type=Path, help="Output figure (PNG or PDF); default: dice_by_tissue.png beside CSV.")
    parser.add_argument("--post-label", help="Name of the post-processing method for a supplied CSV.")
    parser.add_argument("--segmentations", action="store_true",
                        help="Save all-tissue MRI overlays for the highest and lowest subject mean post-CCA Dice.")
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data", help="Course data root for MRI overlays.")
    parser.add_argument("--raw-dir", type=Path, help="Optional directory of saved validation atlas-space raw masks.")
    parser.add_argument("--config", type=Path, help="Preset used to produce the CSV (default: registered CCA).")
    parser.add_argument("--swap-white-grey", action="store_true",
                        help="Correct an older course CSV that named tissue 1 GreyMatter and tissue 2 WhiteMatter.")
    args = parser.parse_args()
    registered = args.csv.resolve() == VALIDATION.resolve()
    if registered and not args.csv.is_file():
        parser.error("Run evaluate_registered_cca.py with the frozen model first to generate the Dice CSV.")
    method = args.post_label or ("CCA" if registered else "post-processing")
    if registered and args.swap_white_grey:
        parser.error("The frozen validation CSV already uses the correct tissue names.")
    subjects, scores = read_subject_scores(args.csv, args.swap_white_grey)
    fig = plot_scores(scores, method, registered)
    output = args.output or args.csv.with_name("dice_by_tissue.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight", pad_inches=.25)
    plt.close(fig)
    print(output.resolve())
    if args.segmentations:
        from segmentation_examples import save_examples
        save_examples(subjects, list(TISSUES), scores, args.data, output.parent,
                      args.raw_dir, args.config, csv_path=args.csv)


if __name__ == "__main__":
    main()
