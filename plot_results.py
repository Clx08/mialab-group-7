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


def read_paired_scores(path, swap_white_grey=False):
    """Return a subject x tissue x condition array, pairing by ID, not row order."""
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
        return np.array([[[scores[subject, label, post] for post in (False, True)]
                          for label in TISSUES] for subject in subjects])
    except KeyError as error:
        raise ValueError(f"Missing subject/tissue/condition: {error.args[0]}") from error


def plot_scores(scores, post_name, registered=False):
    # Sort once by mean baseline Dice; both panels then use the same tissue order.
    order = np.argsort(-scores[:, :, 0].mean(axis=0), kind="stable")
    scores = scores[:, order, :]
    labels = [list(TISSUES.values())[i] for i in order]
    n, tissues, _ = scores.shape
    rows = np.arange(tissues)
    offsets = np.linspace(-0.08, 0.08, n) if n > 1 else np.zeros(1)
    fig, (absolute, change) = plt.subplots(1, 2, figsize=(11.6, 6.1),
                                          gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=.16, right=.88, bottom=.25, top=.76, wspace=.15)
    fig.text(.055, .94, "Tissue segmentation before and after " + post_name,
             fontsize=20, weight="bold", color=INK)
    context = (f"{n} validation subjects  |  Affine registration  |  Frozen 100-tree forest"
               if registered else f"{n} paired subjects")
    fig.text(.055, .885, context, fontsize=11, color="#4a606e")

    for ax, title in [(absolute, "3D Dice by tissue"), (change, "Within-subject change")]:
        ax.set_title(title, loc="left", fontsize=13, weight="bold", color=INK, pad=15)
        ax.set_ylim(tissues - .5, -.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e8ed", lw=.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b7c3ca")
        ax.tick_params(length=0, colors=INK, pad=5)
    for cond, (color, marker, shift) in enumerate(((RAW, "o", -.18), (POST, "s", .18))):
        values = scores[:, :, cond]
        absolute.boxplot([values[:, j] for j in rows], positions=rows + shift, vert=False,
                         widths=.25, patch_artist=True, manage_ticks=False, showfliers=False,
                         boxprops={"facecolor": color, "alpha": .19, "edgecolor": color},
                         medianprops={"color": color, "linewidth": 2},
                         whiskerprops={"color": color}, capprops={"color": color})
        for j in rows:
            absolute.scatter(values[:, j], j + shift + offsets, color=color, marker=marker,
                             s=20, zorder=3)
    absolute.set(yticks=rows, yticklabels=labels, xlim=(-.02, 1.02),
                 xticks=np.arange(0, 1.01, .2), xlabel="Dice coefficient")

    delta = scores[:, :, 1] - scores[:, :, 0]
    change.axvline(0, color="#8495a0", lw=1.2)
    low, high = min(0., delta.min()), max(0., delta.max())
    pad = max((high-low)*.11, .001)
    change.set_xlim(low-pad, high+pad)
    change.set(yticks=[], xlabel=f"Dice after {post_name} minus baseline Dice")
    change.xaxis.set_major_locator(MaxNLocator(nbins=5))
    change.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    change.text(1.06, 1.045, "Mean change", transform=change.transAxes, fontsize=9, color=INK)
    for j in rows:
        # Consistent vertical offsets reveal ties, including four identical zero gains.
        change.scatter(delta[:, j], j + offsets * 2.5, s=25, facecolor="white",
                       edgecolor=POST, linewidth=1.35, zorder=3)
        avg = delta[:, j].mean()
        change.scatter(avg, j, s=35, marker="D", color=INK, zorder=4)
        change.text(1.06, j, f"{avg:+.4f}" if avg else "0.0000",
                    transform=change.get_yaxis_transform(), va="center", color=INK, fontsize=10)
    handles = [Line2D([], [], ls="", marker=m, color=c, markerfacecolor=fill, label=name)
               for m, c, fill, name in [("o", RAW, RAW, "Baseline"), ("s", POST, POST, post_name),
                                         ("o", POST, "white", "Individual change"),
                                         ("D", INK, INK, "Mean change")]]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.045, .105), ncol=4,
               frameon=False, fontsize=10)
    fig.text(.055, .072, "Boxes span the middle 50%. The line marks the median. Each marker in a boxplot represents one subject.",
             fontsize=9, color="#4a606e")
    if registered:
        fig.text(.055, .035, "Exploratory validation scores on the four subjects used to select the filtering parameters.",
                 fontsize=9, color="#4a606e")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=VALIDATION,
                        help="Paired course-format CSV (default: frozen CCA validation run).")
    parser.add_argument("--output", type=Path, help="Output figure (PNG or PDF); default: dice_by_tissue.png beside CSV.")
    parser.add_argument("--post-label", help="Name of the post-processing method for a supplied CSV.")
    parser.add_argument("--swap-white-grey", action="store_true",
                        help="Correct an older course CSV that named tissue 1 GreyMatter and tissue 2 WhiteMatter.")
    args = parser.parse_args()
    registered = args.csv.resolve() == VALIDATION.resolve()
    if registered and not args.csv.is_file():
        parser.error("Run evaluate_registered_cca.py with the frozen model first to generate the Dice CSV.")
    method = args.post_label or ("CCA" if registered else "post-processing")
    if registered and args.swap_white_grey:
        parser.error("The frozen validation CSV already uses the correct tissue names.")
    fig = plot_scores(read_paired_scores(args.csv, args.swap_white_grey), method, registered)
    output = args.output or args.csv.with_name("dice_by_tissue.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight", pad_inches=.25)
    plt.close(fig)
    print(output.resolve())


if __name__ == "__main__":
    main()
