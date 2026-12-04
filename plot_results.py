import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main(results_file=None):
    if results_file is None:
        results_dir = Path(__file__).resolve().parent / "mia-result"
        results_file = results_dir / "results.csv"
        if not results_file.is_file():
            results_file = max(results_dir.glob("????-??-??-??-??-??/results.csv"), default=results_file)

    with results_file.open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file, delimiter=";"))
    if not rows:
        raise ValueError(f"No Dice scores in {results_file}")

    labels = list(dict.fromkeys(row["LABEL"] for row in rows))
    scores_by_method = {}
    for row in rows:
        method = row.get("METHOD")
        if method is None:
            method = "Post-processed" if row["SUBJECT"].endswith("-PP") else "Raw"
        scores = scores_by_method.setdefault(method, {})
        scores.setdefault(row["LABEL"], []).append(float(row["DICE"]))

    _, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    positions = np.arange(len(labels))
    width = 0.8 / len(scores_by_method)
    handles = []
    for i, (method, scores) in enumerate(scores_by_method.items()):
        label_indices = [index for index, label in enumerate(labels) if label in scores]
        offset = width * (i - (len(scores_by_method) - 1) / 2)
        centers = positions[label_indices] + offset
        distributions = [scores[labels[index]] for index in label_indices]
        color = f"C{i % 10}"
        violins = ax.violinplot(
            distributions, positions=centers, widths=width * 0.85,
            showmedians=True, showextrema=False,
        )
        for body in violins["bodies"]:
            body.set(facecolor=color, edgecolor=color, alpha=0.35)
        violins["cmedians"].set(color=color, linewidth=1.5)
        for center, values in zip(centers, distributions):
            ax.scatter(np.full(len(values), center), values, s=18, color=color,
                       edgecolors="white", linewidths=0.5, zorder=3)
        violins["bodies"][0].set_label(method)
        handles.append(violins["bodies"][0])

    ax.set_xticks(positions, labels)
    ax.set_ylabel("Dice coefficient")
    ax.set_ylim(0, 1)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(handles=handles, loc="lower right")
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Draw grouped violin plots of Dice coefficients.")
    parser.add_argument("results_file", type=Path, nargs="?", help="Path to results.csv.")
    main(parser.parse_args().results_file)
