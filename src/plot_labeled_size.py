"""Figure for RQ2: top-1 accuracy as a function of the labeled set size n (mean, standard deviation, worst split).

Reads results/labeled_size_Qwen2.5-Coder-7B-Instruct_<bench>.json and writes figures/rq2-labeled-size.pdf.
Usage: python src/plot_labeled_size.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common import FIGURES_DIR, RESULTS_DIR

MODEL = "Qwen2.5-Coder-7B-Instruct"
BENCHES = {"HumanEval": "humaneval", "BigCodeBench": "bigcodebench"}
SIZES = [5, 10, 15, 20, 25]
METHODS = [("SelectLAT", "#f47230", "s"), ("BayesLAT", "#257de0", "o")]
TEXT, GRID = "#333333", "#e0e0e0"


def main():
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.edgecolor": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.85), sharey=True)
    for ax, (title, bench) in zip(axes, BENCHES.items()):
        runs = json.loads((RESULTS_DIR / f"labeled_size_{MODEL}_{bench}.json").read_text())
        for method, color, marker in METHODS:
            acc = np.array([[100 * s[method] for s in runs[str(n)]] for n in SIZES])
            mean, std, worst = acc.mean(1), acc.std(1), acc.min(1)
            print(f"{title:12s} {method:9s} " + "  ".join(f"n={n}: {m:.1f} ± {s:.1f} (min {w:.1f})"
                                                          for n, m, s, w in zip(SIZES, mean, std, worst)))
            ax.fill_between(SIZES, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)
            ax.plot(SIZES, mean, color=color, linewidth=1.5, marker=marker, markersize=3.5)
            ax.plot(SIZES, worst, color=color, linewidth=1.0, linestyle="--", marker=marker, markersize=2.5,
                    markerfacecolor="white")
        ax.set_title(title, fontsize=7, color=TEXT)
        ax.set_xticks(SIZES)
        ax.set_xlabel("Labeled set size $n$")
        ax.set_ylim(0, 80)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Top-1 accuracy (%) $\\rightarrow$")
    handles = [Line2D([], [], color=c, marker=m, markersize=3.5, linewidth=1.5, label=l) for l, c, m in METHODS]
    handles += [Line2D([], [], color=TEXT, linewidth=1.5, label="Mean $\\pm$ std"),
                Line2D([], [], color=TEXT, linewidth=1.0, linestyle="--", label="Worst split")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, 1.02), handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / "rq2-labeled-size.pdf", bbox_inches="tight")
    print("wrote", FIGURES_DIR / "rq2-labeled-size.pdf")


if __name__ == "__main__":
    main()
