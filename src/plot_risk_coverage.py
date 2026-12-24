"""Figure for RQ4: risk-coverage curves of SelectLAT, SelectLAT+T, and BayesLAT in the four RQ1 settings.

Reads the per-task outputs written by run_folds.py and writes figures/rq4-risk-coverage.pdf. Every fold of a setting
has the same number of test tasks, so the curves are averaged point by point over folds, and the area under each
averaged curve equals the mean AURC over folds.
Usage: python src/plot_risk_coverage.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common import FIGURES_DIR, RESULTS_DIR
from metrics import risk_curve

SETTINGS = [("Qwen, HumanEval", "Qwen2.5-Coder-7B-Instruct_humaneval"),
            ("Llama, HumanEval", "Llama-3.2-3B-Instruct_humaneval"),
            ("Qwen, BigCodeBench", "Qwen2.5-Coder-7B-Instruct_bigcodebench_n15"),
            ("Llama, BigCodeBench", "Llama-3.2-3B-Instruct_bigcodebench_n15")]
# (method, color, line style, outputs are probabilities)
METHODS = [("SelectLAT", "#9c9c9c", ":", False), ("SelectLAT+T", "#f47230", "-", True),
           ("BayesLAT", "#257de0", "-", True)]
TEXT, GRID = "#333333", "#e0e0e0"


def main():
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.edgecolor": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.1), sharex=True, sharey=True)
    for idx, (ax, (title, stem)) in enumerate(zip(axes.flat, SETTINGS)):
        dump = json.loads((RESULTS_DIR / f"outputs_{stem}.json").read_text())
        for method, color, style, prob in METHODS:
            curves = np.array([risk_curve(e["outputs"], e["labels"], prob)
                               for e in sorted(dump[method], key=lambda e: e["fold"])])
            mean = curves.mean(0)
            cov = np.arange(1, curves.shape[1] + 1) / curves.shape[1]
            print(f"{title:20s} {method:12s} AURC {100 * mean.mean():.1f}")
            ax.plot(100 * cov, 100 * mean, color=color, linestyle=style, linewidth=1.5 if prob else 1.2)
        ax.set_title(title, fontsize=7, color=TEXT)
        if idx >= 2:
            ax.set_xlabel("Coverage (%)")
        if idx % 2 == 0:
            ax.set_ylabel("Risk (%) $\\leftarrow$")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 65)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    handles = [Line2D([], [], color=c, linestyle=s, linewidth=1.5 if p else 1.2, label=m) for m, c, s, p in METHODS]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.6, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.6, h_pad=0.6)
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / "rq4-risk-coverage.pdf", bbox_inches="tight")
    print("wrote", FIGURES_DIR / "rq4-risk-coverage.pdf")


if __name__ == "__main__":
    main()
