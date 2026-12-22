#!/usr/bin/env python3
"""
Renders the paper figures from tests/experiment_results.json.

    python tests/experiments.py     # first, to produce the numbers
    python tests/make_figures.py    # then this

Design choices, deliberately:
  - Okabe-Ito colours, validated colourblind-safe before use
  - every series also carries a non-colour encoding (hatch, line style,
    marker) so the figures survive greyscale printing
  - direct value labels rather than a dense grid
  - single y-axis per panel, no dual scales
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "experiment_results.json")
FIGDIR = os.path.join(HERE, "..", "figures")

BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
INK, MUTED = "#1a1a1a", "#666666"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

COND_LABEL = {"clean": "Clean", "noisy": "Noisy", "very_noisy": "Very noisy"}


def fig_performance(res, path):
    """Accuracy under degrading acoustic conditions — and the gap between
    recovering the right intents and producing the right data."""
    conds = ["clean", "noisy", "very_noisy"]
    f1 = [res["per_condition"][c]["intent_f1"] * 100 for c in conds]
    ex = [res["per_condition"][c]["execution_accuracy"] * 100 for c in conds]

    x = np.arange(len(conds))
    w = 0.36
    fig, ax = plt.subplots(figsize=(5.6, 3.0))

    b1 = ax.bar(x - w/2, f1, w, label="Intent F1", color=BLUE, edgecolor="white", linewidth=1.5)
    b2 = ax.bar(x + w/2, ex, w, label="Execution accuracy", color=ORANGE,
                edgecolor="white", linewidth=1.5, hatch="///")

    for bars in (b1, b2):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.0f}",
                        (bar.get_x() + bar.get_width()/2, bar.get_height()),
                        textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=8, color=INK)

    ax.set_xticks(x, [COND_LABEL[c] for c in conds])
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color="#e8e8e8", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), borderaxespad=0)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_ablation(res, path):
    """Does acoustic confidence add anything over lexical features alone?
    ROC from out-of-fold predictions, so this is held-out performance."""
    y = np.array(res["ablation"]["labels"])
    fig, ax = plt.subplots(figsize=(4.2, 3.4))

    specs = [
        ("lexical_only", "Lexical only", BLUE, "--", "o"),
        ("acoustic_plus_lexical", "Acoustic + lexical", ORANGE, "-", "s"),
    ]
    for key, label, color, ls, marker in specs:
        p = np.array(res["ablation"][key]["oof_predictions"])
        fpr, tpr, _ = roc_curve(y, p)
        a = auc(fpr, tpr)
        ax.plot(fpr, tpr, ls, color=color, linewidth=2, marker=marker,
                markersize=4, markevery=max(len(fpr)//8, 1),
                label=f"{label} (AUC {a:.2f})")

    ax.plot([0, 1], [0, 1], ":", color=MUTED, linewidth=1, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(color="#e8e8e8", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_threshold(res, path):
    """The escalation trade-off: silent failures fall as the threshold
    rises, false escalations climb."""
    sweep = res["threshold_sweep"]["sweep"]
    t = [r["threshold"] for r in sweep]
    silent = [r["silent_failures"] for r in sweep]
    false_esc = [r["false_escalations"] for r in sweep]
    chosen = res["threshold_sweep"]["min_total_error_threshold"]

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.plot(t, silent, "-", color=ORANGE, linewidth=2, marker="s", markersize=4,
            label="Silent failures (wrong data, reported OK)")
    ax.plot(t, false_esc, "--", color=BLUE, linewidth=2, marker="o", markersize=4,
            label="False escalations (Tier A would have worked)")

    ax.axvline(chosen, color=MUTED, linestyle=":", linewidth=1.2)
    ax.annotate(f"operating point\n$\\tau$ = {chosen}", (chosen, max(silent) * 0.72),
                xytext=(6, 0), textcoords="offset points",
                fontsize=8, color=INK)

    ax.set_xlabel(r"Routing threshold $\tau$")
    ax.set_ylabel("Commands (of 69)")
    ax.grid(color="#e8e8e8", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    res = json.load(open(RESULTS))
    os.makedirs(FIGDIR, exist_ok=True)

    jobs = [
        ("fig3_performance.png", fig_performance),
        ("fig4_ablation.png", fig_ablation),
        ("fig5_threshold.png", fig_threshold),
    ]
    for name, fn in jobs:
        path = os.path.join(FIGDIR, name)
        fn(res, path)
        print(f"wrote {os.path.abspath(path)}")


if __name__ == "__main__":
    main()
