"""C4: paper figures (300 dpi PNG + the CSV behind each) in results/figures/.

    python scripts/make_figures_p3.py e5b        # feature distributions (Svarah vs SLURP)
    python scripts/make_figures_p3.py e1         # ROC + reliability per corpus (needs cache/router_preds)
    python scripts/make_figures_p3.py e5a        # SNR / reverb curves (needs results/E5/snr.csv)
    python scripts/make_figures_p3.py e4 [SRC DEST]  # E4 cost curve (needs results/E4/; SRC/DEST for tests)

Plain styling (the paper restyles). Colour: reference categorical palette in fixed order,
validated (scripts/validate_palette.js: all checks pass; three slots < 3:1 contrast, so every
series also gets a direct label and its own line style, and the CSV is the table view).
R3 / R3nolp curves are averaged over their 5 seeds (never a single seed).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # fixed order, validated
STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MODELS = ["R0", "R1", "R2", "R3", "R3nolp"]
LABELS = {"R0": "R0 lexical", "R1": "R1 +global", "R2": "R2 +aligned", "R3": "R3 +CNN",
          "R3nolp": "R3 no log-p"}


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name, df, folder=None):
    folder = Path(folder) if folder else FIG
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    df.to_csv(folder / f"{name}.csv", index=False)
    plt.close(fig)
    print("wrote", folder / f"{name}.png")


def fig_e5b():
    h = pd.read_csv(ROOT / "results" / "E5" / "accent_hist.csv")
    groups = ["svarah", "slurp_test_headset", "slurp_test_far_field"]
    names = {"svarah": "Svarah (Indian English)", "slurp_test_headset": "SLURP headset",
             "slurp_test_far_field": "SLURP far-field"}
    feats = [("avg_lp", "mean log-prob (avg_lp)"), ("min_lp", "min word log-prob (min_lp)"),
             ("p_ns", "no-speech prob (p_ns)")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
    for ax, (f, lab) in zip(axes, feats):
        for k, g in enumerate(groups):
            d = h[(h.group == g) & (h.feature == f)]
            x = (d.bin_lo + d.bin_hi) / 2
            ax.plot(x, d.share, color=PALETTE[k], linestyle=STYLES[k], linewidth=2, label=names[g])
        style(ax, lab, lab.split(" (")[0], "share of clips")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    save(fig, "E5b_feature_distributions", h[h.group.isin(groups)])


def mean_roc(y, raws, grid):
    from sklearn.metrics import roc_curve
    tprs = []
    for r in raws:
        fpr, tpr, _ = roc_curve(y, r)
        tprs.append(np.interp(grid, fpr, tpr))
    return np.mean(tprs, axis=0)


def mean_reliability(y, ss, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for b in range(bins):
        mp, fp, n = [], [], []
        for s in ss:
            idx = np.clip(np.digitize(s, edges[1:-1]), 0, bins - 1) == b
            if idx.any():
                mp.append(s[idx].mean())
                fp.append(y[idx].mean())
                n.append(idx.sum())
        if mp:
            rows.append((b, float(np.mean(mp)), float(np.mean(fp)), float(np.mean(n))))
    return rows


def fig_e1():
    grid = np.linspace(0, 1, 201)
    for corpus in ("slurp", "timers", "stop"):
        p = ROOT / "cache" / "router_preds" / f"{corpus}_brief.parquet"
        if not p.exists():
            print("missing", p)
            continue
        df = pd.read_parquet(p)
        roc_rows, rel_rows = [], []
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
        for k, m in enumerate(MODELS):
            g = df[df.model == m]
            if g.empty:
                continue
            seeds = sorted(g.seed.unique())
            per = [g[g.seed == s].sort_values("id") for s in seeds]
            y = per[0].y_exec.to_numpy()
            tpr = mean_roc(y, [q.raw.to_numpy() for q in per], grid)
            a1.plot(grid, tpr, color=PALETTE[k], linestyle=STYLES[k], linewidth=2, label=LABELS[m])
            roc_rows += [{"model": m, "n_seeds": len(seeds), "fpr": f, "tpr": t} for f, t in zip(grid, tpr)]
            rel = mean_reliability(y, [q.s.to_numpy() for q in per])
            a2.plot([r[1] for r in rel], [r[2] for r in rel], color=PALETTE[k], linestyle=STYLES[k],
                    linewidth=2, marker="o", markersize=4, label=LABELS[m])
            rel_rows += [{"model": m, "n_seeds": len(seeds), "bin": r[0], "mean_pred": r[1], "frac_pos": r[2],
                          "mean_n": r[3]} for r in rel]
        for ax in (a1, a2):
            ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":")
        style(a1, f"ROC, {corpus} test (y_exec)", "false positive rate", "true positive rate")
        style(a2, f"Reliability, {corpus} test", "mean calibrated score", "observed y_exec rate")
        a1.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
        save(fig, f"E1_roc_reliability_{corpus}", pd.concat([pd.DataFrame(roc_rows).assign(panel="roc"),
                                                              pd.DataFrame(rel_rows).assign(panel="reliability")]))


def fig_e5a():
    d = pd.read_csv(ROOT / "results" / "E5" / "snr.csv")
    snr = ["clean", "snr20", "snr10", "snr5", "snr0"]
    xl = ["clean", "20 dB", "10 dB", "5 dB", "0 dB", "reverb"]
    x, xr = np.arange(len(snr)), len(snr) + 0.4          # reverb is a separate condition, not the next SNR
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    w = d.drop_duplicates("condition").set_index("condition")
    axes[0].plot(x, w.loc[snr].wer * 100, color=PALETTE[0], linewidth=2, marker="o", markersize=5)
    axes[0].plot([xr], [w.loc["rir"].wer * 100], color=PALETTE[0], marker="s", markersize=6, linestyle="none")
    style(axes[0], "WER (1,000 SLURP test clips)", "condition", "WER (%)")
    handles = []
    for k, m in enumerate(MODELS[:4]):
        g = d[d.model == m].set_index("condition")
        (h,) = axes[1].plot(x, g.loc[snr].auc, color=PALETTE[k], linestyle=STYLES[k], linewidth=2, marker="o",
                            markersize=5, label=LABELS[m] + (" (5-seed mean)" if m == "R3" else ""))
        axes[1].plot([xr], [g.loc["rir"].auc], color=PALETTE[k], marker="s", markersize=6, linestyle="none")
        axes[2].plot(x, g.loc[snr].risk_silent_failure_rate * 100, color=PALETTE[k], linestyle=STYLES[k],
                     linewidth=2, marker="o", markersize=5)
        axes[2].plot([xr], [g.loc["rir"].risk_silent_failure_rate * 100], color=PALETTE[k], marker="s",
                     markersize=6, linestyle="none")
        handles.append(h)
    style(axes[1], "Router AUC (not retrained)", "condition", "AUC")
    style(axes[2], "Silent failures at risk tau", "condition", "% of routed clips")
    for ax in axes:
        ax.set_xticks(list(x) + [xr])
        ax.set_xticklabels(xl, fontsize=8)
        ax.axvline(len(snr) - 0.3, color=GRID, linewidth=1)
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8, labelcolor=INK,
               bbox_to_anchor=(0.5, -0.13))
    save(fig, "E5a_snr_curves", d)


def fig_e4(src=None, folder=None):
    """Cost curve on the 600-clip Tier B sample: global tau swept 0..1 (lines); the calibration
    operating points at c_sf = 5 marked (circle = global tau, square = risk tau). R3 = 5-seed mean."""
    src = Path(src) if src else ROOT / "results" / "E4"
    c = pd.read_csv(src / "cost_curve.csv")
    s = pd.read_csv(src / "summary.csv")
    c = c[(c.clip_set == 600) & (c.tierb_condition == "main")]
    s = s[(s.clip_set == 600) & (s.tierb_condition == "main")]
    ops = s[(s.c_sf == 5.0) & s.policy.isin(["global", "risk"])]
    stp = src / "system_tau_test.csv"          # E4 option 2: tau chosen on calibration with Tier B's answers
    sys_ops = None
    if stp.exists():
        st = pd.read_csv(stp)
        sys_ops = st[(st.rule == "system") & (st.c_sf == 5.0)]
    series = [("R2", "3B"), ("R2", "7B"), ("R3", "3B"), ("R3", "7B")]
    panels = [("escalated", "sys_exec", "System y_exec", "escalation rate", "system y_exec"),
              ("escalated", "wrong_exec", "Wrong executions", "escalation rate", "share of commands"),
              ("mean_latency_s", "sys_exec", "y_exec vs mean latency", "mean latency per command (s)", "system y_exec")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    handles = []
    for k, (router, llm) in enumerate(series):
        g = c[(c.router == router) & (c.llm == llm)].sort_values("tau")
        o = ops[(ops.router == router) & (ops.llm == llm)].set_index("policy")
        for ax, (xk, yk, *_rest) in zip(axes, panels):
            (h,) = ax.plot(g[xk], g[yk], color=PALETTE[k], linestyle=STYLES[k], linewidth=2,
                           label=f"{router} router + {llm} LLM" + (" (R3: 5-seed mean)" if router == "R3" and llm == "7B" else ""))
            for pol, mk in (("global", "o"), ("risk", "s")):
                if pol in o.index:
                    ax.plot([o.loc[pol, xk]], [o.loc[pol, yk]], color=PALETTE[k], marker=mk, markersize=7,
                            markeredgecolor="white", markeredgewidth=1.2, linestyle="none")
            if sys_ops is not None:
                so = sys_ops[(sys_ops.router == router) & (sys_ops.llm == llm)].set_index("policy")
                for pol, mk in (("global", "^"), ("risk", "v")):
                    if pol in so.index:
                        ax.plot([so.loc[pol, xk]], [so.loc[pol, yk]], color=PALETTE[k], marker=mk, markersize=8,
                                markeredgecolor=INK, markeredgewidth=0.8, linestyle="none")
        handles.append(h)
    for ax, (_x, _y, title, xl, yl) in zip(axes, panels):
        style(ax, title, xl, yl)
    from matplotlib.lines import Line2D
    handles += [Line2D([], [], color=MUTED, marker="o", linestyle="none", label="calibration tau, global (c_sf = 5)"),
                Line2D([], [], color=MUTED, marker="s", linestyle="none", label="calibration tau, per risk class")]
    if sys_ops is not None:
        handles += [Line2D([], [], color=MUTED, marker="^", markeredgecolor=INK, linestyle="none",
                           label="system tau (calibration + Tier B), global"),
                    Line2D([], [], color=MUTED, marker="v", markeredgecolor=INK, linestyle="none",
                           label="system tau (calibration + Tier B), per risk class")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8, labelcolor=INK,
               bbox_to_anchor=(0.5, -0.25))
    parts = [c.assign(kind="curve_global_tau"), ops.assign(kind="operating_point_c_sf5")]
    if sys_ops is not None:
        parts.append(sys_ops.assign(kind="system_tau_point_c_sf5"))
    out = pd.concat(parts, ignore_index=True)
    save(fig, "E4_cost_curve", out, folder)


if __name__ == "__main__":
    if sys.argv[1] == "e4":
        fig_e4(*(sys.argv[2:3] or [None]), *(sys.argv[3:4]))
    else:
        {"e5b": fig_e5b, "e1": fig_e1, "e5a": fig_e5a}[sys.argv[1]]()
