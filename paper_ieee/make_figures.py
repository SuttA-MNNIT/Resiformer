"""Generate publication-grade IEEE Transactions figures from verified 3-seed evidence."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(r"C:\Users\Ravi\Downloads\GERD")
EVID = ROOT / "ResiFormer" / "evidence"
FIGS = ROOT / "paper_ieee" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)


def _suite_dir(suite, seed):
    if seed == 42:
        return EVID / {"skab8": "skab", "skab20": "skab_full", "hai": "hai", "swat": "swat"}[suite]
    return EVID / f"{suite}_seed{seed}"

# Clean IEEE Transactions styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PALETTE = {
    "resi_weighted": "#005AB5",
    "resi_plain": "#4A90D9",
    "no_attention": "#E69F00",
    "no_spatial": "#009E73",
    "no_drift": "#D55E00",
    "anomaly_transformer": "#CC79A7",
    "two_pass": "#7B3294",
    "sensor_graph": "#A6761D",
    "usad": "#666666",
    "autoencoder": "#2CA02C",
    "iforest": "#8C564B",
    "ocsvm": "#17BECF",
}

LABELS = {
    "resi_weighted": "ResiFormer (Full)",
    "resi_plain": "ResiFormer (Plain)",
    "no_attention": "w/o Attention",
    "no_spatial": "w/o Spatial W_sp",
    "no_drift": "w/o Drift Gate",
    "anomaly_transformer": "AnomalyTrans.",
    "two_pass": "TranAD",
    "sensor_graph": "GDN",
    "usad": "USAD",
    "autoencoder": "WindowAE",
    "iforest": "IsoForest",
    "ocsvm": "OC-SVM",
}


def _box(ax, x, y, w, h, text, fc="#EEF4FB", ec="#1D4E89", lw=1.0, fontsize=7.3, bold=False):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text, ha="center", va="center",
        fontsize=fontsize, fontweight="bold" if bold else "normal", color="#111111", zorder=4
    )


def _arrow(ax, x1, y1, x2, y2, color="#333333", ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=color, linewidth=0.95, linestyle=ls, zorder=2
    )
    ax.add_patch(arr)


def fig1_architecture():
    fig, ax = plt.subplots(figsize=(7.16, 3.05))
    ax.set_xlim(-0.015, 1.02)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Input & Drift Gate
    _box(ax, 0.01, 0.38, 0.125, 0.24, "Scaled Window\n$X_t \\in \\mathbb{R}^{T \\times C}$\n($T=16$)", fc="#F4F6F9", ec="#4A5568", bold=True)
    _box(ax, 0.165, 0.38, 0.145, 0.24, "Drift-Stabilized\nInput Gate\n$g_j = e^{-2.5\\delta_j^2}$\n$X_g = \\sqrt{g} \\odot X$", fc="#FFF4E6", ec="#D97706")
    _arrow(ax, 0.135, 0.50, 0.165, 0.50)

    # Top path: Causal MSA Encoder
    _box(ax, 0.345, 0.62, 0.18, 0.30, "Fused-QKV Causal\nPre-LN MSA + FFN\n($d_m=16, h=2$)\nOutputs $H, \\bar{A}$", fc="#E8F1FA", ec="#005AB5", bold=True)
    _arrow(ax, 0.31, 0.55, 0.345, 0.75)

    # Top-right: Latent Bottleneck
    _box(ax, 0.56, 0.68, 0.155, 0.24, "Latent Bottleneck\n($K=2, d_{\\mathrm{bot}}=6$)\n+ Positional Decode\n$\\hat{X}_{\\mathrm{temp}}$", fc="#E8F1FA", ec="#005AB5")
    _arrow(ax, 0.525, 0.79, 0.56, 0.79)

    # Middle path: Dynamics head
    _box(ax, 0.56, 0.38, 0.155, 0.22, "Causal 1-Step\nDynamics Head\n$h_{T-1} \\rightarrow \\hat{x}_{\\mathrm{dyn},T}$", fc="#F3E8FF", ec="#7B3294")
    _arrow(ax, 0.525, 0.68, 0.56, 0.51)

    # Bottom path: Zero-diagonal Spatial Precision
    _box(ax, 0.345, 0.10, 0.18, 0.24, "Zero-Diagonal\nSpatial Precision\n$\\hat{X}_{\\mathrm{sp}} = X_g(W_{\\mathrm{sp}} \\odot M)$\n($M_{ii}=0$)", fc="#E6F7F1", ec="#009E73")
    _arrow(ax, 0.31, 0.43, 0.345, 0.23)

    # Sigmoid Fusion Gate
    _box(ax, 0.56, 0.10, 0.155, 0.22, "Sigmoid Gate Fusion\n$\\hat{X}_{\\mathrm{st}} = \\sigma(\\alpha)\\hat{X}_{\\mathrm{temp}}$\n$+(1-\\sigma(\\alpha))\\hat{X}_{\\mathrm{sp}}$", fc="#E6F7F1", ec="#009E73")
    _arrow(ax, 0.525, 0.21, 0.56, 0.21)
    _arrow(ax, 0.637, 0.68, 0.637, 0.32, ls="--", color="#005AB5")

    # Calibrated Dual-Head Residuals & Log-Damped Subsystem Aggregation
    _box(ax, 0.745, 0.41, 0.245, 0.49, "Attention-Weighted\nDual-Head Residuals\n$r_{\\mathrm{st}} = (\\sum_\\tau \\bar{A}_{T,\\tau} e_{\\mathrm{st},\\tau} / s_{\\mathrm{st}}) \\odot g$\n$r_{\\mathrm{dy}} = [e_{\\mathrm{dy}}/s_{\\mathrm{dy}} - 1.5]_0^8 \\odot g$\n$r = r_{\\mathrm{st}} + 0.15\\,r_{\\mathrm{dy}}$", fc="#FEF2F2", ec="#B91C1C", fontsize=6.9)
    _arrow(ax, 0.715, 0.22, 0.745, 0.54)
    _arrow(ax, 0.715, 0.49, 0.745, 0.62)
    _arrow(ax, 0.525, 0.87, 0.745, 0.80, ls=":", color="#005AB5")

    _box(ax, 0.745, 0.08, 0.245, 0.27, "Log-Damped Subsystem\nScore Aggregation\n$w_j \\propto 1 + \\log(1 + r_j)$\n$S_t = \\sum_j w_j r_j > \\tau_{0.99}$", fc="#005AB5", ec="#003D7A", fontsize=7.0, bold=True)
    # White text for final output box
    ax.texts[-1].set_color("white")
    _arrow(ax, 0.867, 0.41, 0.867, 0.35)

    # Footer note inside figure
    ax.text(
        0.50, 0.015,
        "Unified branch-free inference graph: identical forward() and score() execute across SKAB, HAI 21.03, and SWaT; drift gate $g$, scales $(s_{\\mathrm{st}}, s_{\\mathrm{dy}})$, and threshold $\\tau_{0.99}$ are strictly unsupervised.",
        ha="center", va="bottom", fontsize=6.6, style="italic", color="#444444"
    )
    fig.tight_layout(pad=0.2)
    fig.savefig(FIGS / "fig1_architecture.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig1_architecture.png", bbox_inches="tight")
    plt.close(fig)


def fig2_ablation(summary):
    suites = [
        ("skab8", "SKAB-8 (8 ch, 3 events)"),
        ("skab20", "SKAB-20 (8 ch, 7 events)"),
        ("hai", "Full HAI 21.03 (79 ch, 38 events)"),
        ("swat", "SWaT (44 ch, 35 events)"),
    ]
    variants = ["resi_weighted", "resi_plain", "no_attention", "no_spatial", "no_drift"]
    xlabels = ["Full", "Plain", "w/o Attn", "w/o W_sp", "w/o Drift"]

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.4), sharey=False)
    x = np.arange(len(variants))
    w = 0.36

    for ax, (suite, title) in zip(axes.flat, suites):
        sub = summary[summary["suite"] == suite].set_index("model")
        f1_m = [sub.loc[v, "f1_mean"] for v in variants]
        f1_s = [sub.loc[v, "f1_std"] for v in variants]
        pr_m = [sub.loc[v, "average_precision_mean"] for v in variants]
        pr_s = [sub.loc[v, "average_precision_std"] for v in variants]

        b1 = ax.bar(x - w / 2, f1_m, w, yerr=f1_s, capsize=2.5, color="#005AB5", edgecolor="#1A202C", linewidth=0.5, label="Window F1")
        b2 = ax.bar(x + w / 2, pr_m, w, yerr=pr_s, capsize=2.5, color="#009E73", edgecolor="#1A202C", linewidth=0.5, label="PR-AUC")

        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4)

        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels)
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y")
        ax.set_ylabel("Score (3-seed mean ± SD)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGS / "fig2_ablation_4suites.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig2_ablation_4suites.png", bbox_inches="tight")
    plt.close(fig)


def fig3_pareto(summary):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0))
    models = ["resi_weighted", "anomaly_transformer", "two_pass", "sensor_graph", "usad", "autoencoder", "iforest", "ocsvm"]
    markers = {
        "resi_weighted": "*", "anomaly_transformer": "D", "two_pass": "s",
        "sensor_graph": "^", "usad": "v", "autoencoder": "o", "iforest": "P", "ocsvm": "X"
    }
    sizes = {m: (140 if m == "resi_weighted" else 48) for m in models}

    offsets = {
        "hai": {
            "resi_weighted": (8, 5, "left"),
            "anomaly_transformer": (-6, 8, "right"),
            "two_pass": (8, -6, "left"),
            "ocsvm": (7, 5, "left"),
            "autoencoder": (7, -6, "left"),
            "sensor_graph": (7, 5, "left"),
            "usad": (7, -5, "left"),
            "iforest": (7, 2, "left"),
        },
        "swat": {
            "resi_weighted": (8, 5, "left"),
            "iforest": (7, 3, "left"),
            "ocsvm": (7, 4, "left"),
            "autoencoder": (7, -6, "left"),
            "anomaly_transformer": (-6, 5, "right"),
            "two_pass": (7, -2, "left"),
            "sensor_graph": (7, 3, "left"),
            "usad": (-6, 6, "right"),
        },
    }

    for ax, (suite, title) in zip(axes, [("hai", "Full HAI 21.03 (79 ch)"), ("swat", "SWaT (44 ch)")]):
        sub = summary[summary["suite"] == suite].set_index("model")
        for m in models:
            lat = sub.loc[m, "latency_p50_ms_mean"]
            f1 = sub.loc[m, "f1_mean"]
            f1_s = sub.loc[m, "f1_std"]
            ax.errorbar(
                lat, f1, yerr=f1_s, fmt=markers[m], markersize=np.sqrt(sizes[m]),
                color=PALETTE[m], ecolor=PALETTE[m], elinewidth=0.9, capsize=2,
                markeredgecolor="#111111", markeredgewidth=0.5, label=LABELS[m], zorder=5 if m == "resi_weighted" else 3
            )
            ox, oy, ha = offsets[suite][m]
            ax.annotate(
                LABELS[m], (lat, f1), xytext=(ox, oy), textcoords="offset points",
                fontsize=6.5, color="#111111", fontweight="bold" if m == "resi_weighted" else "normal",
                ha=ha, va="center"
            )
        ax.axvline(50.0, color="#B91C1C", linestyle="--", linewidth=0.8, alpha=0.75)
        ax.text(44.0, 0.04, "50 ms PLC\nscan budget", color="#B91C1C", fontsize=6.5, ha="right", va="bottom")
        ax.set_xscale("log")
        ax.set_xlim(0.15, 120.0)
        ax.set_ylim(0.0, 0.92)
        ax.set_xlabel("Median Single-Window CPU Latency (ms, log scale)")
        ax.set_ylabel("Strict Window F1 (3-seed mean ± SD)")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGS / "fig3_pareto_latency.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig3_pareto_latency.png", bbox_inches="tight")
    plt.close(fig)


def fig4_delay_ecdf():
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.95))
    models = ["resi_weighted", "anomaly_transformer", "two_pass", "sensor_graph", "autoencoder", "iforest"]

    for ax, (suite, title, xmax) in zip(
        axes,
        [("hai", "Full HAI 21.03 (38 attacks × 3 seeds)", 180.0),
         ("swat", "SWaT (35 attacks × 3 seeds)", 1200.0)]
    ):
        ev_frames = [pd.read_csv(_suite_dir(suite, s) / "events.csv") for s in [42, 7, 19]]
        ev = pd.concat(ev_frames, ignore_index=True)
        for m in models:
            sub = ev[ev["model"] == m]
            total = len(sub)
            delays = np.sort(sub.loc[sub["detected"], "delay_s"].to_numpy(dtype=float))
            xs = np.concatenate([[0.0], delays, [xmax]])
            ys = np.concatenate([[0.0], np.arange(1, len(delays) + 1) / total, [len(delays) / total]])
            lw = 2.0 if m == "resi_weighted" else 1.15
            ls = "-" if m == "resi_weighted" else "--"
            ax.step(xs, ys * 100.0, where="post", color=PALETTE[m], linewidth=lw, linestyle=ls, label=LABELS[m])
        ax.set_xlim(0.0, xmax)
        ax.set_ylim(0.0, 103.0)
        ax.set_xlabel("Detection Delay $\\Delta t_D$ from Physical Onset (s)")
        ax.set_ylabel("Cumulative Attacks Detected (%)")
        ax.set_title(title, fontweight="bold")
        ax.grid(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGS / "fig4_delay_ecdf.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig4_delay_ecdf.png", bbox_inches="tight")
    plt.close(fig)


def fig5_case_study():
    fig, axes = plt.subplots(2, 1, figsize=(7.16, 4.15))

    # Top panel: SKAB-8 (valve1/8.csv) comparing ResiFormer vs no_drift
    p_full = pd.read_csv(_suite_dir("skab8", 42) / "predictions_resi_weighted.csv.gz")
    p_nd = pd.read_csv(_suite_dir("skab8", 42) / "predictions_no_drift.csv.gz")
    run0 = "valve1/8.csv" if "valve1/8.csv" in set(p_full["run"]) else p_full["run"].unique()[0]
    pf = p_full[p_full["run"] == run0].reset_index(drop=True)
    pn = p_nd[p_nd["run"] == run0].reset_index(drop=True)
    t_idx = np.arange(len(pf))
    ax = axes[0]
    ax.plot(t_idx, pf["score"] / pf["threshold"].iloc[0], color="#005AB5", lw=1.2, label="ResiFormer ($S_t / \\tau_{0.99}$)")
    ax.plot(t_idx, pn["score"] / pn["threshold"].iloc[0], color="#D55E00", lw=0.95, alpha=0.82, ls="--", label="w/o Drift Gate ($S_t / \\tau_{0.99}$)")
    ax.axhline(1.0, color="#111111", lw=0.9, ls=":", label="Calibrated threshold ($S_t / \\tau_{0.99} = 1$)")
    lbl = pf["label"].to_numpy()
    bounds = np.diff(np.r_[0, lbl, 0])
    for st, en in zip(np.flatnonzero(bounds == 1), np.flatnonzero(bounds == -1)):
        ax.axvspan(st, en, color="#FCA5A5", alpha=0.35, label="Ground-truth fault")
    ax.set_ylim(0.0, min(6.5, max(float(np.percentile(pf["score"] / pf["threshold"].iloc[0], 99.5) * 1.25), 4.6)))
    ax.set_ylabel("Normalized Score $S_t / \\tau$")
    ax.set_xlabel("Time Step (1 s cadence)")
    ax.set_title(f"(a) SKAB-8 ({run0}): Drift Gate Suppresses Pre-Fault Ambient Drift False Alarms", fontweight="bold")
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), loc="upper left", ncol=2, frameon=True, framealpha=0.92)
    ax.grid(True)

    # Bottom panel: HAI 21.03 (test1) localized attack onset
    hf = pd.read_csv(_suite_dir("hai", 42) / "predictions_resi_weighted.csv.gz")
    hn = pd.read_csv(_suite_dir("hai", 42) / "predictions_no_drift.csv.gz")
    hf1 = hf[hf["run"] == "HAI-test1"].reset_index(drop=True)
    hn1 = hn[hn["run"] == "HAI-test1"].reset_index(drop=True)
    # Find first attack episode in HAI-test1
    y1 = hf1["label"].to_numpy()
    b1 = np.diff(np.r_[0, y1, 0])
    a_st, a_en = np.flatnonzero(b1 == 1)[0], np.flatnonzero(b1 == -1)[0]
    lo, hi = max(0, a_st - 300), min(len(hf1), a_en + 300)
    sf = hf1.iloc[lo:hi]
    sn = hn1.iloc[lo:hi]
    tt = np.arange(lo, hi) - a_st
    ax = axes[1]
    ax.plot(tt, sf["score"] / sf["threshold"].iloc[0], color="#005AB5", lw=1.2, label="ResiFormer ($S_t / \\tau_{0.99}$)")
    ax.plot(tt, sn["score"] / sn["threshold"].iloc[0], color="#D55E00", lw=0.95, alpha=0.82, ls="--", label="w/o Drift Gate ($S_t / \\tau_{0.99}$)")
    ax.axhline(1.0, color="#111111", lw=0.9, ls=":")
    ax.axvspan(0, a_en - a_st, color="#FCA5A5", alpha=0.35, label="Ground-truth attack")
    ax.set_ylim(0.0, 14.5)
    ax.set_ylabel("Normalized Score $S_t / \\tau$")
    ax.set_xlabel("Seconds Relative to Attack Onset ($t - t_{\\mathrm{onset}}$)")
    ax.set_title("(b) Complete HAI 21.03 (HAI-test1, Episode 1): Rapid Onset Detection Under 79-Channel Coupling", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9)
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(FIGS / "fig5_case_study.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig5_case_study.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    summary = pd.read_csv(EVID / "summary_3seed.csv")
    fig1_architecture()
    fig2_ablation(summary)
    fig3_pareto(summary)
    fig4_delay_ecdf()
    fig5_case_study()
    print(f"Generated 5 IEEE publication figures in {FIGS}")
