"""
Generate 5 publication-ready, colorblind-safe figures (300 DPI PNG + vector PDF)
in outputs/figures/ strictly from saved verified CSV/NPZ artifacts.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.preprocessing import DEFAULT_OUTPUT_DIR

FIG_DIR = DEFAULT_OUTPUT_DIR / "figures"

# Colorblind-safe Okabe-Ito / muted academic palette
NAVY = "#1B365D"
TEAL = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
SLATE = "#6C757D"
LIGHT_GRAY = "#E5E7EB"
AMBER = "#E69F00"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "figure.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    }
)


def _save_both(fig: plt.Figure, stem: str, out_dir: Path = FIG_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)


def plot_fig1_forest_delta_ap(output_dir: Path = DEFAULT_OUTPUT_DIR) -> None:
    comp = pd.read_csv(output_dir / "bootstrap_ci_and_tests_v2.csv")
    order = [
        ("LR", "L2_vs_L1a", "LR: L2 vs L1a (Meta)"),
        ("LR", "L2_vs_L1b", "LR: L2 vs L1b (Meta+Len)"),
        ("RF", "L2_vs_L1a", "RF: L2 vs L1a (Meta)"),
        ("RF", "L2_vs_L1b", "RF: L2 vs L1b (Meta+Len)"),
        ("LR", "L4_vs_L1a", "LR: L4 vs L1a (Meta)"),
        ("LR", "L4_vs_L1b", "LR: L4 vs L1b (Meta+Len)"),
        ("RF", "L4_vs_L1a", "RF: L4 vs L1a (Meta)"),
        ("RF", "L4_vs_L1b", "RF: L4 vs L1b (Meta+Len)"),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 5.1))
    y_positions = np.array([7.6, 6.6, 5.6, 4.6, 3.0, 2.0, 1.0, 0.0])

    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.2, zorder=1)
    ax.axhline(3.8, color="#DDDDDD", linestyle="-", linewidth=1.0, zorder=0)

    for y, (model, tag, label) in zip(y_positions, order):
        pg = comp[(comp["model"] == model) & (comp["comparison"] == tag) & (comp["scheme"] == "Page_Clustered")].iloc[0]
        pt = comp[(comp["model"] == model) & (comp["comparison"] == tag) & (comp["scheme"] == "Paired_Post")].iloc[0]
        is_primary = tag.startswith("L2")
        color = TEAL if model == "LR" else ORANGE

        # Outer: page-clustered 95% CI
        ax.plot([pg["ci_low_2_5"], pg["ci_high_97_5"]], [y, y], color=color, linewidth=2.8, solid_capstyle="round", zorder=2)
        ax.plot([pg["ci_low_2_5"], pg["ci_high_97_5"]], [y, y], color=color, marker="|", markersize=10, linestyle="none", zorder=2)
        # Inner slightly offset: post-level 95% CI
        ax.plot([pt["ci_low_2_5"], pt["ci_high_97_5"]], [y - 0.16, y - 0.16], color=color, linewidth=1.3, alpha=0.55, zorder=2)
        # Point estimate
        ax.scatter([pg["obs_delta_AP"]], [y], color=color, s=55 if is_primary else 45, zorder=4, edgecolor="white", linewidth=0.7)

        ann = f"{pg['obs_delta_AP']:+.3f} [{pg['ci_low_2_5']:+.3f}, {pg['ci_high_97_5']:+.3f}]"
        p_h = pg["p_one_sided_holm"]
        p_str = "p<0.001" if p_h < 0.001 else f"p={p_h:.3f}"
        ax.text(max(pg["ci_high_97_5"], 0.0) + 0.007, y, f"{ann}  ({p_str})", va="center", ha="left", fontsize=8.3, color="#222222")

    ax.set_yticks(y_positions)
    ax.set_yticklabels([x[2] for x in order], fontsize=9.2)
    ax.text(-0.045, 8.15, "Primary RQ (Predefined Lexicon v2)", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.text(-0.045, 3.45, "Secondary Full-Text Benchmark (TF-IDF + Lexicon v2)", fontsize=8.8, fontweight="bold", color=NAVY)

    x_max = comp[comp["scheme"] == "Page_Clustered"]["ci_high_97_5"].max()
    ax.set_xlim(min(-0.048, comp["ci_low_2_5"].min() - 0.015), x_max + 0.115)
    ax.set_ylim(-0.65, 8.55)
    ax.set_xlabel("Paired Δ Average Precision (ΔAP) vs. Baseline  [Thick: Page-Clustered 95% CI | Thin: Post-Level 95% CI]")
    ax.set_title("Paired ΔAP with 95% Bootstrap CIs Across Primary (L2) and Full-Text (L4) Comparisons", pad=10)
    ax.grid(axis="x", linestyle=":", alpha=0.5, color="#BBBBBB")

    # Legend
    handles = [
        plt.Line2D([0], [0], color=TEAL, lw=2.6, marker="o", markersize=6, label="Logistic Regression"),
        plt.Line2D([0], [0], color=ORANGE, lw=2.6, marker="o", markersize=6, label="Random Forest (5-seed avg)"),
        plt.Line2D([0], [0], color="#444444", lw=1.3, alpha=0.6, label="Inner thin bar = Post-level 95% CI"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8.3)
    _save_both(fig, "fig1_forest_delta_ap")


def plot_fig2_pr_curves(output_dir: Path = DEFAULT_OUTPUT_DIR) -> None:
    npz = np.load(output_dir / "test_predictions_v2.npz", allow_pickle=True)
    y_test = npz["y_test"]
    prev = float(y_test.mean())
    ladder_df = pd.read_csv(output_dir / "ex4_baseline_ladder_v2.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), sharey=True)
    styles = [
        ("L1a", SLATE, "--", 1.5),
        ("L1b", AMBER, "-.", 1.6),
        ("L2", TEAL, "-", 2.2),
        ("L3", PURPLE, ":", 2.0),
        ("L4", NAVY, "-", 2.4),
    ]
    for ax, fam, title in zip(axes, ("LR", "RF"), ("Logistic Regression (L0–L4)", "Random Forest, 5-seed Mean (L0–L4)")):
        ax.axhline(prev, color="#888888", linestyle=":", linewidth=1.2, label=f"L0 Prior / Base rate ({prev:.3f})")
        for sc, color, ls, lw in styles:
            probs = npz[f"prob_{fam}_{sc}"]
            prec, rec, _ = precision_recall_curve(y_test, probs)
            ap_row = ladder_df[(ladder_df["Model_Family"] == fam) & (ladder_df["Short_Code"] == sc)]
            ap_val = float(ap_row.iloc[0]["AP"]) if not ap_row.empty else 0.0
            ax.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=f"{sc} (AP={ap_val:.3f})")
        ax.set_title(title)
        ax.set_xlabel("Recall (Elevated Angry Class)")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 0.85)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(loc="upper right", fontsize=8.3)

    axes[0].set_ylabel("Precision")
    fig.suptitle(f"Precision–Recall Curves on Held-Out 30% Test Set (N={len(y_test):,}, Prevalence={prev:.1%})", fontsize=12, fontweight="bold", y=1.02)
    _save_both(fig, "fig2_pr_curves_L0_L4")


def plot_fig3_ablation_and_robustness(output_dir: Path = DEFAULT_OUTPUT_DIR) -> None:
    rob = pd.read_csv(output_dir / "ablation_and_robustness.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.2), gridspec_kw={"width_ratios": [1.0, 1.18]})

    # Left panel: Category ablation (LR vs RF, add-one-in vs L1b & leave-one-out vs L2)
    abl_order = [
        ("add_Outgroup_Rival", "+ Out-group / Rival (vs L1b)"),
        ("add_Antielite_Corrupt", "+ Anti-elite / Corrupt (vs L1b)"),
        ("add_Direct_Anger", "+ Direct Anger (vs L1b)"),
        ("add_Expressive_Struct", "+ Expressive Struct (vs L1b)"),
        ("drop_Outgroup_Rival", "− Out-group / Rival (vs L2)"),
        ("drop_Antielite_Corrupt", "− Anti-elite / Corrupt (vs L2)"),
        ("drop_Direct_Anger", "− Direct Anger (vs L2)"),
        ("drop_Expressive_Struct", "− Expressive Struct (vs L2)"),
    ]
    y_pos = np.arange(len(abl_order))[::-1].astype(float)
    y_pos[:4] += 0.35
    ax1.axvline(0.0, color="#222222", linestyle="--", lw=1.1)
    ax1.axhline(3.65, color="#DDDDDD", lw=1.0)
    for y, (sc, lbl) in zip(y_pos, abl_order):
        for model, dy, color in (("LR", 0.14, TEAL), ("RF", -0.14, ORANGE)):
            sub = rob[(rob["level"] == sc) & (rob["model"] == model)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            if pd.isna(r["delta_AP_vs_ref"]):
                continue
            ax1.plot([r["ci_page_low"], r["ci_page_high"]], [y + dy, y + dy], color=color, lw=2.0, solid_capstyle="round")
            ax1.scatter([r["delta_AP_vs_ref"]], [y + dy], color=color, s=36, zorder=4, edgecolor="white", linewidth=0.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[1] for x in abl_order], fontsize=8.4)
    ax1.set_xlabel("ΔAP [95% Page-Clustered CI]")
    ax1.set_title("A. Feature-Category Ablation (Lexicon v2)")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    # Right panel: Robustness of L2 vs L1b across key checks
    rob_order = [
        ("threshold_sensitivity", "sigma_0.5", "Threshold: μ + 0.5σ"),
        ("threshold_sensitivity", "sigma_1.0", "Threshold: μ + 1.0σ (main)"),
        ("threshold_sensitivity", "sigma_2.0", "Threshold: μ + 2.0σ"),
        ("min_reactions", "total_reactions_ge_20", "Min reactions ≥ 20"),
        ("min_reactions", "total_reactions_ge_50", "Min reactions ≥ 50"),
        ("rolling_origin_cycles", "cycle1_to_cycle2_BLIND", "Cycle 1 → 2 (Chrono Check)"),
        ("rolling_origin_cycles", "cycles12_to_cycle3", "Cycles 1+2 → 3"),
        ("split_ratios", "split_60_40", "Chrono Split 60/40"),
        ("split_ratios", "split_80_20", "Chrono Split 80/20"),
        ("temporal_expanding_history", "expanding_prior_labels_shift1", "Expanding-History (shift 1)"),
        ("dominance_check", "netanyahu_excluded", "Netanyahu Excluded"),
    ]
    y2 = np.arange(len(rob_order))[::-1].astype(float)
    ax2.axvline(0.0, color="#222222", linestyle="--", lw=1.1)
    for y, (grp, scen, lbl) in zip(y2, rob_order):
        if "Chrono Check" in lbl:
            ax2.axhspan(y - 0.42, y + 0.42, color="#FFF3CD", alpha=0.75, zorder=0)
        for model, dy, color in (("LR", 0.14, TEAL), ("RF", -0.14, ORANGE)):
            sub = rob[(rob["group"] == grp) & (rob["scenario"] == scen) & (rob["model"] == model) & (rob["level"] == "L2")]
            if sub.empty:
                continue
            r = sub.iloc[0]
            if pd.isna(r["delta_AP_vs_ref"]):
                continue
            ax2.plot([r["ci_page_low"], r["ci_page_high"]], [y + dy, y + dy], color=color, lw=2.0, solid_capstyle="round")
            ax2.scatter([r["delta_AP_vs_ref"]], [y + dy], color=color, s=36, zorder=4, edgecolor="white", linewidth=0.5)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([x[2] for x in rob_order], fontsize=8.4)
    ax2.set_xlabel("L2 − L1b ΔAP [95% Page-Clustered CI]")
    ax2.set_title("B. Robustness Across Thresholds, Cycles & Dominance")
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    handles = [
        plt.Line2D([0], [0], color=TEAL, lw=2.2, marker="o", markersize=5.5, label="LogReg (LR)"),
        plt.Line2D([0], [0], color=ORANGE, lw=2.2, marker="o", markersize=5.5, label="Random Forest (5-seed)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=2, fontsize=8.8)
    fig.suptitle("Ablation and Robustness of Predefined Hebrew Features (Lexicon v2)", fontsize=12, fontweight="bold", y=1.01)
    fig.subplots_adjust(wspace=0.58)
    _save_both(fig, "fig3_ablation_and_robustness")


def plot_fig4_per_page_ap(output_dir: Path = DEFAULT_OUTPUT_DIR) -> None:
    pp = pd.read_csv(output_dir / "per_page_ap_breakdown.csv")
    pp = pp.dropna(subset=["LR_L1b", "LR_L2"]).sort_values("LR_L2", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 6.2), sharey=True)
    y = np.arange(len(pp))

    for ax, fam, title in zip((ax1, ax2), ("LR", "RF"), ("Logistic Regression: Per-Page AP", "Random Forest: Per-Page AP")):
        for i, r in pp.iterrows():
            ax.plot([r[f"{fam}_L1b"], r[f"{fam}_L2"]], [i, i], color="#AAAAAA", lw=1.2, zorder=1)
        ax.scatter(pp[f"{fam}_L1b"], y, color=SLATE, s=42, marker="o", label="L1b (Meta+Len)", zorder=3)
        ax.scatter(pp[f"{fam}_L2"], y, color=TEAL, s=50, marker="s", label="L2 (+ Lexicon v2)", zorder=4)
        ax.scatter(pp[f"{fam}_L4"], y, color=ORANGE, s=44, marker="^", label="L4 (Full Text)", zorder=3, alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel("Average Precision (AP) within page")
        ax.set_xlim(0.0, 1.02)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8.2)

    labels = [
        f"{r['PageName']}{' ★' if r['is_netanyahu'] else ''} (n={int(r['n_test'])}, pos={int(r['n_pos'])})"
        for _, r in pp.iterrows()
    ]
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.0)
    fig.suptitle("Per-Page AP Distribution Across Active Test Pages (★ = Netanyahu, ~16% of Corpus)", fontsize=11.8, fontweight="bold", y=1.01)
    _save_both(fig, "fig4_per_page_ap")


def plot_fig5_val_tuning_curves(output_dir: Path = DEFAULT_OUTPUT_DIR) -> None:
    tuning = pd.read_csv(output_dir / "hyperparam_tuning_log.csv", keep_default_na=False)
    t_v2 = tuning[tuning["run_tag"] == "v2_primary_70_30"].copy()
    t_v2["val_ap"] = t_v2["val_ap"].astype(float)
    t_v2["selected"] = t_v2["selected"].astype(str).str.lower() == "true"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3), sharey=True)
    palette = {"L1a": SLATE, "L1b": AMBER, "L2": TEAL, "L3": PURPLE, "L4": NAVY}

    # LR C curves
    lr_df = t_v2[t_v2["model"] == "LR"].copy()
    lr_df["c_num"] = lr_df["param_value"].astype(float)
    for sc in ("L1a", "L1b", "L2", "L3", "L4"):
        sub = lr_df[lr_df["short_code"] == sc].sort_values("c_num")
        ax1.plot(sub["c_num"], sub["val_ap"], marker="o", color=palette[sc], lw=1.9, label=sc)
        sel = sub[sub["selected"]]
        if not sel.empty:
            ax1.scatter(sel["c_num"], sel["val_ap"], color=palette[sc], s=110, edgecolor="black", lw=1.1, zorder=5)
    ax1.set_xscale("log")
    ax1.set_xticks(sorted(lr_df["c_num"].unique()))
    ax1.set_xticklabels([str(x) for x in sorted(lr_df["c_num"].unique())], fontsize=8.5)
    ax1.set_xlabel("Logistic Regression Regularization C (log scale)")
    ax1.set_ylabel("Inner Validation AP (14% Forward Val)")
    ax1.set_title("A. Logistic Regression Tuning Grid (56/14 Split)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="best", fontsize=8.2)

    # RF max_depth curves
    rf_df = t_v2[t_v2["model"] == "RF"].copy()
    depth_order = ["4", "8", "12", "16", "None"]
    rf_df["x_idx"] = rf_df["param_value"].map({d: i for i, d in enumerate(depth_order)})
    for sc in ("L1a", "L1b", "L2", "L3", "L4"):
        sub = rf_df[rf_df["short_code"] == sc].sort_values("x_idx")
        ax2.plot(sub["x_idx"], sub["val_ap"], marker="o", color=palette[sc], lw=1.9, label=sc)
        sel = sub[sub["selected"]]
        if not sel.empty:
            ax2.scatter(sel["x_idx"], sel["val_ap"], color=palette[sc], s=110, edgecolor="black", lw=1.1, zorder=5)
    ax2.set_xticks(range(len(depth_order)))
    ax2.set_xticklabels(depth_order, fontsize=8.8)
    ax2.set_xlabel("Random Forest max_depth")
    ax2.set_title("B. Random Forest Tuning Grid (56/14 Split)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="best", fontsize=8.2)

    fig.suptitle("Matched Per-Level Hyperparameter Selection on Inner Forward Validation Split (Circled = Selected)", fontsize=11.3, fontweight="bold", y=1.02)
    _save_both(fig, "fig5_val_tuning_curves")


def generate_all_figures(output_dir: Path = DEFAULT_OUTPUT_DIR) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1_forest_delta_ap(output_dir)
    plot_fig2_pr_curves(output_dir)
    plot_fig3_ablation_and_robustness(output_dir)
    plot_fig4_per_page_ap(output_dir)
    plot_fig5_val_tuning_curves(output_dir)
    print(f"Generated 5 figures (PNG + PDF) in {FIG_DIR}")


if __name__ == "__main__":
    generate_all_figures()
