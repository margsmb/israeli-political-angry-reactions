"""
Claim-Tied Ablation & Robustness Suite for Ex4 (Lexicon v2).

Executes and logs to outputs/ablation_and_robustness.csv:
  1. Feature-category ablation (add-one-in over L1b & leave-one-out from L2)
  2. Target threshold sensitivity (k_sigma = 0.5, 1.0, 2.0)
  3. Minimum reaction-volume filter (total_reactions >= 20, >= 50)
  4. Rolling-origin election-cycle splits:
       - BLIND Cycle 1 -> Cycle 2 (untouched by Ex3 error analysis!)
       - Cycles 1+2 -> Cycle 3
     plus 60/40, 80/20 splits and Expanding-History (shift(1)) training labels
  5. Netanyahu-excluded dominance check (~16% of corpus), per-page AP breakdown
     across all 23 active test pages, and subgroup checks (campaign period &
     page activity tier).
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.lexicon import LEXICON_V2_PATH, add_lexicon_features, compile_lexicon
from src.modeling import (
    L1A,
    L1B,
    L2,
    L4,
    LEN_NUM,
    META_CAT,
    TIME_NUM,
    LadderLevel,
    apply_frozen_thresholds,
    build_ladder,
    fit_and_score_ladder,
    tune_hyperparameters_per_level,
)
from src.preprocessing import (
    AUTHOR_COL,
    DEFAULT_CSV_PATH,
    DEFAULT_OUTPUT_DIR,
    chronological_split,
    load_and_clean,
)
from src.stats_tests import holm_bonferroni, paired_bootstrap_tests

DATA_VERSION = "AllPosts201811_202003_N4_11876"


def _fmt_ci(lo: float, hi: float) -> str:
    return f"[{lo:+.3f}, {hi:+.3f}]"


def _load_primary_best_params(output_dir: Path) -> dict[tuple[str, str], Any]:
    """Load the primary v2_primary_70_30 selected hyperparameters from hyperparam_tuning_log.csv."""
    tlog = pd.read_csv(output_dir / "hyperparam_tuning_log.csv", keep_default_na=False)
    sel = tlog[(tlog["run_tag"] == "v2_primary_70_30") & (tlog["selected"].astype(str).str.lower() == "true")]
    params: dict[tuple[str, str], Any] = {}
    for _, r in sel.iterrows():
        m = str(r["model"])
        lvl = str(r["level"])
        raw_val = str(r["param_value"]).strip()
        if m == "LR":
            params[(m, lvl)] = float(raw_val)
        else:
            params[(m, lvl)] = None if raw_val in ("None", "", "nan", "NaN") else int(float(raw_val))
    return params


def _run_scenario(
    scenario_group: str,
    scenario_name: str,
    dev_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    lex_cols: list[str],
    all_cols: list[str],
    *,
    k_sigma: float = 1.0,
    min_posts: int = 10,
    n_boot: int = 1000,
    seed: int = 42,
    blind_from_ex3: bool = False,
    fixed_params: dict[tuple[str, str], Any] | None = None,
) -> list[dict[str, Any]]:
    """Run L1a, L1b, L2, L4 with either fresh per-level tuning or primary fixed hyperparams."""
    ladder = [
        LadderLevel(L1A, "L1a", TIME_NUM, False),
        LadderLevel(L1B, "L1b", TIME_NUM + LEN_NUM, False),
        LadderLevel(L2, "L2", TIME_NUM + LEN_NUM + lex_cols, False),
        LadderLevel(L4, "L4", TIME_NUM + LEN_NUM + lex_cols, True),
    ]
    if fixed_params is not None:
        best_params = {
            (m, lvl.name): fixed_params[(m, lvl.name)]
            for lvl in ladder
            for m in ("LR", "RF")
        }
    else:
        best_params, _ = tune_hyperparameters_per_level(
            dev_raw, ladder, all_cols, tag=f"{scenario_group}:{scenario_name}", k_sigma=k_sigma, min_posts=min_posts, seed=seed
        )
    train_df, y_train, test_df, y_test, stats = apply_frozen_thresholds(
        dev_raw, test_raw, k_sigma=k_sigma, min_posts=min_posts
    )
    res = fit_and_score_ladder(
        train_df, y_train, test_df, y_test, ladder, all_cols, best_params, include_dummy=False
    )
    pairs = [
        (scenario_name, "LR", "L2_vs_L1b", L2, L1B),
        (scenario_name, "RF", "L2_vs_L1b", L2, L1B),
        (scenario_name, "LR", "L4_vs_L1b", L4, L1B),
        (scenario_name, "RF", "L4_vs_L1b", L4, L1B),
    ]
    comp, _ = paired_bootstrap_tests(
        y_test,
        test_df[AUTHOR_COL].to_numpy(),
        res["saved_probs"],
        res["saved_rf_seed_probs"],
        pairs,
        n_boot=n_boot,
        seed=seed,
        schemes=("Page_Clustered",),
    )

    out_rows = []
    m_df = res["metrics_df"]
    for _, r in m_df.iterrows():
        fam = r["Model_Family"]
        sc = r["Short_Code"]
        cm = comp[(comp["model"] == fam) & (comp["comparison"] == f"{sc}_vs_L1b")]
        d_ap = float(cm.iloc[0]["obs_delta_AP"]) if not cm.empty else np.nan
        ci_lo = float(cm.iloc[0]["ci_low_2_5"]) if not cm.empty else np.nan
        ci_hi = float(cm.iloc[0]["ci_high_97_5"]) if not cm.empty else np.nan
        p_raw = float(cm.iloc[0]["p_one_sided_raw"]) if not cm.empty else np.nan
        excl0 = bool(cm.iloc[0]["excludes_zero"]) if not cm.empty else None
        out_rows.append(
            {
                "group": scenario_group,
                "scenario": scenario_name,
                "blind_from_ex3": bool(blind_from_ex3),
                "model": fam,
                "level": sc,
                "hyperparam": r["Hyperparam"],
                "n_train": int(len(train_df)),
                "n_test": int(len(test_df)),
                "n_pages_dev_eligible": int(len(stats)),
                "n_pages_test_active": int(test_df[AUTHOR_COL].nunique()),
                "test_pos_rate": round(float(y_test.mean()), 4),
                "AP": round(float(r["AP"]), 4),
                "AP_SD": round(float(r["AP_SD"]), 4),
                "ROC_AUC": round(float(r["ROC_AUC"]), 4),
                "delta_AP_vs_ref": round(d_ap, 4) if not np.isnan(d_ap) else None,
                "ci_page_low": round(ci_lo, 4) if not np.isnan(ci_lo) else None,
                "ci_page_high": round(ci_hi, 4) if not np.isnan(ci_hi) else None,
                "ci_page_str": _fmt_ci(ci_lo, ci_hi) if not np.isnan(ci_lo) else "",
                "excludes_zero": excl0,
                "p_one_sided_raw": round(p_raw, 5) if not np.isnan(p_raw) else None,
            }
        )
    return out_rows


def _run_category_ablation(
    dev_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    lex_v2,
    all_cols: list[str],
    primary_params: dict[tuple[str, str], Any],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Add-one-in (vs L1b) and leave-one-out (vs full L2) across the 4 literature-grounded families."""
    groups = {
        "Outgroup_Rival": ["lex_outgroup_rival"],
        "Antielite_Corrupt": ["lex_antielite_corrupt"],
        "Direct_Anger": ["lex_direct_anger"],
        "Expressive_Struct": lex_v2.structural_cols,
    }
    full_cols = lex_v2.all_feature_cols

    # Build one ladder containing L1b, full L2, 4 add-one-in, 4 leave-one-out
    variants: list[LadderLevel] = [
        LadderLevel("L1b", "L1b", TIME_NUM + LEN_NUM, False),
        LadderLevel("L2_full", "L2_full", TIME_NUM + LEN_NUM + full_cols, False),
    ]
    for gname, gcols in groups.items():
        variants.append(
            LadderLevel(f"add_{gname}", f"add_{gname}", TIME_NUM + LEN_NUM + gcols, False)
        )
        rem_cols = [c for c in full_cols if c not in gcols]
        variants.append(
            LadderLevel(f"drop_{gname}", f"drop_{gname}", TIME_NUM + LEN_NUM + rem_cols, False)
        )

    # Hold primary tuned hyperparameters constant so ablation isolates feature contribution cleanly
    best_params: dict[tuple[str, str], Any] = {
        ("LR", "L1b"): primary_params[("LR", L1B)],
        ("RF", "L1b"): primary_params[("RF", L1B)],
    }
    for v in variants:
        if v.name == "L1b":
            continue
        best_params[("LR", v.name)] = primary_params[("LR", L2)]
        best_params[("RF", v.name)] = primary_params[("RF", L2)]
    train_df, y_train, test_df, y_test, stats = apply_frozen_thresholds(
        dev_raw, test_raw, k_sigma=1.0, min_posts=10
    )
    res = fit_and_score_ladder(
        train_df, y_train, test_df, y_test, variants, all_cols, best_params, include_dummy=False
    )

    pairs = []
    for gname in groups:
        for fam in ("LR", "RF"):
            pairs.append(("ablation_add", fam, f"add_{gname}_vs_L1b", f"add_{gname}", "L1b"))
            pairs.append(("ablation_drop", fam, f"drop_{gname}_vs_L2", f"drop_{gname}", "L2_full"))

    comp, _ = paired_bootstrap_tests(
        y_test,
        test_df[AUTHOR_COL].to_numpy(),
        res["saved_probs"],
        res["saved_rf_seed_probs"],
        pairs,
        n_boot=n_boot,
        seed=seed,
        schemes=("Page_Clustered",),
    )

    rows = []
    m_df = res["metrics_df"]
    for _, r in m_df.iterrows():
        fam = r["Model_Family"]
        sc = r["Short_Code"]
        if sc in ("L1b", "L2_full"):
            cm = pd.DataFrame()
        elif sc.startswith("add_"):
            cm = comp[(comp["model"] == fam) & (comp["comparison"] == f"{sc}_vs_L1b")]
        else:
            cm = comp[(comp["model"] == fam) & (comp["comparison"] == f"{sc}_vs_L2")]

        d_ap = float(cm.iloc[0]["obs_delta_AP"]) if not cm.empty else np.nan
        ci_lo = float(cm.iloc[0]["ci_low_2_5"]) if not cm.empty else np.nan
        ci_hi = float(cm.iloc[0]["ci_high_97_5"]) if not cm.empty else np.nan
        p_raw = float(cm.iloc[0]["p_one_sided_raw"]) if not cm.empty else np.nan
        p_two = float(cm.iloc[0]["p_two_sided_raw"]) if not cm.empty else np.nan
        grp_lbl = (
            "ablation_add_one_in"
            if sc.startswith("add_")
            else ("ablation_leave_one_out" if sc.startswith("drop_") else "ablation_ref")
        )
        rows.append(
            {
                "group": grp_lbl,
                "scenario": sc,
                "blind_from_ex3": False,
                "model": fam,
                "level": sc,
                "hyperparam": r["Hyperparam"],
                "n_train": int(len(train_df)),
                "n_test": int(len(test_df)),
                "n_pages_dev_eligible": int(len(stats)),
                "n_pages_test_active": int(test_df[AUTHOR_COL].nunique()),
                "test_pos_rate": round(float(y_test.mean()), 4),
                "AP": round(float(r["AP"]), 4),
                "AP_SD": round(float(r["AP_SD"]), 4),
                "ROC_AUC": round(float(r["ROC_AUC"]), 4),
                "delta_AP_vs_ref": round(d_ap, 4) if not np.isnan(d_ap) else None,
                "ci_page_low": round(ci_lo, 4) if not np.isnan(ci_lo) else None,
                "ci_page_high": round(ci_hi, 4) if not np.isnan(ci_hi) else None,
                "ci_page_str": _fmt_ci(ci_lo, ci_hi) if not np.isnan(ci_lo) else "",
                "excludes_zero": bool(ci_lo > 0.0) if not np.isnan(ci_lo) else None,
                "p_one_sided_raw": round(p_raw, 5) if not np.isnan(p_raw) else None,
                "p_two_sided_raw": round(p_two, 5) if not np.isnan(p_two) else None,
            }
        )
    return rows


def _run_expanding_history_check(
    dev_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    lex_cols: list[str],
    all_cols: list[str],
    primary_params: dict[tuple[str, str], Any],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Point-in-time expanding prior-history labels (shift(1), n_prior >= 10) on Dev -> frozen Test."""
    dev_exp = dev_raw.sort_values("parsed_date", kind="mergesort").copy()
    dev_exp["prior_n"] = dev_exp.groupby(AUTHOR_COL).cumcount()
    dev_exp["prior_mean"] = dev_exp.groupby(AUTHOR_COL)["angry_ratio"].transform(
        lambda s: s.shift(1).expanding(min_periods=10).mean()
    )
    dev_exp["prior_std"] = dev_exp.groupby(AUTHOR_COL)["angry_ratio"].transform(
        lambda s: s.shift(1).expanding(min_periods=10).std()
    )
    dev_exp_valid = dev_exp[(dev_exp["prior_n"] >= 10) & (dev_exp["prior_std"] > 0)].copy()
    y_tr_exp = (
        dev_exp_valid["angry_ratio"] > (dev_exp_valid["prior_mean"] + dev_exp_valid["prior_std"])
    ).astype(int).to_numpy()

    _, _, test_df, y_test, stats = apply_frozen_thresholds(dev_raw, test_raw, k_sigma=1.0, min_posts=10)
    ladder = [
        LadderLevel(L1A, "L1a", TIME_NUM, False),
        LadderLevel(L1B, "L1b", TIME_NUM + LEN_NUM, False),
        LadderLevel(L2, "L2", TIME_NUM + LEN_NUM + lex_cols, False),
        LadderLevel(L4, "L4", TIME_NUM + LEN_NUM + lex_cols, True),
    ]
    best_params = {
        (m, lvl.name): primary_params[(m, lvl.name)]
        for lvl in ladder
        for m in ("LR", "RF")
    }
    res = fit_and_score_ladder(
        dev_exp_valid, y_tr_exp, test_df, y_test, ladder, all_cols, best_params, include_dummy=False
    )
    pairs = [
        ("exp_hist", "LR", "L2_vs_L1b", L2, L1B),
        ("exp_hist", "RF", "L2_vs_L1b", L2, L1B),
        ("exp_hist", "LR", "L4_vs_L1b", L4, L1B),
        ("exp_hist", "RF", "L4_vs_L1b", L4, L1B),
    ]
    comp, _ = paired_bootstrap_tests(
        y_test, test_df[AUTHOR_COL].to_numpy(), res["saved_probs"], res["saved_rf_seed_probs"], pairs,
        n_boot=n_boot, seed=seed, schemes=("Page_Clustered",),
    )
    out = []
    for _, r in res["metrics_df"].iterrows():
        fam = r["Model_Family"]
        sc = r["Short_Code"]
        cm = comp[(comp["model"] == fam) & (comp["comparison"] == f"{sc}_vs_L1b")]
        d_ap = float(cm.iloc[0]["obs_delta_AP"]) if not cm.empty else np.nan
        ci_lo = float(cm.iloc[0]["ci_low_2_5"]) if not cm.empty else np.nan
        ci_hi = float(cm.iloc[0]["ci_high_97_5"]) if not cm.empty else np.nan
        p_raw = float(cm.iloc[0]["p_one_sided_raw"]) if not cm.empty else np.nan
        out.append(
            {
                "group": "temporal_expanding_history",
                "scenario": "expanding_prior_labels_shift1",
                "blind_from_ex3": False,
                "model": fam,
                "level": sc,
                "hyperparam": r["Hyperparam"],
                "n_train": int(len(dev_exp_valid)),
                "n_test": int(len(test_df)),
                "n_pages_dev_eligible": int(len(stats)),
                "n_pages_test_active": int(test_df[AUTHOR_COL].nunique()),
                "test_pos_rate": round(float(y_test.mean()), 4),
                "AP": round(float(r["AP"]), 4),
                "AP_SD": round(float(r["AP_SD"]), 4),
                "ROC_AUC": round(float(r["ROC_AUC"]), 4),
                "delta_AP_vs_ref": round(d_ap, 4) if not np.isnan(d_ap) else None,
                "ci_page_low": round(ci_lo, 4) if not np.isnan(ci_lo) else None,
                "ci_page_high": round(ci_hi, 4) if not np.isnan(ci_hi) else None,
                "ci_page_str": _fmt_ci(ci_lo, ci_hi) if not np.isnan(ci_lo) else "",
                "excludes_zero": bool(ci_lo > 0.0) if not np.isnan(ci_lo) else None,
                "p_one_sided_raw": round(p_raw, 5) if not np.isnan(p_raw) else None,
            }
        )
    return out


def _compute_per_page_and_subgroups(
    dev_raw: pd.DataFrame,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-page AP across all 23 active test pages plus campaign-period & activity-tier subgroups."""
    npz = np.load(output_dir / "test_predictions_v2.npz", allow_pickle=True)
    y_test = npz["y_test"]
    pages = npz["pages"]
    epoch_arr = npz["parsed_date_epoch"]
    emax = float(np.max(np.abs(epoch_arr)))
    unit = "ns" if emax >= 1e17 else ("us" if emax >= 1e14 else ("ms" if emax >= 1e11 else "s"))
    dates = pd.to_datetime(epoch_arr, unit=unit, utc=True)

    page_rows = []
    for pg in sorted(np.unique(pages)):
        mask = pages == pg
        y_pg = y_test[mask]
        n_pg = int(mask.sum())
        n_pos = int(y_pg.sum())
        has_both = 0 < n_pos < n_pg
        row: dict[str, Any] = {
            "PageName": str(pg),
            "n_test": n_pg,
            "n_pos": n_pos,
            "pos_rate": round(float(n_pos / n_pg), 4),
            "is_netanyahu": bool(str(pg) == "Benjamin Netanyahu"),
        }
        for fam in ("LR", "RF"):
            for sc in ("L1a", "L1b", "L2", "L4"):
                probs = npz[f"prob_{fam}_{sc}"][mask]
                row[f"{fam}_{sc}"] = round(float(average_precision_score(y_pg, probs)), 4) if has_both else None
        row["LR_L2_beats_L1b"] = (
            bool(row["LR_L2"] > row["LR_L1b"]) if (has_both and row["LR_L2"] is not None) else None
        )
        row["RF_L2_beats_L1b"] = (
            bool(row["RF_L2"] > row["RF_L1b"]) if (has_both and row["RF_L2"] is not None) else None
        )
        page_rows.append(row)

    per_page_df = pd.DataFrame(page_rows).sort_values("n_test", ascending=False).reset_index(drop=True)
    per_page_df.to_csv(output_dir / "per_page_ap_breakdown.csv", index=False)

    # Subgroup checks: campaign period & Dev-defined page activity tier
    dev_counts = dev_raw[AUTHOR_COL].value_counts()
    top_tertile_cutoff = float(np.percentile(dev_counts.values, 66.7))
    high_pages = set(dev_counts[dev_counts >= top_tertile_cutoff].index)

    subgroups = [
        ("period", "caretaker_nov19_jan20", dates < pd.Timestamp("2020-02-01 00:00:00+00:00")),
        ("period", "election_peak_feb_mar20", dates >= pd.Timestamp("2020-02-01 00:00:00+00:00")),
        ("activity_tier", "high_activity_top_tertile", np.isin(pages, list(high_pages))),
        ("activity_tier", "medium_low_activity", ~np.isin(pages, list(high_pages))),
    ]
    sub_rows = []
    for sg_type, sg_name, mask in subgroups:
        assert int(mask.sum()) > 0, f"Subgroup {sg_type}:{sg_name} is empty!"
        y_s = y_test[mask]
        pg_s = pages[mask]
        for fam in ("LR", "RF"):
            ap_1b = float(average_precision_score(y_s, npz[f"prob_{fam}_L1b"][mask]))
            ap_2 = float(average_precision_score(y_s, npz[f"prob_{fam}_L2"][mask]))
            ap_4 = float(average_precision_score(y_s, npz[f"prob_{fam}_L4"][mask]))
            sub_rows.append(
                {
                    "group": f"subgroup_{sg_type}",
                    "scenario": sg_name,
                    "blind_from_ex3": False,
                    "model": fam,
                    "level": "L2",
                    "hyperparam": "from_primary_v2",
                    "n_train": 8313,
                    "n_test": int(mask.sum()),
                    "n_pages_dev_eligible": 25,
                    "n_pages_test_active": int(len(np.unique(pg_s))),
                    "test_pos_rate": round(float(y_s.mean()), 4),
                    "AP": round(ap_2, 4),
                    "AP_SD": 0.0,
                    "ROC_AUC": None,
                    "delta_AP_vs_ref": round(ap_2 - ap_1b, 4),
                    "ci_page_low": None,
                    "ci_page_high": None,
                    "ci_page_str": "",
                    "excludes_zero": None,
                    "p_one_sided_raw": None,
                    "note": f"L1b={ap_1b:.4f}, L4={ap_4:.4f}",
                }
            )
    return per_page_df, pd.DataFrame(sub_rows)


def run_robustness(
    csv_path: Path = DEFAULT_CSV_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    _, df_clean, _ = load_and_clean(csv_path, strict_expected_counts=True)
    lex_v2 = compile_lexicon(LEXICON_V2_PATH)
    df_v2 = add_lexicon_features(df_clean, lex_v2)
    lex_cols = lex_v2.all_feature_cols
    all_cols = META_CAT + TIME_NUM + LEN_NUM + lex_cols + ["tfidf_text"]
    dev_70, test_30 = chronological_split(df_v2, train_frac=0.70)
    primary_params = _load_primary_best_params(output_dir)

    all_rows: list[dict[str, Any]] = []

    def _checkpoint() -> None:
        pd.DataFrame(all_rows).to_csv(output_dir / "ablation_and_robustness_partial.csv", index=False)

    print("=== [1/6] CATEGORY ABLATION (ADD-ONE-IN & LEAVE-ONE-OUT; PRIMARY HYPERPARAMS) ===", flush=True)
    all_rows.extend(_run_category_ablation(dev_70, test_30, lex_v2, all_cols, primary_params, n_boot=n_boot, seed=seed))
    _checkpoint()

    print("=== [2/6] TARGET THRESHOLD SENSITIVITY (0.5 / 1.0 / 2.0 sigma) ===", flush=True)
    for k in (0.5, 1.0, 2.0):
        all_rows.extend(
            _run_scenario(
                "threshold_sensitivity", f"sigma_{k:.1f}", dev_70, test_30, lex_cols, all_cols,
                k_sigma=k, n_boot=n_boot, seed=seed,
                fixed_params=primary_params if k == 1.0 else None,
            )
        )
    _checkpoint()

    print("=== [3/6] MINIMUM REACTION-VOLUME FILTERS (>=20, >=50; PRIMARY HYPERPARAMS) ===", flush=True)
    for min_r in (20, 50):
        df_sub = df_v2[df_v2["total_reactions"] >= min_r].copy()
        d_sub, t_sub = chronological_split(df_sub, train_frac=0.70)
        all_rows.extend(
            _run_scenario(
                "min_reactions", f"total_reactions_ge_{min_r}", d_sub, t_sub, lex_cols, all_cols,
                n_boot=n_boot, seed=seed, fixed_params=primary_params,
            )
        )
    _checkpoint()

    print("=== [4/6] ROLLING-ORIGIN ELECTION CYCLES (FRESH TUNING) & SPLIT RATIOS ===", flush=True)
    # BLIND Cycle 1 -> Cycle 2 (NEVER touched during Ex3 error analysis!)
    c1 = df_v2[df_v2["election_cycle"] == "cycle_1"].copy()
    c2 = df_v2[df_v2["election_cycle"] == "cycle_2"].copy()
    c12 = df_v2[df_v2["election_cycle"].isin(["cycle_1", "cycle_2"])].copy()
    c3 = df_v2[df_v2["election_cycle"] == "cycle_3"].copy()
    assert c1["parsed_date"].max() <= c2["parsed_date"].min()
    assert c12["parsed_date"].max() <= c3["parsed_date"].min()
    all_rows.extend(
        _run_scenario(
            "rolling_origin_cycles", "cycle1_to_cycle2_BLIND", c1, c2, lex_cols, all_cols,
            n_boot=n_boot, seed=seed, blind_from_ex3=True,
        )
    )
    all_rows.extend(
        _run_scenario(
            "rolling_origin_cycles", "cycles12_to_cycle3", c12, c3, lex_cols, all_cols,
            n_boot=n_boot, seed=seed, blind_from_ex3=False,
        )
    )
    for frac, lbl in ((0.60, "split_60_40"), (0.80, "split_80_20")):
        d_f, t_f = chronological_split(df_v2, train_frac=frac)
        all_rows.extend(
            _run_scenario(
                "split_ratios", lbl, d_f, t_f, lex_cols, all_cols,
                n_boot=n_boot, seed=seed, fixed_params=primary_params,
            )
        )
    all_rows.extend(
        _run_expanding_history_check(dev_70, test_30, lex_cols, all_cols, primary_params, n_boot=n_boot, seed=seed)
    )
    _checkpoint()

    print("=== [5/6] NETANYAHU-EXCLUDED DOMINANCE CHECK (PRIMARY HYPERPARAMS) ===", flush=True)
    df_nobibi = df_v2[df_v2[AUTHOR_COL] != "Benjamin Netanyahu"].copy()
    d_nb, t_nb = chronological_split(df_nobibi, train_frac=0.70)
    all_rows.extend(
        _run_scenario(
            "dominance_check", "netanyahu_excluded", d_nb, t_nb, lex_cols, all_cols,
            n_boot=n_boot, seed=seed, fixed_params=primary_params,
        )
    )
    _checkpoint()

    print("=== [6/6] PER-PAGE AP & SUBGROUP BREAKDOWN ===", flush=True)
    per_page_df, sub_df = _compute_per_page_and_subgroups(dev_70, output_dir)

    rob_df = pd.DataFrame(all_rows)
    # Apply Holm-Bonferroni correction within each (group, level) family on non-null raw p-values
    rob_df["p_one_sided_holm"] = np.nan
    for (grp, lvl), idx_map in rob_df.dropna(subset=["p_one_sided_raw"]).groupby(["group", "level"]).groups.items():
        idxs = list(idx_map)
        rob_df.loc[idxs, "p_one_sided_holm"] = [
            round(p, 5) for p in holm_bonferroni(rob_df.loc[idxs, "p_one_sided_raw"].tolist())
        ]

    rob_df = pd.concat([rob_df, sub_df], ignore_index=True)
    rob_df.to_csv(output_dir / "ablation_and_robustness.csv", index=False)
    partial_path = output_dir / "ablation_and_robustness_partial.csv"
    if partial_path.exists():
        partial_path.unlink()

    # Append key L2 robustness runs to experiment_log.csv
    exp_log_path = output_dir / "experiment_log.csv"
    if exp_log_path.exists():
        base_log = pd.read_csv(exp_log_path)
        now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        extra_rows = []
        sub_l2 = rob_df[rob_df["level"].isin(["L2", "L4", "add_Outgroup_Rival", "add_Antielite_Corrupt", "add_Direct_Anger", "add_Expressive_Struct"])]
        for idx, r in sub_l2.iterrows():
            extra_rows.append(
                {
                    "run_id": f"ex4_rob_{idx+1:03d}",
                    "date_utc": now_utc,
                    "data_version": DATA_VERSION,
                    "split": f"{r['group']}:{r['scenario']}",
                    "variant": "v2_robustness",
                    "model": r["model"],
                    "level": r["level"],
                    "hyperparam": r["hyperparam"],
                    "ap": r["AP"],
                    "roc_auc": r["ROC_AUC"],
                    "delta_ap_vs_L1b": r["delta_AP_vs_ref"],
                    "ci_page_vs_L1b": r["ci_page_str"],
                    "note": "BLIND Ex3-untouched" if r["blind_from_ex3"] else "robustness/ablation",
                }
            )
        pd.concat([base_log, pd.DataFrame(extra_rows)], ignore_index=True).to_csv(exp_log_path, index=False)

    print(f"\nSaved outputs/ablation_and_robustness.csv ({len(rob_df)} rows)")
    print(f"Saved outputs/per_page_ap_breakdown.csv ({len(per_page_df)} pages)")
    print("\n--- KEY L2 ROBUSTNESS SNAPSHOT (vs L1b) ---")
    snap = rob_df[rob_df["level"] == "L2"][["group", "scenario", "blind_from_ex3", "model", "n_test", "AP", "delta_AP_vs_ref", "ci_page_str", "p_one_sided_holm"]]
    print(snap.to_string(index=False))
    return rob_df


if __name__ == "__main__":
    run_robustness()
