"""
Main Ex4 Experimental Pipeline (Primary Lexicon v2 + Transparent v1 Comparison).

Runs:
  1. Primary Lexicon v2 on chronological 70/30 split with independent per-level
     hyperparameter tuning on the inner 56/14 forward validation split.
     (Explicitly discloses that the 2019-11-12..2020-03-31 test window is a
     non-blind re-evaluation of the Ex3 pilot test set.)
  2. 1,000-replicate paired post-level & page-clustered bootstrap 95% CIs +
     one-sided/two-sided bootstrap p-values + Holm-Bonferroni correction.
  3. Confusion matrices and practical analyst-workload translation ("so what").
  4. Side-by-side Lexicon v1 (Ex3) comparison: (a) exact Ex3 fixed hyperparams
     (C=2.0, d=16) and (b) matched per-level tuned hyperparams.
  5. Stratified 50 FP + 50 FN error analysis export (GITIGNORED private_coding/).
  6. Experiment log (outputs/experiment_log.csv).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.lexicon import (
    LEXICON_V1_PATH,
    LEXICON_V2_PATH,
    add_lexicon_features,
    compile_lexicon,
    extract_lexical_matches,
)
from src.modeling import (
    L1A,
    L1B,
    L2,
    L3,
    L4,
    LEN_NUM,
    META_CAT,
    TIME_NUM,
    apply_frozen_thresholds,
    build_ladder,
    fit_and_score_ladder,
    tune_hyperparameters_per_level,
)
from src.preprocessing import (
    ANGRY_COL,
    AUTHOR_COL,
    DEFAULT_CSV_PATH,
    DEFAULT_OUTPUT_DIR,
    POST_ID_COL,
    chronological_split,
    load_and_clean,
)
from src.stats_tests import paired_bootstrap_tests

PRIVATE_DIR = DEFAULT_OUTPUT_DIR / "private_coding"
DATA_VERSION = "AllPosts201811_202003_N4_11876"


def _fmt_ci(lo: float, hi: float) -> str:
    return f"[{lo:+.3f}, {hi:+.3f}]"


def _fmt_abs_ci(lo: float, hi: float) -> str:
    return f"[{lo:.3f}, {hi:.3f}]"


def _stratified_error_sample(df_err: pd.DataFrame, n_target: int = 50, seed: int = 42) -> pd.DataFrame:
    """
    Stratify error sampling across active pages (round-robin after shuffling within page)
    so no single high-volume page dominates the 50 FP + 50 FN error audit.
    """
    if len(df_err) <= n_target:
        return df_err.copy()
    rng = np.random.default_rng(seed)
    buckets: dict[str, list[int]] = {}
    for pg, grp in df_err.groupby(AUTHOR_COL):
        idxs = grp.index.to_numpy().copy()
        rng.shuffle(idxs)
        buckets[str(pg)] = [int(i) for i in idxs]

    pages = sorted(buckets.keys())
    chosen: list[int] = []
    while len(chosen) < n_target:
        added = False
        for pg in pages:
            if buckets[pg]:
                chosen.append(buckets[pg].pop())
                added = True
                if len(chosen) >= n_target:
                    break
        if not added:
            break
    return df_err.loc[chosen].copy()


def _build_main_table(
    metrics_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    abs_df: pd.DataFrame,
    *,
    n_test: int,
    n_pages_test: int,
    prevalence: float,
) -> pd.DataFrame:
    """Build 3-second main results table with Delta-AP [95% Page-Clustered CI] inline."""
    page_comp = comp_df[comp_df["scheme"] == "Page_Clustered"]
    page_abs = abs_df[abs_df["scheme"] == "Page_Clustered"]

    out_rows = []
    for _, r in metrics_df.iterrows():
        fam = r["Model_Family"]
        lvl = r["Level"]
        row = {
            "Short_Code": r["Short_Code"],
            "Level": lvl,
            "Model": r["Model"],
            "Model_Family": fam,
            "Hyperparam": r["Hyperparam"],
            "AP": round(float(r["AP"]), 4),
            "AP_SD": round(float(r["AP_SD"]), 4),
            "AP_95CI_Page": "",
            "Delta_AP_vs_L1a": "",
            "CI_Page_vs_L1a": "",
            "p_one_holm_vs_L1a": "",
            "Delta_AP_vs_L1b": "",
            "CI_Page_vs_L1b": "",
            "p_one_holm_vs_L1b": "",
            "ROC_AUC": round(float(r["ROC_AUC"]), 4),
            "Macro_F1": round(float(r["Macro_F1"]), 4),
            "Prec_C1": round(float(r["Prec_C1"]), 4),
            "Rec_C1": round(float(r["Rec_C1"]), 4),
            "N_test": int(n_test),
            "n_pages_test": int(n_pages_test),
            "prevalence": round(float(prevalence), 4),
        }
        abs_m = page_abs[(page_abs["model"] == fam) & (page_abs["level"] == lvl)]
        if not abs_m.empty:
            a = abs_m.iloc[0]
            row["AP_95CI_Page"] = _fmt_abs_ci(a["ci_low_2_5"], a["ci_high_97_5"])

        for ref_tag, col_d, col_ci, col_p in (
            ("L1a", "Delta_AP_vs_L1a", "CI_Page_vs_L1a", "p_one_holm_vs_L1a"),
            ("L1b", "Delta_AP_vs_L1b", "CI_Page_vs_L1b", "p_one_holm_vs_L1b"),
        ):
            comp_name = f"{r['Short_Code']}_vs_{ref_tag}"
            cm = page_comp[(page_comp["model"] == fam) & (page_comp["comparison"] == comp_name)]
            if not cm.empty:
                c = cm.iloc[0]
                row[col_d] = f"{c['obs_delta_AP']:+.4f}"
                row[col_ci] = _fmt_ci(c["ci_low_2_5"], c["ci_high_97_5"])
                row[col_p] = round(float(c["p_one_sided_holm"]), 5)
        out_rows.append(row)
    return pd.DataFrame(out_rows)


def _compute_confusion_and_impact(
    y_test: np.ndarray,
    saved_preds: dict[tuple[str, str], np.ndarray],
    levels: list[str],
) -> pd.DataFrame:
    """Compute confusion matrix counts and practical analyst-workload metrics per 1,000 posts."""
    n = len(y_test)
    base_rate = float(y_test.mean())
    rows = []
    for lvl in levels:
        for fam in ("LR", "RF"):
            yhat = saved_preds[(fam, lvl)]
            tn, fp, fn, tp = confusion_matrix(y_test, yhat).ravel()
            n_flagged = int(tp + fp)
            prec = tp / n_flagged if n_flagged else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            lift = prec / base_rate if base_rate > 0 else 0.0
            alerts_per_1k = 1000.0 * n_flagged / n
            tp_per_1k = 1000.0 * tp / n
            fp_per_tp = fp / tp if tp > 0 else float("nan")
            rows.append(
                {
                    "Level": lvl,
                    "Model_Family": fam,
                    "N_test": int(n),
                    "N_pos": int(tp + fn),
                    "Base_Rate": round(base_rate, 4),
                    "TN": int(tn),
                    "FP": int(fp),
                    "FN": int(fn),
                    "TP": int(tp),
                    "Alert_Rate_Pct": round(100.0 * n_flagged / n, 2),
                    "Precision_C1": round(float(prec), 4),
                    "Recall_C1": round(float(rec), 4),
                    "Precision_Lift_vs_Prior": round(float(lift), 2),
                    "Alerts_per_1000_Posts": round(float(alerts_per_1k), 1),
                    "TPs_Caught_per_1000_Posts": round(float(tp_per_1k), 1),
                    "False_Alarms_per_TP": round(float(fp_per_tp), 2) if not np.isnan(fp_per_tp) else None,
                }
            )
    return pd.DataFrame(rows)


def run_ex4_experiments(
    csv_path: Path = DEFAULT_CSV_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    _, df_clean, _ = load_and_clean(csv_path, strict_expected_counts=True)

    # ------------------------------------------------------------------
    # 1. PRIMARY RUN: Lexicon v2 (Per-level 56/14 Tuning)
    # ------------------------------------------------------------------
    lex_v2 = compile_lexicon(LEXICON_V2_PATH)
    df_v2 = add_lexicon_features(df_clean, lex_v2)
    dev_v2, test_v2 = chronological_split(df_v2, train_frac=0.70)

    ladder_v2 = build_ladder(lex_v2.all_feature_cols)
    all_cols_v2 = META_CAT + TIME_NUM + LEN_NUM + lex_v2.all_feature_cols + ["tfidf_text"]

    print("=== [1/3] TUNING LEXICON v2 PER LEVEL (56% SUB-TRAIN / 14% VAL) ===")
    best_params_v2, tuning_v2 = tune_hyperparameters_per_level(
        dev_v2, ladder_v2, all_cols_v2, tag="v2_primary_70_30", k_sigma=1.0, seed=seed
    )
    for (m, lvl), val in best_params_v2.items():
        print(f"  {m} | {lvl:<32} -> {val}")

    train_v2, y_train, test_v2_ev, y_test, stats_v2 = apply_frozen_thresholds(
        dev_v2, test_v2, k_sigma=1.0, min_posts=10
    )
    res_v2 = fit_and_score_ladder(
        train_v2, y_train, test_v2_ev, y_test, ladder_v2, all_cols_v2, best_params_v2
    )

    pairs_main = [
        ("primary_L2", "LR", "L2_vs_L1a", L2, L1A),
        ("primary_L2", "LR", "L2_vs_L1b", L2, L1B),
        ("primary_L2", "RF", "L2_vs_L1a", L2, L1A),
        ("primary_L2", "RF", "L2_vs_L1b", L2, L1B),
        ("secondary_L4", "LR", "L4_vs_L1a", L4, L1A),
        ("secondary_L4", "LR", "L4_vs_L1b", L4, L1B),
        ("secondary_L4", "RF", "L4_vs_L1a", L4, L1A),
        ("secondary_L4", "RF", "L4_vs_L1b", L4, L1B),
    ]
    print("\n=== RUNNING 1,000-DRAW POST & PAGE-CLUSTERED BOOTSTRAP (v2) ===")
    test_pages = test_v2_ev[AUTHOR_COL].to_numpy()
    comp_v2, abs_v2 = paired_bootstrap_tests(
        y_test,
        test_pages,
        res_v2["saved_probs"],
        res_v2["saved_rf_seed_probs"],
        pairs_main,
        boot_levels=[L1A, L1B, L2, L3, L4],
        n_boot=n_boot,
        seed=seed,
    )

    n_test = len(y_test)
    n_pages_test = int(test_v2_ev[AUTHOR_COL].nunique())
    prev_test = float(y_test.mean())

    main_table_v2 = _build_main_table(
        res_v2["metrics_df"], comp_v2, abs_v2,
        n_test=n_test, n_pages_test=n_pages_test, prevalence=prev_test,
    )
    main_table_v2.to_csv(output_dir / "ex4_baseline_ladder_v2.csv", index=False)
    res_v2["rf_seed_df"].to_csv(output_dir / "rf_per_seed_log_v2.csv", index=False)
    comp_v2.to_csv(output_dir / "bootstrap_ci_and_tests_v2.csv", index=False)
    abs_v2.to_csv(output_dir / "bootstrap_abs_ap_v2.csv", index=False)

    impact_df = _compute_confusion_and_impact(
        y_test, res_v2["saved_preds"], [L1A, L1B, L2, L3, L4]
    )
    impact_df.to_csv(output_dir / "confusion_and_practical_impact.csv", index=False)

    # Save numeric-only predictions for figures and per-page breakdowns (NO text)
    npz_payload = {
        "y_test": y_test,
        "pages": test_pages.astype(str),
        "parsed_date_epoch": test_v2_ev["parsed_date"].astype("int64").to_numpy(),
        "total_reactions": test_v2_ev["total_reactions"].to_numpy(),
        "angry_ratio": test_v2_ev["angry_ratio"].to_numpy(),
        "threshold": test_v2_ev["threshold"].to_numpy(),
        "prob_Dummy_L0": res_v2["saved_probs"][("Dummy", "L0")],
    }
    for lvl in [L1A, L1B, L2, L3, L4]:
        sc = [x.short_code for x in ladder_v2 if x.name == lvl][0]
        npz_payload[f"prob_LR_{sc}"] = res_v2["saved_probs"][("LR", lvl)]
        npz_payload[f"prob_RF_{sc}"] = res_v2["saved_probs"][("RF", lvl)]
        npz_payload[f"pred_LR_{sc}"] = res_v2["saved_preds"][("LR", lvl)]
        npz_payload[f"pred_RF_{sc}"] = res_v2["saved_preds"][("RF", lvl)]
    np.savez(output_dir / "test_predictions_v2.npz", **npz_payload)

    # ------------------------------------------------------------------
    # 2. SIDE-BY-SIDE COMPARISON: Lexicon v1 (Ex3)
    # ------------------------------------------------------------------
    lex_v1 = compile_lexicon(LEXICON_V1_PATH)
    df_v1 = add_lexicon_features(df_clean, lex_v1)
    dev_v1, test_v1 = chronological_split(df_v1, train_frac=0.70)
    ladder_v1 = build_ladder(lex_v1.all_feature_cols)
    all_cols_v1 = META_CAT + TIME_NUM + LEN_NUM + lex_v1.all_feature_cols + ["tfidf_text"]

    print("\n=== [2/3] RUNNING LEXICON v1 (EX3) SIDE-BY-SIDE COMPARISON ===")
    best_params_v1, tuning_v1 = tune_hyperparameters_per_level(
        dev_v1, ladder_v1, all_cols_v1, tag="v1_ex3_tuned_70_30", k_sigma=1.0, seed=seed
    )
    train_v1, y_train_v1, test_v1_ev, y_test_v1, _ = apply_frozen_thresholds(
        dev_v1, test_v1, k_sigma=1.0, min_posts=10
    )
    assert np.array_equal(y_test, y_test_v1), "Test labels must match identically between v1 and v2!"

    # (a) v1 per-level tuned
    res_v1_tuned = fit_and_score_ladder(
        train_v1, y_train_v1, test_v1_ev, y_test_v1, ladder_v1, all_cols_v1, best_params_v1
    )
    comp_v1_tuned, _ = paired_bootstrap_tests(
        y_test_v1,
        test_v1_ev[AUTHOR_COL].to_numpy(),
        res_v1_tuned["saved_probs"],
        res_v1_tuned["saved_rf_seed_probs"],
        pairs_main,
        n_boot=n_boot,
        seed=seed,
        schemes=("Page_Clustered",),
    )

    # (b) v1 exact Ex3 fixed hyperparams (C=2.0, d=16)
    fixed_params_v1 = {
        (m, lvl.name): (2.0 if m == "LR" else 16)
        for lvl in ladder_v1
        for m in ("LR", "RF")
    }
    res_v1_fixed = fit_and_score_ladder(
        train_v1, y_train_v1, test_v1_ev, y_test_v1, ladder_v1, all_cols_v1, fixed_params_v1
    )
    comp_v1_fixed, _ = paired_bootstrap_tests(
        y_test_v1,
        test_v1_ev[AUTHOR_COL].to_numpy(),
        res_v1_fixed["saved_probs"],
        res_v1_fixed["saved_rf_seed_probs"],
        pairs_main,
        n_boot=n_boot,
        seed=seed,
        schemes=("Page_Clustered",),
    )

    def _pack_v1_v2(label: str, metrics: pd.DataFrame, comp: pd.DataFrame, status: str) -> pd.DataFrame:
        out = []
        for _, r in metrics.iterrows():
            if r["Model_Family"] == "Dummy":
                continue
            fam = r["Model_Family"]
            sc = r["Short_Code"]
            cm = comp[(comp["model"] == fam) & (comp["comparison"] == f"{sc}_vs_L1b")]
            d_ap = float(cm.iloc[0]["obs_delta_AP"]) if not cm.empty else np.nan
            ci_str = (
                _fmt_ci(cm.iloc[0]["ci_low_2_5"], cm.iloc[0]["ci_high_97_5"])
                if not cm.empty
                else ""
            )
            out.append(
                {
                    "Variant": label,
                    "Test_Window_Status": status,
                    "Level": r["Level"],
                    "Short_Code": sc,
                    "Model_Family": fam,
                    "Hyperparam": r["Hyperparam"],
                    "AP": round(float(r["AP"]), 4),
                    "AP_SD": round(float(r["AP_SD"]), 4),
                    "ROC_AUC": round(float(r["ROC_AUC"]), 4),
                    "Macro_F1": round(float(r["Macro_F1"]), 4),
                    "Delta_AP_vs_L1b": round(d_ap, 4) if not np.isnan(d_ap) else None,
                    "CI_Page_vs_L1b": ci_str,
                }
            )
        return pd.DataFrame(out)

    status_note = "non_blind_re_eval_of_Ex3_test_window_2019-11-12_to_2020-03-31"
    v1_v2_df = pd.concat(
        [
            _pack_v1_v2("v1_Ex3_fixed_C2_d16", res_v1_fixed["metrics_df"], comp_v1_fixed, status_note),
            _pack_v1_v2("v1_per_level_tuned", res_v1_tuned["metrics_df"], comp_v1_tuned, status_note),
            _pack_v1_v2("v2_primary_tuned", res_v2["metrics_df"], comp_v2[comp_v2["scheme"] == "Page_Clustered"], status_note),
        ],
        ignore_index=True,
    )
    v1_v2_df.to_csv(output_dir / "ex4_v1_vs_v2_comparison.csv", index=False)

    tuning_all = pd.concat([tuning_v2, tuning_v1], ignore_index=True)
    tuning_all.to_csv(output_dir / "hyperparam_tuning_log.csv", index=False)

    # ------------------------------------------------------------------
    # 3. STRATIFIED 50 FP + 50 FN ERROR ANALYSIS (GITIGNORED private_coding/)
    # ------------------------------------------------------------------
    print("\n=== [3/3] EXPORTING STRATIFIED 50 FP + 50 FN ERROR SAMPLE ===")
    err_df = test_v2_ev[
        [
            POST_ID_COL,
            AUTHOR_COL,
            "parsed_date",
            "word_count",
            "has_url",
            "total_reactions",
            ANGRY_COL,
            "angry_ratio",
            "threshold",
            "clean_text",
        ]
    ].copy()
    err_df["y_true"] = y_test
    err_df["lr_l2_pred"] = res_v2["saved_preds"][("LR", L2)]
    err_df["lr_l2_prob"] = np.round(res_v2["saved_probs"][("LR", L2)], 4)
    err_df["rf_l2_prob"] = np.round(res_v2["saved_probs"][("RF", L2)], 4)
    err_df["lr_l4_pred"] = res_v2["saved_preds"][("LR", L4)]
    err_df["lr_l4_prob"] = np.round(res_v2["saved_probs"][("LR", L4)], 4)
    err_df["margin_from_threshold"] = np.round(err_df["angry_ratio"] - err_df["threshold"], 5)
    err_df["low_denom_lt50"] = (err_df["total_reactions"] < 50).astype(int)
    err_df["near_threshold_0_01"] = (err_df["margin_from_threshold"].abs() <= 0.01).astype(int)

    # Annotate matched Lexicon v2 categories & tokens for easier human coding
    matched_cats_col = []
    matched_toks_col = []
    for txt in err_df["clean_text"]:
        cats_hit = []
        toks_hit = []
        for cat in lex_v2.lexical:
            hits = extract_lexical_matches(str(txt), cat, apply_exclusions=True)
            if hits:
                cats_hit.append(cat.feature_name)
                toks_hit.extend(sorted(set(hits)))
        for st in lex_v2.structural:
            if st.pattern.search(str(txt)):
                cats_hit.append(st.feature_name)
        matched_cats_col.append("; ".join(cats_hit))
        matched_toks_col.append("; ".join(toks_hit))
    err_df["matched_lex_categories"] = matched_cats_col
    err_df["matched_lex_tokens"] = matched_toks_col

    fp_all = err_df[(err_df["y_true"] == 0) & (err_df["lr_l2_pred"] == 1)].copy()
    fn_all = err_df[(err_df["y_true"] == 1) & (err_df["lr_l2_pred"] == 0)].copy()

    fp_50 = _stratified_error_sample(fp_all, n_target=50, seed=seed).assign(err_type="FP")
    fn_50 = _stratified_error_sample(fn_all, n_target=50, seed=seed + 1).assign(err_type="FN")
    err_100 = pd.concat([fp_50, fn_50], ignore_index=True)
    err_100.insert(0, "error_id", [f"{r['err_type']}_{i+1:02d}" for i, r in enumerate(err_100.to_dict("records"))])
    err_100["mechanism_code"] = ""
    err_100["fixable_or_label_noise"] = ""
    err_100["paraphrased_summary"] = ""
    err_100["notes"] = ""
    err_100_path = PRIVATE_DIR / "error_analysis_100.csv"
    err_100.to_csv(err_100_path, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 4. EXPERIMENT LOG & SUMMARY METADATA
    # ------------------------------------------------------------------
    exp_log_rows = []
    for idx, r in v1_v2_df.iterrows():
        exp_log_rows.append(
            {
                "run_id": f"ex4_main_{idx+1:02d}",
                "date_utc": now_utc,
                "data_version": DATA_VERSION,
                "split": "70/30_chrono_non_blind_Ex3_window",
                "variant": r["Variant"],
                "model": r["Model_Family"],
                "level": r["Short_Code"],
                "hyperparam": r["Hyperparam"],
                "ap": r["AP"],
                "roc_auc": r["ROC_AUC"],
                "delta_ap_vs_L1b": r["Delta_AP_vs_L1b"],
                "ci_page_vs_L1b": r["CI_Page_vs_L1b"],
                "note": "Primary Ex4 ladder & v1 comparison",
            }
        )
    pd.DataFrame(exp_log_rows).to_csv(output_dir / "experiment_log.csv", index=False)

    # Save concise run metadata
    primary_l2 = comp_v2[(comp_v2["family"] == "primary_L2") & (comp_v2["scheme"] == "Page_Clustered")]
    n_sig_raw = int(primary_l2["excludes_zero"].sum())
    n_sig_holm = int((primary_l2["p_one_sided_holm"] < 0.05).sum())
    decision = (
        "FULL_SUPPORT"
        if n_sig_holm == 4
        else ("PARTIAL_SUPPORT" if n_sig_raw > 0 else "NO_SUPPORT_INCONCLUSIVE")
    )
    meta = {
        "run_timestamp_utc": now_utc,
        "lexicon_v2_features": lex_v2.all_feature_cols,
        "lexicon_v1_features": lex_v1.all_feature_cols,
        "n_dev_eligible": int(len(train_v2)),
        "dev_pos_rate": round(float(y_train.mean()), 4),
        "n_test_eligible": int(n_test),
        "test_pos_rate": round(float(prev_test), 4),
        "n_pages_dev_eligible": int(len(stats_v2)),
        "n_pages_test_active": int(n_pages_test),
        "test_window_start_utc": str(test_v2_ev["parsed_date"].min()),
        "test_window_end_utc": str(test_v2_ev["parsed_date"].max()),
        "n_boot": n_boot,
        "random_seed": seed,
        "primary_L2_page_ci_excludes_zero_count": n_sig_raw,
        "primary_L2_holm_p_lt_005_count": n_sig_holm,
        "decision_rule_outcome": decision,
        "error_sample_fp_count": int(len(fp_50)),
        "error_sample_fn_count": int(len(fn_50)),
        "error_sample_pages_fp": int(fp_50[AUTHOR_COL].nunique()),
        "error_sample_pages_fn": int(fn_50[AUTHOR_COL].nunique()),
    }
    (output_dir / "ex4_run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("\n=== MAIN TABLE (LEXICON v2, 70/30 TEST) ===")
    print(main_table_v2[["Short_Code", "Model", "AP", "AP_95CI_Page", "Delta_AP_vs_L1a", "CI_Page_vs_L1a", "Delta_AP_vs_L1b", "CI_Page_vs_L1b", "ROC_AUC"]].to_string(index=False))
    print(f"\nDecision Rule Outcome (Primary L2): {decision} ({n_sig_raw}/4 CIs > 0; {n_sig_holm}/4 Holm p < 0.05)")
    print(f"Exported stratified 50 FP + 50 FN to {err_100_path} (FP pages={meta['error_sample_pages_fp']}, FN pages={meta['error_sample_pages_fn']})")
    return {
        "main_table_v2": main_table_v2,
        "comp_v2": comp_v2,
        "v1_v2": v1_v2_df,
        "impact": impact_df,
    }


if __name__ == "__main__":
    run_ex4_experiments()
