"""
Shared leak-free modeling primitives for Ex4 experiments and robustness checks.

Includes:
  - Frozen author-relative threshold computation (strictly from training slice)
  - ColumnTransformer preprocessing (OneHot PageName, StandardScaler numeric, optional TF-IDF)
  - Matched L1a-L4 baseline ladder builder
  - Independent per-level hyperparameter tuning on chronological inner 80/20 split
  - Fitting & scoring L0 Dummy, LR, and 5-seed Random Forest
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import AUTHOR_COL

META_CAT = [AUTHOR_COL]
TIME_NUM = ["post_hour", "post_dayofweek"]
LEN_NUM = ["word_count"]

DEFAULT_LR_GRID: list[float] = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
DEFAULT_RF_GRID: list[int | None] = [4, 8, 12, 16, None]
DEFAULT_RF_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)

L1A = "L1a: Author + Time"
L1B = "L1b: Author + Time + Length"
L2 = "L2: + Predefined Lex/Struct"
L3 = "L3: + TF-IDF (1-3g)"
L4 = "L4: Full (Lex/Struct + TF-IDF)"


@dataclass(frozen=True)
class LadderLevel:
    name: str
    short_code: str
    num_cols: list[str]
    use_tfidf: bool


def build_ladder(lex_feature_cols: list[str]) -> list[LadderLevel]:
    """Construct the symmetric 5-level evaluation ladder (L1a -> L4)."""
    return [
        LadderLevel(L1A, "L1a", TIME_NUM, False),
        LadderLevel(L1B, "L1b", TIME_NUM + LEN_NUM, False),
        LadderLevel(L2, "L2", TIME_NUM + LEN_NUM + lex_feature_cols, False),
        LadderLevel(L3, "L3", TIME_NUM + LEN_NUM, True),
        LadderLevel(L4, "L4", TIME_NUM + LEN_NUM + lex_feature_cols, True),
    ]


def apply_frozen_thresholds(
    train_raw: pd.DataFrame,
    eval_raw: pd.DataFrame,
    *,
    k_sigma: float = 1.0,
    min_posts: int = 10,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame]:
    """
    Freeze per-author thresholds strictly on train_raw:
      Y_{i,p} = 1 iff AngryRatio_{i,p} > mu_{p,train} + k_sigma * sigma_{p,train}
    requiring n_{p,train} >= min_posts and sigma_{p,train} > 0.
    """
    assert train_raw["parsed_date"].max() <= eval_raw["parsed_date"].min(), (
        "Temporal leakage inside apply_frozen_thresholds!"
    )
    stats = (
        train_raw.groupby(AUTHOR_COL)["angry_ratio"]
        .agg(author_mean="mean", author_std="std", author_n="count")
        .reset_index()
    )
    stats = stats[(stats["author_n"] >= min_posts) & (stats["author_std"] > 0)].copy()
    stats["threshold"] = stats["author_mean"] + k_sigma * stats["author_std"]

    tr = train_raw.merge(
        stats[[AUTHOR_COL, "threshold", "author_mean", "author_std"]],
        on=AUTHOR_COL,
        how="inner",
    )
    ev = eval_raw.merge(
        stats[[AUTHOR_COL, "threshold", "author_mean", "author_std"]],
        on=AUTHOR_COL,
        how="inner",
    )
    y_tr = (tr["angry_ratio"] > tr["threshold"]).astype(int).to_numpy()
    y_ev = (ev["angry_ratio"] > ev["threshold"]).astype(int).to_numpy()
    return tr, y_tr, ev, y_ev, stats


def make_preprocessor(num_cols: list[str], use_tfidf: bool) -> ColumnTransformer:
    transformers: list[tuple[str, Any, Any]] = [
        ("cat", OneHotEncoder(handle_unknown="ignore"), META_CAT),
        ("num", StandardScaler(), num_cols),
    ]
    if use_tfidf:
        transformers.append(
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 3),
                    min_df=5,
                    max_features=2500,
                    sublinear_tf=True,
                    token_pattern=r"(?u)\b[א-ת]{2,}\b",
                ),
                "tfidf_text",
            )
        )
    return ColumnTransformer(transformers=transformers)


def tune_hyperparameters_per_level(
    dev_raw: pd.DataFrame,
    ladder: list[LadderLevel],
    all_cols: list[str],
    *,
    tag: str = "v2_primary",
    lr_grid: list[float] = DEFAULT_LR_GRID,
    rf_grid: list[int | None] = DEFAULT_RF_GRID,
    k_sigma: float = 1.0,
    min_posts: int = 10,
    val_frac: float = 0.20,
    seed: int = 42,
) -> tuple[dict[tuple[str, str], Any], pd.DataFrame]:
    """
    Tune LR C and RF max_depth independently for EVERY ladder level on a
    chronological inner forward split of dev_raw (e.g., 80% sub-train / 20% val).
    """
    ordered = dev_raw.sort_values("parsed_date", kind="mergesort").reset_index(drop=True)
    cut = int(len(ordered) * (1.0 - val_frac))
    sub_tr_raw = ordered.iloc[:cut].copy()
    sub_val_raw = ordered.iloc[cut:].copy()

    sub_tr, y_sub_tr, sub_val, y_sub_val, _ = apply_frozen_thresholds(
        sub_tr_raw, sub_val_raw, k_sigma=k_sigma, min_posts=min_posts
    )
    if len(np.unique(y_sub_val)) < 2:
        raise ValueError(f"Validation slice for '{tag}' lacks both classes (pos={y_sub_val.sum()}).")

    best_params: dict[tuple[str, str], Any] = {}
    grid_rows: list[dict[str, Any]] = []

    for lvl in ladder:
        # Logistic Regression grid
        best_c, best_lr_ap = lr_grid[0], -1.0
        for c_val in lr_grid:
            pipe = Pipeline(
                [
                    ("prep", make_preprocessor(lvl.num_cols, lvl.use_tfidf)),
                    (
                        "clf",
                        LogisticRegression(
                            C=c_val,
                            max_iter=1000,
                            class_weight="balanced",
                            random_state=seed,
                        ),
                    ),
                ]
            )
            pipe.fit(sub_tr[all_cols], y_sub_tr)
            val_prob = pipe.predict_proba(sub_val[all_cols])[:, 1]
            val_ap = float(average_precision_score(y_sub_val, val_prob))
            val_roc = float(roc_auc_score(y_sub_val, val_prob))
            grid_rows.append(
                {
                    "run_tag": tag,
                    "level": lvl.name,
                    "short_code": lvl.short_code,
                    "model": "LR",
                    "param_name": "C",
                    "param_value": str(c_val),
                    "val_ap": round(val_ap, 5),
                    "val_roc_auc": round(val_roc, 5),
                    "n_sub_train": int(len(sub_tr)),
                    "n_val": int(len(sub_val)),
                    "val_pos_rate": round(float(y_sub_val.mean()), 4),
                    "selected": False,
                }
            )
            if val_ap > best_lr_ap:
                best_lr_ap, best_c = val_ap, c_val

        best_params[("LR", lvl.name)] = best_c
        for r in reversed(grid_rows):
            if (
                r["run_tag"] == tag
                and r["level"] == lvl.name
                and r["model"] == "LR"
                and r["param_value"] == str(best_c)
            ):
                r["selected"] = True
                break

        # Random Forest grid
        best_d, best_rf_ap = rf_grid[0], -1.0
        for d_val in rf_grid:
            pipe = Pipeline(
                [
                    ("prep", make_preprocessor(lvl.num_cols, lvl.use_tfidf)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=300,
                            max_depth=d_val,
                            min_samples_leaf=3,
                            class_weight="balanced",
                            random_state=seed,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
            pipe.fit(sub_tr[all_cols], y_sub_tr)
            val_prob = pipe.predict_proba(sub_val[all_cols])[:, 1]
            val_ap = float(average_precision_score(y_sub_val, val_prob))
            val_roc = float(roc_auc_score(y_sub_val, val_prob))
            grid_rows.append(
                {
                    "run_tag": tag,
                    "level": lvl.name,
                    "short_code": lvl.short_code,
                    "model": "RF",
                    "param_name": "max_depth",
                    "param_value": "None" if d_val is None else str(d_val),
                    "val_ap": round(val_ap, 5),
                    "val_roc_auc": round(val_roc, 5),
                    "n_sub_train": int(len(sub_tr)),
                    "n_val": int(len(sub_val)),
                    "val_pos_rate": round(float(y_sub_val.mean()), 4),
                    "selected": False,
                }
            )
            if val_ap > best_rf_ap:
                best_rf_ap, best_d = val_ap, d_val

        best_params[("RF", lvl.name)] = best_d
        d_str = "None" if best_d is None else str(best_d)
        for r in reversed(grid_rows):
            if (
                r["run_tag"] == tag
                and r["level"] == lvl.name
                and r["model"] == "RF"
                and r["param_value"] == d_str
            ):
                r["selected"] = True
                break

    return best_params, pd.DataFrame(grid_rows)


def fit_and_score_ladder(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    ladder: list[LadderLevel],
    all_cols: list[str],
    best_params: dict[tuple[str, str], Any],
    *,
    rf_seeds: tuple[int, ...] = DEFAULT_RF_SEEDS,
    include_dummy: bool = True,
) -> dict[str, Any]:
    """Fit L0 Dummy, LR, and 5-seed RF across the ladder and return scores + probabilities."""
    rows: list[dict[str, Any]] = []
    rf_seed_rows: list[dict[str, Any]] = []
    saved_probs: dict[tuple[str, str], np.ndarray] = {}
    saved_preds: dict[tuple[str, str], np.ndarray] = {}
    saved_rf_seed_probs: dict[str, list[np.ndarray]] = {}

    if include_dummy:
        dummy = DummyClassifier(strategy="prior")
        dummy.fit(train_df[[AUTHOR_COL]], y_train)
        d_prob = dummy.predict_proba(test_df[[AUTHOR_COL]])[:, 1]
        d_pred = dummy.predict(test_df[[AUTHOR_COL]])
        saved_probs[("Dummy", "L0")] = d_prob
        saved_preds[("Dummy", "L0")] = d_pred
        rows.append(
            {
                "Model": "Dummy Prior",
                "Model_Family": "Dummy",
                "Level": "L0: Prior / Majority",
                "Short_Code": "L0",
                "Hyperparam": "prior",
                "AP": float(average_precision_score(y_test, d_prob)),
                "AP_SD": 0.0,
                "ROC_AUC": float(roc_auc_score(y_test, d_prob)),
                "Macro_F1": float(f1_score(y_test, d_pred, average="macro")),
                "Prec_C1": 0.0,
                "Rec_C1": 0.0,
            }
        )

    for lvl in ladder:
        c_val = best_params[("LR", lvl.name)]
        lr_pipe = Pipeline(
            [
                ("prep", make_preprocessor(lvl.num_cols, lvl.use_tfidf)),
                (
                    "clf",
                    LogisticRegression(
                        C=c_val,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )
        lr_pipe.fit(train_df[all_cols], y_train)
        p_lr = lr_pipe.predict_proba(test_df[all_cols])[:, 1]
        yhat_lr = lr_pipe.predict(test_df[all_cols])
        saved_probs[("LR", lvl.name)] = p_lr
        saved_preds[("LR", lvl.name)] = yhat_lr

        rows.append(
            {
                "Model": f"LogReg (C={c_val})",
                "Model_Family": "LR",
                "Level": lvl.name,
                "Short_Code": lvl.short_code,
                "Hyperparam": f"C={c_val}",
                "AP": float(average_precision_score(y_test, p_lr)),
                "AP_SD": 0.0,
                "ROC_AUC": float(roc_auc_score(y_test, p_lr)),
                "Macro_F1": float(f1_score(y_test, yhat_lr, average="macro")),
                "Prec_C1": float(precision_score(y_test, yhat_lr, zero_division=0)),
                "Rec_C1": float(recall_score(y_test, yhat_lr, zero_division=0)),
            }
        )

        # Random Forest across seeds
        d_val = best_params[("RF", lvl.name)]
        rf_aps, rf_rocs, rf_f1s, rf_precs, rf_recs = [], [], [], [], []
        prob_sum = np.zeros(len(y_test), dtype=float)
        seed_probs_list: list[np.ndarray] = []
        level_entries: list[dict[str, Any]] = []

        for sd in rf_seeds:
            rf_pipe = Pipeline(
                [
                    ("prep", make_preprocessor(lvl.num_cols, lvl.use_tfidf)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=300,
                            max_depth=d_val,
                            min_samples_leaf=3,
                            class_weight="balanced",
                            random_state=sd,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
            rf_pipe.fit(train_df[all_cols], y_train)
            p_rf = rf_pipe.predict_proba(test_df[all_cols])[:, 1]
            yhat_rf = rf_pipe.predict(test_df[all_cols])
            seed_probs_list.append(p_rf)
            prob_sum += p_rf / len(rf_seeds)

            ap_v = float(average_precision_score(y_test, p_rf))
            roc_v = float(roc_auc_score(y_test, p_rf))
            f1_v = float(f1_score(y_test, yhat_rf, average="macro"))
            prec_v = float(precision_score(y_test, yhat_rf, zero_division=0))
            rec_v = float(recall_score(y_test, yhat_rf, zero_division=0))

            rf_aps.append(ap_v)
            rf_rocs.append(roc_v)
            rf_f1s.append(f1_v)
            rf_precs.append(prec_v)
            rf_recs.append(rec_v)

            level_entries.append(
                {
                    "Level": lvl.name,
                    "Short_Code": lvl.short_code,
                    "Seed": sd,
                    "max_depth": "None" if d_val is None else d_val,
                    "AP": round(ap_v, 5),
                    "ROC_AUC": round(roc_v, 5),
                    "Macro_F1": round(f1_v, 5),
                    "Prec_C1": round(prec_v, 5),
                    "Rec_C1": round(rec_v, 5),
                }
            )

        saved_rf_seed_probs[lvl.name] = seed_probs_list
        saved_probs[("RF", lvl.name)] = prob_sum
        saved_preds[("RF", lvl.name)] = (prob_sum >= 0.5).astype(int)

        mean_ap = float(np.mean(rf_aps))
        sd_ap = float(np.std(rf_aps))
        for entry in level_entries:
            entry["Level_Mean_AP"] = round(mean_ap, 5)
            entry["Level_SD_AP"] = round(sd_ap, 5)
            rf_seed_rows.append(entry)

        d_label = "None" if d_val is None else str(d_val)
        rows.append(
            {
                "Model": f"RF {len(rf_seeds)}-seed (d={d_label})",
                "Model_Family": "RF",
                "Level": lvl.name,
                "Short_Code": lvl.short_code,
                "Hyperparam": f"max_depth={d_label}",
                "AP": mean_ap,
                "AP_SD": sd_ap,
                "ROC_AUC": float(np.mean(rf_rocs)),
                "Macro_F1": float(np.mean(rf_f1s)),
                "Prec_C1": float(np.mean(rf_precs)),
                "Rec_C1": float(np.mean(rf_recs)),
            }
        )

    return {
        "metrics_df": pd.DataFrame(rows),
        "rf_seed_df": pd.DataFrame(rf_seed_rows),
        "saved_probs": saved_probs,
        "saved_preds": saved_preds,
        "saved_rf_seed_probs": saved_rf_seed_probs,
    }
