"""
Paired post-level and page-clustered bootstrap CIs, bootstrap p-values,
and Holm-Bonferroni step-down multiple-comparison adjustment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Exact step-down Holm-Bonferroni adjusted p-values (preserving input order)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        factor = m - rank
        adj = min(1.0, p_val * factor)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def _bootstrap_p_values(samples: np.ndarray) -> tuple[float, float]:
    """
    Compute empirical one-sided (H1: delta > 0) and two-sided bootstrap p-values
    with +1 continuity correction: (1 + count) / (B + 1).
    """
    b = len(samples)
    if b == 0:
        return 1.0, 1.0
    p_one_sided_pos = (1.0 + float(np.sum(samples <= 0.0))) / (b + 1.0)
    p_one_sided_neg = (1.0 + float(np.sum(samples >= 0.0))) / (b + 1.0)
    p_two_sided = min(1.0, 2.0 * min(p_one_sided_pos, p_one_sided_neg))
    return p_one_sided_pos, p_two_sided


def paired_bootstrap_tests(
    y_true: np.ndarray,
    pages: np.ndarray,
    saved_probs: dict[tuple[str, str], np.ndarray],
    saved_rf_seed_probs: dict[str, list[np.ndarray]],
    pairs: list[tuple[str, str, str, str, str]],
    *,
    boot_levels: list[str] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
    schemes: tuple[str, ...] = ("Paired_Post", "Page_Clustered"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute paired Delta-AP 95% CIs and Holm-Bonferroni adjusted bootstrap p-values.

    Each element of `pairs` is (family, model, comparison_tag, high_level, low_level),
    where model is 'LR' or 'RF'.
    For RF, AP is computed separately per seed and averaged inside each bootstrap replicate
    (matching the audited Ex3 protocol).
    """
    if boot_levels is None:
        boot_levels = sorted({lvl for _, _, _, hi, lo in pairs for lvl in (hi, lo)})

    lr_needed = {lvl for _, m, _, hi, lo in pairs if m == "LR" for lvl in (hi, lo)}
    rf_needed = {lvl for _, m, _, hi, lo in pairs if m == "RF" for lvl in (hi, lo)}

    def eval_aps(idx: np.ndarray) -> dict[str, dict[str, float]]:
        y_sub = y_true[idx]
        lr_aps = {
            lvl: float(average_precision_score(y_sub, saved_probs[("LR", lvl)][idx]))
            for lvl in lr_needed
        }
        rf_aps = {
            lvl: float(
                np.mean(
                    [
                        average_precision_score(y_sub, p[idx])
                        for p in saved_rf_seed_probs[lvl]
                    ]
                )
            )
            for lvl in rf_needed
        }
        return {"LR": lr_aps, "RF": rf_aps}

    all_idx = np.arange(len(y_true))
    obs = eval_aps(all_idx)

    rng = np.random.default_rng(seed)
    n_obs = len(y_true)
    unique_pages = np.unique(pages)
    page_to_idx = {pg: np.where(pages == pg)[0] for pg in unique_pages}

    diff_draws: dict[tuple[str, str, str], list[float]] = {
        (scheme, m, tag): [] for scheme in schemes for _, m, tag, _, _ in pairs
    }
    abs_draws: dict[tuple[str, str, str], list[float]] = {
        (scheme, m, lvl): []
        for scheme in schemes
        for m, needed in (("LR", lr_needed), ("RF", rf_needed))
        for lvl in needed
    }

    if "Paired_Post" in schemes:
        for _ in range(n_boot):
            idx = rng.integers(0, n_obs, size=n_obs)
            if y_true[idx].sum() == 0:
                continue
            res = eval_aps(idx)
            for lvl in lr_needed:
                abs_draws[("Paired_Post", "LR", lvl)].append(res["LR"][lvl])
            for lvl in rf_needed:
                abs_draws[("Paired_Post", "RF", lvl)].append(res["RF"][lvl])
            for _, m, tag, hi, lo in pairs:
                diff_draws[("Paired_Post", m, tag)].append(res[m][hi] - res[m][lo])

    if "Page_Clustered" in schemes:
        for _ in range(n_boot):
            sampled_pages = rng.choice(unique_pages, size=len(unique_pages), replace=True)
            c_idx = np.concatenate([page_to_idx[pg] for pg in sampled_pages])
            if y_true[c_idx].sum() == 0:
                continue
            res = eval_aps(c_idx)
            for lvl in lr_needed:
                abs_draws[("Page_Clustered", "LR", lvl)].append(res["LR"][lvl])
            for lvl in rf_needed:
                abs_draws[("Page_Clustered", "RF", lvl)].append(res["RF"][lvl])
            for _, m, tag, hi, lo in pairs:
                diff_draws[("Page_Clustered", m, tag)].append(res[m][hi] - res[m][lo])

    # Build comparison dataframe
    comp_rows = []
    for fam, m, tag, hi, lo in pairs:
        obs_delta = obs[m][hi] - obs[m][lo]
        for scheme in schemes:
            arr = np.asarray(diff_draws[(scheme, m, tag)], dtype=float)
            ci_lo = float(np.percentile(arr, 2.5))
            ci_hi = float(np.percentile(arr, 97.5))
            p_one, p_two = _bootstrap_p_values(arr)
            comp_rows.append(
                {
                    "family": fam,
                    "model": m,
                    "comparison": tag,
                    "high_level": hi,
                    "low_level": lo,
                    "scheme": scheme,
                    "n_valid_boot": int(len(arr)),
                    "obs_delta_AP": round(float(obs_delta), 5),
                    "boot_mean_delta_AP": round(float(np.mean(arr)), 5),
                    "ci_low_2_5": round(ci_lo, 5),
                    "ci_high_97_5": round(ci_hi, 5),
                    "excludes_zero": bool(ci_lo > 0.0),
                    "p_one_sided_raw": round(float(p_one), 5),
                    "p_two_sided_raw": round(float(p_two), 5),
                }
            )

    comp_df = pd.DataFrame(comp_rows)
    comp_df["p_one_sided_holm"] = np.nan
    comp_df["p_two_sided_holm"] = np.nan
    for (fam, scheme), grp_idx in comp_df.groupby(["family", "scheme"]).groups.items():
        idx_list = list(grp_idx)
        comp_df.loc[idx_list, "p_one_sided_holm"] = [
            round(p, 5) for p in holm_bonferroni(comp_df.loc[idx_list, "p_one_sided_raw"].tolist())
        ]
        comp_df.loc[idx_list, "p_two_sided_holm"] = [
            round(p, 5) for p in holm_bonferroni(comp_df.loc[idx_list, "p_two_sided_raw"].tolist())
        ]

    # Build absolute CI dataframe
    abs_rows = []
    for scheme in schemes:
        for m, needed in (("LR", sorted(lr_needed)), ("RF", sorted(rf_needed))):
            for lvl in needed:
                arr = np.asarray(abs_draws[(scheme, m, lvl)], dtype=float)
                abs_rows.append(
                    {
                        "model": m,
                        "level": lvl,
                        "scheme": scheme,
                        "obs_AP": round(float(obs[m][lvl]), 5),
                        "ci_low_2_5": round(float(np.percentile(arr, 2.5)), 5),
                        "ci_high_97_5": round(float(np.percentile(arr, 97.5)), 5),
                    }
                )
    abs_df = pd.DataFrame(abs_rows)
    return comp_df, abs_df
