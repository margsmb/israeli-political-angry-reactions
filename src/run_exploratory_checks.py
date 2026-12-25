"""
Exploratory post-hoc checks computed strictly from already-saved Ex4 predictions
(outputs/test_predictions_v2.npz). ZERO primary model retraining, ZERO changes
to original Ex4 CSV outputs.

Produces outputs/exploratory_l4_vs_l3_and_topk.csv containing:
  1. Exploratory paired page-clustered bootstrap (1,000 draws, seed 42) comparing
     L4 vs L3 (saved LR probabilities & 5-seed ensemble RF probabilities).
  2. Exploratory shared-budget Top-10% (k=356; 100 reviewed per 1,000 posts) and
     Top-20% (k=713; 200 reviewed per 1,000 posts) ranking utility across L1a-L4.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.preprocessing import DEFAULT_OUTPUT_DIR


def run_exploratory_checks(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    npz_path = output_dir / "test_predictions_v2.npz"
    npz = np.load(npz_path, allow_pickle=True)
    y = npz["y_test"]
    pages = npz["pages"]
    n = int(len(y))
    n_pos = int(y.sum())

    rng = np.random.default_rng(seed)
    unique_pages = np.unique(pages)
    page_to_idx = {pg: np.where(pages == pg)[0] for pg in unique_pages}

    rows: list[dict[str, object]] = []

    # 1. Exploratory L4 vs L3 (incremental contribution of Lexicon v2 on top of TF-IDF)
    for fam in ("LR", "RF"):
        p4 = npz[f"prob_{fam}_L4"]
        p3 = npz[f"prob_{fam}_L3"]
        obs = float(average_precision_score(y, p4) - average_precision_score(y, p3))
        draws = []
        for _ in range(n_boot):
            sampled_pages = rng.choice(unique_pages, size=len(unique_pages), replace=True)
            idx = np.concatenate([page_to_idx[pg] for pg in sampled_pages])
            if y[idx].sum() == 0:
                continue
            draws.append(
                float(
                    average_precision_score(y[idx], p4[idx])
                    - average_precision_score(y[idx], p3[idx])
                )
            )
        arr = np.asarray(draws, dtype=float)
        ci_lo = float(np.percentile(arr, 2.5))
        ci_hi = float(np.percentile(arr, 97.5))
        p_one = float((1.0 + np.sum(arr <= 0.0)) / (len(arr) + 1.0))
        note = (
            "exploratory_post_hoc; saved LR probs"
            if fam == "LR"
            else "exploratory_post_hoc; saved 5-seed ensemble RF probs"
        )
        rows.append(
            {
                "analysis_type": "exploratory_L4_vs_L3",
                "model": fam,
                "comparison_or_level": "L4_vs_L3",
                "budget_pct": None,
                "k_reviewed": None,
                "tp_caught": None,
                "precision_at_k": None,
                "recall_at_k": None,
                "tp_per_100_reviewed": None,
                "obs_delta_ap": round(obs, 5),
                "ci_page_low": round(ci_lo, 5),
                "ci_page_high": round(ci_hi, 5),
                "p_one_sided_raw": round(p_one, 5),
                "note": note,
            }
        )

    # 2. Exploratory shared-budget Top-K evaluation (avoids fixed p=0.5 calibration differences)
    for budget_pct in (10, 20):
        k = int(round(n * budget_pct / 100.0))
        for fam in ("LR", "RF"):
            for sc in ("L1a", "L1b", "L2", "L3", "L4"):
                probs = npz[f"prob_{fam}_{sc}"]
                top_idx = np.argsort(-probs, kind="mergesort")[:k]
                tp_k = int(y[top_idx].sum())
                prec_k = float(tp_k / k)
                rec_k = float(tp_k / n_pos)
                tp_per_100 = float(100.0 * prec_k)
                rows.append(
                    {
                        "analysis_type": "exploratory_shared_budget_top_k",
                        "model": fam,
                        "comparison_or_level": sc,
                        "budget_pct": budget_pct,
                        "k_reviewed": k,
                        "tp_caught": tp_k,
                        "precision_at_k": round(prec_k, 4),
                        "recall_at_k": round(rec_k, 4),
                        "tp_per_100_reviewed": round(tp_per_100, 1),
                        "obs_delta_ap": None,
                        "ci_page_low": None,
                        "ci_page_high": None,
                        "p_one_sided_raw": None,
                        "note": (
                            f"exploratory_post_hoc; top-{budget_pct}% ({budget_pct*10}/1000 reviewed); "
                            f"{'LR probs' if fam == 'LR' else '5-seed ensemble RF probs'}"
                        ),
                    }
                )

    out_df = pd.DataFrame(rows)
    out_path = output_dir / "exploratory_l4_vs_l3_and_topk.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(out_df)} rows)")
    print(out_df.to_string(index=False))
    return out_df


if __name__ == "__main__":
    run_exploratory_checks()
