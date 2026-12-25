"""
Compute anonymized construct-validity precision (and Cohen's kappa if dual-coded)
from outputs/private_coding/dev_semantic_audit_coded.csv.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.preprocessing import DEFAULT_OUTPUT_DIR

CODED_PATH = DEFAULT_OUTPUT_DIR / "private_coding" / "dev_semantic_audit_coded.csv"
OUT_PATH = DEFAULT_OUTPUT_DIR / "dev_semantic_audit_summary.csv"


def compute_summary(coded_path: Path = CODED_PATH, out_path: Path = OUT_PATH) -> pd.DataFrame:
    if not coded_path.exists():
        raise FileNotFoundError(
            f"Coded file not found: {coded_path}. Fill out dev_semantic_audit_coding.html and export CSV first."
        )
    df = pd.read_csv(coded_path, dtype=str).fillna("")
    rows = []
    for cat, grp in df.groupby("target_category"):
        mc = grp[grp["match_correct"].isin(["0", "1"])]
        ca = grp[grp["contextual_alignment"].isin(["0", "1"])]
        dual = grp[grp["match_correct"].isin(["0", "1"]) & grp["coder2_match_correct"].isin(["0", "1"])]
        kappa = (
            float(cohen_kappa_score(dual["match_correct"].astype(int), dual["coder2_match_correct"].astype(int)))
            if len(dual) >= 2
            else None
        )
        rows.append(
            {
                "category": cat,
                "n_sampled": int(len(grp)),
                "n_coded_match": int(len(mc)),
                "surface_precision": round(float(mc["match_correct"].astype(int).mean()), 4) if len(mc) else None,
                "n_coded_context": int(len(ca)),
                "contextual_precision": round(float(ca["contextual_alignment"].astype(int).mean()), 4) if len(ca) else None,
                "n_dual_coded": int(len(dual)),
                "cohens_kappa_match": round(kappa, 4) if kappa is not None else None,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    compute_summary()
