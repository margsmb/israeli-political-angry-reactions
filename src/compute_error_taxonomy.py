"""
Aggregate mechanism-based error frequencies (anonymized; NO verbatim text)
from outputs/private_coding/error_analysis_100_coded.csv.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.preprocessing import DEFAULT_OUTPUT_DIR

CODED_PATH = DEFAULT_OUTPUT_DIR / "private_coding" / "error_analysis_100_coded.csv"
OUT_PATH = DEFAULT_OUTPUT_DIR / "error_taxonomy_summary.csv"
FIXABILITY_OUT_PATH = DEFAULT_OUTPUT_DIR / "error_fixability_summary.csv"


def compute_taxonomy(
    coded_path: Path = CODED_PATH,
    out_path: Path = OUT_PATH,
    fixability_out_path: Path = FIXABILITY_OUT_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not coded_path.exists():
        raise FileNotFoundError(
            f"Coded file not found: {coded_path}. Fill out error_analysis_100_coding.html and export CSV first."
        )
    df = pd.read_csv(coded_path, dtype=str).fillna("")
    coded = df[df["mechanism_code"].str.strip() != ""].copy()
    rows = []
    for err_type in ("FP", "FN"):
        sub = coded[coded["err_type"] == err_type]
        n_sub = len(sub)
        for mech, cnt in sub["mechanism_code"].value_counts().items():
            rows.append(
                {
                    "err_type": err_type,
                    "mechanism_code": mech,
                    "count": int(cnt),
                    "n_coded_in_type": int(n_sub),
                    "pct": round(100.0 * cnt / n_sub, 2) if n_sub else 0.0,
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    print("=== MECHANISM TAXONOMY ===")
    print(out.to_string(index=False))

    # Fixability summary — report only explicitly coded rows (do NOT impute blanks)
    fix_coded = df[df["fixable_or_label_noise"].str.strip() != ""].copy()
    fix_rows = []
    for err_type in ("FP", "FN"):
        sub = fix_coded[fix_coded["err_type"] == err_type]
        n_sub = len(sub)
        for label, cnt in sub["fixable_or_label_noise"].value_counts().items():
            fix_rows.append(
                {
                    "err_type": err_type,
                    "fixable_or_label_noise": label,
                    "count": int(cnt),
                    "n_coded_in_type": int(n_sub),
                    "pct": round(100.0 * cnt / n_sub, 2) if n_sub else 0.0,
                }
            )
    fix_out = pd.DataFrame(fix_rows)
    fix_out.to_csv(fixability_out_path, index=False)
    n_blank_fix = int((df["fixable_or_label_noise"].str.strip() == "").sum())
    print(f"\n=== FIXABILITY SUMMARY (unrated/blank={n_blank_fix}) ===")
    print(fix_out.to_string(index=False))
    return out, fix_out


if __name__ == "__main__":
    compute_taxonomy()
