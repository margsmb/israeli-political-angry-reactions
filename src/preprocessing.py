"""
Canonical data loading, cleaning, script classification, and audit exports.

Reproduces the exact Ex3 sequential exclusion funnel:
  N0 = 13,570 (raw CSV)
  N1 = 12,984 (-586: 'No Text' & empty/invisible Unicode)
  N2 = 12,606 (-378: non-Hebrew / >20% Arabic script)
  N3 = 12,090 (-516: zero total reactions)
  N4 = 11,876 (-214: chronological Post_ID & normalized text duplicates, keep earliest)

Exports:
  - outputs/funnel_audit_log.csv
  - outputs/monthly_data_audit.csv
  - outputs/page_eligibility_audit.csv
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV_PATH = ROOT / "data" / "raw" / "AllPosts201811_202003.csv"
DEFAULT_OUTPUT_DIR = ROOT / "outputs"

TEXT_COL = "Data"
AUTHOR_COL = "PageName"
DATE_COL = "Date"
POST_ID_COL = "Post_ID"
ANGRY_COL = "Likes.Angry"
COMMENTS_COL = "Number_of_comments"
SHARES_COL = "Number_of_shares"
REACTION_COLS = [
    "Likes.Like",
    "Likes.Love",
    "Likes.Haha",
    "Likes.Wow",
    "Likes.Sad",
    "Likes.Angry",
    "Likes.Care",
]

EXPECTED_FUNNEL = {
    "N0_raw": 13570,
    "N1_non_missing": 12984,
    "N2_hebrew": 12606,
    "N3_pos_react": 12090,
    "N4_dedup": 11876,
}

INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
HEB_RE = re.compile(r"[\u05d0-\u05ea]")
ARA_RE = re.compile(r"[\u0600-\u06ff]")
CYR_RE = re.compile(r"[\u0400-\u04ff]")
LAT_RE = re.compile(r"[A-Za-z]")

CYCLE_1_END = pd.Timestamp("2019-04-09 23:59:59+00:00")
CYCLE_2_END = pd.Timestamp("2019-09-17 23:59:59+00:00")


def classify_script(text: str) -> str:
    """Classify post script identically to the audited Ex3 pipeline."""
    if not text:
        return "missing"
    no_url = URL_RE.sub("", text)
    heb = len(HEB_RE.findall(no_url))
    ara = len(ARA_RE.findall(no_url))
    cyr = len(CYR_RE.findall(no_url))
    lat = len(LAT_RE.findall(no_url))
    if ara > 0 and heb == 0:
        return "arabic_only"
    if ara > 0 and heb > 0:
        return "bilingual_or_arabic_dom" if ara / (heb + ara) > 0.20 else "hebrew_minor_arabic"
    if heb < 2:
        if cyr >= 2:
            return "russian_cyrillic"
        if lat >= 2:
            return "english_latin"
        return "url_emoji_numbers_only"
    if cyr > heb:
        return "russian_dominant"
    if lat > heb * 2:
        return "english_dominant"
    return "hebrew"


def assign_election_cycle(ts: pd.Timestamp) -> str:
    """Assign Israeli election cycle (21st, 22nd, 23rd Knesset)."""
    if ts <= CYCLE_1_END:
        return "cycle_1"
    if ts <= CYCLE_2_END:
        return "cycle_2"
    return "cycle_3"


def _parse_numeric_col(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
        .pipe(pd.to_numeric, errors="coerce")
        .fillna(0.0)
    )


def compute_sha256(csv_path: Path) -> str:
    h = hashlib.sha256()
    with csv_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_clean(
    csv_path: Path = DEFAULT_CSV_PATH,
    *,
    strict_expected_counts: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load raw CSV, apply the sequential cleaning funnel, and return:
      (df_all_annotated, df_clean, funnel_log)
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw dataset missing at {csv_path}. Run scripts/download_data.py --download first."
        )

    df = pd.read_csv(csv_path, low_memory=False)
    for col in REACTION_COLS:
        df[col] = _parse_numeric_col(df[col])

    df["total_reactions"] = df[REACTION_COLS].sum(axis=1)
    df[AUTHOR_COL] = df[AUTHOR_COL].fillna("Unknown").astype(str).str.strip()
    df[POST_ID_COL] = df[POST_ID_COL].astype(str).str.strip()

    if COMMENTS_COL in df.columns:
        df["comments_num"] = _parse_numeric_col(df[COMMENTS_COL])
    else:
        df["comments_num"] = 0.0

    if SHARES_COL in df.columns:
        df["shares_num"] = _parse_numeric_col(df[SHARES_COL])
    else:
        df["shares_num"] = 0.0

    clean_date_str = (
        df[DATE_COL]
        .astype(str)
        .str.replace(" @ ", " ", regex=False)
        .str.replace(r"(\d+)(st|nd|rd|th)\b", r"\1", regex=True)
        .str.strip()
    )
    df["parsed_date"] = pd.to_datetime(clean_date_str, format="mixed", errors="coerce", utc=True)
    df["year_month"] = df["parsed_date"].dt.strftime("%Y-%m")

    stripped_series = (
        df[TEXT_COL]
        .fillna("")
        .astype(str)
        .apply(lambda s: INVISIBLE_CHARS_RE.sub("", s))
        .str.strip()
    )
    df["is_missing_text"] = (stripped_series == "") | (stripped_series.str.lower() == "no text")
    df["clean_text"] = stripped_series.str.replace(r"\s+", " ", regex=True)
    df.loc[df["is_missing_text"], "clean_text"] = ""
    df["is_literal_no_text"] = stripped_series.str.lower() == "no text"
    df["is_empty_or_invisible"] = stripped_series == ""

    df["lang_cat"] = df["clean_text"].apply(classify_script)
    df["is_hebrew"] = df["lang_cat"].isin(["hebrew", "hebrew_minor_arabic"])

    # Sequential funnel
    s1_non_missing = df[~df["is_missing_text"]].copy()
    s2_hebrew = s1_non_missing[s1_non_missing["is_hebrew"]].copy()
    s3_pos_react = (
        s2_hebrew[s2_hebrew["total_reactions"] > 0]
        .sort_values("parsed_date", kind="mergesort")
        .reset_index(drop=True)
    )
    s4_dedup_id = s3_pos_react.drop_duplicates(subset=[POST_ID_COL], keep="first")
    df_clean = s4_dedup_id.drop_duplicates(subset=["clean_text"], keep="first").reset_index(
        drop=True
    )

    # Track duplicate flag on s3 for monthly audit
    dup_ids_removed = set(s3_pos_react.loc[s3_pos_react.duplicated(subset=[POST_ID_COL], keep="first"), POST_ID_COL])
    dup_texts_mask = s4_dedup_id.duplicated(subset=["clean_text"], keep="first")
    dup_text_ids = set(s4_dedup_id.loc[dup_texts_mask, POST_ID_COL])
    kept_ids = set(df_clean[POST_ID_COL])

    df["is_hebrew_zero_react"] = (~df["is_missing_text"]) & df["is_hebrew"] & (df["total_reactions"] <= 0)
    df["is_removed_dup"] = df[POST_ID_COL].isin(dup_ids_removed | dup_text_ids)
    df["is_retained_n4"] = df[POST_ID_COL].isin(kept_ids)

    # Standardized pre-publication derived fields (unified on URL-stripped text)
    df_clean["tfidf_text"] = df_clean["clean_text"].apply(lambda t: URL_RE.sub(" ", t).strip())
    df_clean["word_count"] = df_clean["tfidf_text"].apply(lambda t: len(t.split()))
    df_clean["has_url"] = df_clean["clean_text"].apply(lambda t: int(bool(URL_RE.search(t))))
    df_clean["post_hour"] = df_clean["parsed_date"].dt.hour
    df_clean["post_dayofweek"] = df_clean["parsed_date"].dt.day_of_week
    df_clean["angry_ratio"] = df_clean[ANGRY_COL] / df_clean["total_reactions"]
    df_clean["election_cycle"] = df_clean["parsed_date"].apply(assign_election_cycle)

    funnel_log = pd.DataFrame(
        [
            {
                "stage": "N0_raw",
                "n_rows": int(len(df)),
                "excluded": 0,
                "rule": "Raw CSV (AllPosts201811_202003.csv)",
            },
            {
                "stage": "N1_non_missing",
                "n_rows": int(len(s1_non_missing)),
                "excluded": int(len(df) - len(s1_non_missing)),
                "rule": "Exclude 'No Text' & empty/invisible Unicode",
            },
            {
                "stage": "N2_hebrew",
                "n_rows": int(len(s2_hebrew)),
                "excluded": int(len(s1_non_missing) - len(s2_hebrew)),
                "rule": "Retain Hebrew script (<=20% Arabic)",
            },
            {
                "stage": "N3_pos_react",
                "n_rows": int(len(s3_pos_react)),
                "excluded": int(len(s2_hebrew) - len(s3_pos_react)),
                "rule": "Total reactions > 0",
            },
            {
                "stage": "N4_dedup",
                "n_rows": int(len(df_clean)),
                "excluded": int(len(s3_pos_react) - len(df_clean)),
                "rule": "Deduplicate Post_ID & normalized text (keep earliest)",
            },
        ]
    )

    if strict_expected_counts:
        for _, row in funnel_log.iterrows():
            expected = EXPECTED_FUNNEL[row["stage"]]
            if row["n_rows"] != expected:
                raise AssertionError(
                    f"Funnel mismatch at {row['stage']}: got {row['n_rows']}, expected {expected}."
                )

    return df, df_clean, funnel_log


def chronological_split(
    df_clean: pd.DataFrame,
    train_frac: float = 0.70,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological forward split with strict ordering and zero text-overlap assertions."""
    ordered = df_clean.sort_values("parsed_date", kind="mergesort").reset_index(drop=True)
    cut = int(len(ordered) * train_frac)
    train_raw = ordered.iloc[:cut].copy()
    test_raw = ordered.iloc[cut:].copy()

    assert train_raw["parsed_date"].max() <= test_raw["parsed_date"].min(), (
        "Temporal leakage detected: max(train_date) > min(test_date)."
    )
    overlap = set(train_raw["clean_text"]) & set(test_raw["clean_text"])
    assert len(overlap) == 0, f"Text duplicate leakage detected across split: {len(overlap)} texts."
    return train_raw, test_raw


def build_monthly_audit(df_all: pd.DataFrame) -> pd.DataFrame:
    """Audit missingness, language exclusions, zero-reactions, duplicates, and zero comments by month."""
    rows = []
    for ym, grp in df_all.groupby("year_month", sort=True):
        n_raw = len(grp)
        n_no_text = int(grp["is_literal_no_text"].sum())
        n_empty_inv = int(grp["is_empty_or_invisible"].sum())
        n_non_heb = int((~grp["is_missing_text"] & ~grp["is_hebrew"]).sum())
        n_zero_react_all = int((grp["total_reactions"] <= 0).sum())
        n_zero_react_heb = int(grp["is_hebrew_zero_react"].sum())
        n_zero_comments = int((grp["comments_num"] <= 0).sum())
        n_dups_removed = int(grp["is_removed_dup"].sum())
        n_retained = int(grp["is_retained_n4"].sum())
        ret_grp = grp[grp["is_retained_n4"]]
        mean_angry_ratio = (
            float((ret_grp[ANGRY_COL] / ret_grp["total_reactions"]).mean()) if len(ret_grp) else 0.0
        )
        median_total_react = float(ret_grp["total_reactions"].median()) if len(ret_grp) else 0.0
        rows.append(
            {
                "year_month": ym,
                "n_raw": n_raw,
                "n_literal_no_text": n_no_text,
                "n_empty_invisible": n_empty_inv,
                "n_non_hebrew": n_non_heb,
                "n_zero_react_all": n_zero_react_all,
                "n_zero_react_heb": n_zero_react_heb,
                "n_hebrew_dups_removed": n_dups_removed,
                "n_retained_n4": n_retained,
                "n_zero_comments_raw": n_zero_comments,
                "pct_zero_comments_raw": round(100.0 * n_zero_comments / n_raw, 2) if n_raw else 0.0,
                "mean_angry_ratio_n4": round(mean_angry_ratio, 5),
                "median_total_reactions_n4": round(median_total_react, 1),
            }
        )
    return pd.DataFrame(rows)


def build_page_eligibility_audit(
    df_all: pd.DataFrame,
    df_clean: pd.DataFrame,
    dev_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    *,
    min_train_posts: int = 10,
) -> pd.DataFrame:
    """List all 26 pages with raw/N4/dev/test counts, eligibility, and Dev-only threshold stats."""
    raw_counts = df_all[AUTHOR_COL].value_counts().to_dict()
    n4_counts = df_clean[AUTHOR_COL].value_counts().to_dict()
    dev_counts = dev_raw[AUTHOR_COL].value_counts().to_dict()
    test_counts = test_raw[AUTHOR_COL].value_counts().to_dict()

    dev_stats = (
        dev_raw.groupby(AUTHOR_COL)["angry_ratio"]
        .agg(dev_mean="mean", dev_std="std")
        .to_dict("index")
    )

    n4_total = len(df_clean)
    rows = []
    for page in sorted(raw_counts.keys()):
        n_dev = int(dev_counts.get(page, 0))
        n_test = int(test_counts.get(page, 0))
        st = dev_stats.get(page, {"dev_mean": float("nan"), "dev_std": float("nan")})
        d_mean = float(st["dev_mean"]) if pd.notna(st["dev_mean"]) else float("nan")
        d_std = float(st["dev_std"]) if pd.notna(st["dev_std"]) else float("nan")
        eligible = (n_dev >= min_train_posts) and pd.notna(d_std) and (d_std > 0.0)
        threshold = (d_mean + d_std) if eligible else float("nan")
        active_test = eligible and (n_test > 0)
        n_n4 = int(n4_counts.get(page, 0))
        rows.append(
            {
                "PageName": page,
                "n_raw": int(raw_counts[page]),
                "n_clean_n4": n_n4,
                "pct_of_n4": round(100.0 * n_n4 / n4_total, 2),
                "n_dev_70": n_dev,
                "n_test_30": n_test,
                "eligible_dev": bool(eligible),
                "active_test": bool(active_test),
                "dev_angry_mean": round(d_mean, 5) if pd.notna(d_mean) else None,
                "dev_angry_std": round(d_std, 5) if pd.notna(d_std) else None,
                "dev_threshold_1sigma": round(threshold, 5) if pd.notna(threshold) else None,
            }
        )

    out = pd.DataFrame(rows).sort_values("n_clean_n4", ascending=False).reset_index(drop=True)
    return out


def export_all_audits(
    csv_path: Path = DEFAULT_CSV_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, int]:
    """Run canonical preprocessing and export funnel, monthly, and page audit CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df_all, df_clean, funnel_log = load_and_clean(csv_path, strict_expected_counts=True)
    dev_raw, test_raw = chronological_split(df_clean, train_frac=0.70)

    funnel_log.to_csv(output_dir / "funnel_audit_log.csv", index=False)

    monthly_df = build_monthly_audit(df_all)
    monthly_df.to_csv(output_dir / "monthly_data_audit.csv", index=False)

    page_df = build_page_eligibility_audit(df_all, df_clean, dev_raw, test_raw)
    page_df.to_csv(output_dir / "page_eligibility_audit.csv", index=False)

    summary = {
        "n0_raw": int(len(df_all)),
        "n4_clean": int(len(df_clean)),
        "n_dev_70": int(len(dev_raw)),
        "n_test_30": int(len(test_raw)),
        "n_pages_raw": int(df_all[AUTHOR_COL].nunique()),
        "n_pages_eligible_dev": int(page_df["eligible_dev"].sum()),
        "n_pages_active_test": int(page_df["active_test"].sum()),
        "dev_start_utc": str(dev_raw["parsed_date"].min()),
        "dev_end_utc": str(dev_raw["parsed_date"].max()),
        "test_start_utc": str(test_raw["parsed_date"].min()),
        "test_end_utc": str(test_raw["parsed_date"].max()),
    }
    print("=== PREPROCESSING & AUDIT SUMMARY ===")
    for _, r in funnel_log.iterrows():
        print(f"  {r['stage']:<16}: {r['n_rows']:>6} (-{r['excluded']})")
    print(f"  Dev 70%         : {summary['n_dev_70']:>6} ({summary['dev_start_utc']} -> {summary['dev_end_utc']})")
    print(f"  Test 30%        : {summary['n_test_30']:>6} ({summary['test_start_utc']} -> {summary['test_end_utc']})")
    print(
        f"  Pages           : {summary['n_pages_raw']} raw | "
        f"{summary['n_pages_eligible_dev']} eligible Dev | "
        f"{summary['n_pages_active_test']} active Test"
    )
    print(f"Saved funnel_audit_log.csv, monthly_data_audit.csv, page_eligibility_audit.csv to {output_dir}/")
    return summary


if __name__ == "__main__":
    export_all_audits()
