"""
Strict Dev-Only Surface Audit for Hebrew Lexicon v2.

Guarantees zero test-set contamination:
  1. Loads N4=11,876 cleaned Hebrew posts.
  2. Performs chronological 70/30 split.
  3. Asserts max(dev_date) <= min(test_date) and zero duplicate text overlap.
  4. Records Dev window metadata and IMMEDIATELY DELETES test_raw.
  5. Audits all regex surface matches, prefix collisions, and exclusions strictly on Dev.
  6. Exports:
     - outputs/lexicon_dev_audit.csv
     - outputs/lexicon_dev_category_summary.csv
     - outputs/private_coding/dev_semantic_audit_template.csv (GITIGNORED; 120 stratified Dev posts)
     - outputs/tables_tex/lexicon_v2_appendix.tex
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.lexicon import (
    LEXICON_V2_PATH,
    compile_lexicon,
    export_lexicon_latex_table,
    extract_lexical_matches,
)
from src.preprocessing import (
    AUTHOR_COL,
    DEFAULT_CSV_PATH,
    DEFAULT_OUTPUT_DIR,
    POST_ID_COL,
    chronological_split,
    load_and_clean,
)

PRIVATE_DIR = DEFAULT_OUTPUT_DIR / "private_coding"
UNFILTERED_DELEGITIM_RE = re.compile(r"(?<![א-ת])[וכמלבשה]?(?:בושה|בגידה|סכנה|חרפה|אסון)(?![א-ת])")


def _stratified_sample_category(
    df_matched: pd.DataFrame,
    n_target: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample up to n_target posts stratified across pages (round-robin after shuffling)."""
    if len(df_matched) <= n_target:
        return df_matched.copy()
    rng = np.random.default_rng(seed)
    page_buckets = {}
    for page, grp in df_matched.groupby(AUTHOR_COL):
        idxs = grp.index.to_numpy().copy()
        rng.shuffle(idxs)
        page_buckets[page] = list(idxs)

    pages = sorted(page_buckets.keys())
    selected: list[int] = []
    while len(selected) < n_target:
        added = False
        for pg in pages:
            if page_buckets[pg]:
                selected.append(int(page_buckets[pg].pop()))
                added = True
                if len(selected) >= n_target:
                    break
        if not added:
            break
    return df_matched.loc[selected].copy()


def run_dev_only_audit(
    csv_path: Path = DEFAULT_CSV_PATH,
    lexicon_path: Path = LEXICON_V2_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    per_category_sample: int = 40,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)

    _, df_clean, _ = load_and_clean(csv_path, strict_expected_counts=True)
    dev_raw, test_raw = chronological_split(df_clean, train_frac=0.70)

    dev_start = str(dev_raw["parsed_date"].min())
    dev_end = str(dev_raw["parsed_date"].max())
    dev_n = int(len(dev_raw))

    # Hard guard: drop test_raw immediately so no audit logic can read it.
    del test_raw

    lex = compile_lexicon(lexicon_path)
    dev_texts = dev_raw["clean_text"].tolist()

    # Check classic prefix collisions on Dev BEFORE exclusions/prefix restrictions
    unfiltered_hits = Counter()
    for txt in dev_texts:
        unfiltered_hits.update(UNFILTERED_DELEGITIM_RE.findall(txt))
    known_collisions = ["מסכנה", "מסכנים", "מסכנות", "למסכנה", "לבושה", "כבושה"]
    collision_report = {tok: int(unfiltered_hits[tok]) for tok in known_collisions}

    token_rows = []
    summary_rows = []
    sample_frames = []

    for i_cat, cat in enumerate(lex.lexical):
        raw_tok_counts = Counter()
        valid_tok_counts = Counter()
        post_counts_per_tok = Counter()
        matched_post_indices = []
        matched_post_tokens = {}

        for row_idx, txt in zip(dev_raw.index, dev_texts):
            raw_hits = extract_lexical_matches(txt, cat, apply_exclusions=False)
            valid_hits = extract_lexical_matches(txt, cat, apply_exclusions=True)
            raw_tok_counts.update(raw_hits)
            valid_tok_counts.update(valid_hits)
            for t in set(valid_hits):
                post_counts_per_tok[t] += 1
            if valid_hits:
                matched_post_indices.append(row_idx)
                matched_post_tokens[row_idx] = "; ".join(sorted(set(valid_hits)))

        excluded_hits = sum(raw_tok_counts.values()) - sum(valid_tok_counts.values())

        for tok, cnt in valid_tok_counts.most_common():
            p_cnt = post_counts_per_tok[tok]
            token_rows.append(
                {
                    "category": cat.feature_name,
                    "token": tok,
                    "dev_match_count": int(cnt),
                    "dev_post_count": int(p_cnt),
                    "dev_post_pct": round(100.0 * p_cnt / dev_n, 3),
                    "excluded_flag": False,
                    "audit_partition": "dev_70pct_only",
                    "audit_window_start_utc": dev_start,
                    "audit_window_end_utc": dev_end,
                    "dev_n_posts": dev_n,
                }
            )
        for tok, cnt in raw_tok_counts.items():
            if tok in cat.exclusions:
                token_rows.append(
                    {
                        "category": cat.feature_name,
                        "token": tok,
                        "dev_match_count": int(cnt),
                        "dev_post_count": 0,
                        "dev_post_pct": 0.0,
                        "excluded_flag": True,
                        "audit_partition": "dev_70pct_only",
                        "audit_window_start_utc": dev_start,
                        "audit_window_end_utc": dev_end,
                        "dev_n_posts": dev_n,
                    }
                )

        top_10 = ", ".join(f"{t} ({c})" for t, c in valid_tok_counts.most_common(10))
        summary_rows.append(
            {
                "category": cat.feature_name,
                "display_name": cat.display_name,
                "dev_total_matches": int(sum(valid_tok_counts.values())),
                "dev_unique_surface_tokens": int(len(valid_tok_counts)),
                "dev_posts_matched": int(len(matched_post_indices)),
                "dev_post_coverage_pct": round(100.0 * len(matched_post_indices) / dev_n, 2),
                "dev_excluded_hits": int(excluded_hits),
                "top_10_tokens_dev": top_10,
                "audit_partition": "dev_70pct_only",
                "audit_window_start_utc": dev_start,
                "audit_window_end_utc": dev_end,
            }
        )

        # Stratified sample for human semantic validation (private_coding/)
        matched_df = dev_raw.loc[matched_post_indices, [POST_ID_COL, AUTHOR_COL, "parsed_date", "word_count", "clean_text"]].copy()
        matched_df["target_category"] = cat.feature_name
        matched_df["matched_tokens"] = matched_df.index.map(matched_post_tokens)
        sampled = _stratified_sample_category(matched_df, n_target=per_category_sample, seed=seed + i_cat)
        sample_frames.append(sampled)

    # Also log structural feature coverage on Dev
    for st in lex.structural:
        match_counts = [sum(1 for _ in st.pattern.finditer(t)) for t in dev_texts]
        posts_matched = sum(1 for c in match_counts if c > 0)
        summary_rows.append(
            {
                "category": st.feature_name,
                "display_name": st.display_name,
                "dev_total_matches": int(sum(match_counts)),
                "dev_unique_surface_tokens": 0,
                "dev_posts_matched": int(posts_matched),
                "dev_post_coverage_pct": round(100.0 * posts_matched / dev_n, 2),
                "dev_excluded_hits": 0,
                "top_10_tokens_dev": f"regex:{st.raw_pattern}",
                "audit_partition": "dev_70pct_only",
                "audit_window_start_utc": dev_start,
                "audit_window_end_utc": dev_end,
            }
        )

    audit_df = pd.DataFrame(token_rows)
    summary_df = pd.DataFrame(summary_rows)

    audit_df.to_csv(output_dir / "lexicon_dev_audit.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(output_dir / "lexicon_dev_category_summary.csv", index=False, encoding="utf-8-sig")

    template_df = pd.concat(sample_frames, ignore_index=True)
    template_df.insert(0, "sample_id", [f"DEV_{i+1:03d}" for i in range(len(template_df))])
    template_df["match_correct"] = ""
    template_df["contextual_alignment"] = ""
    template_df["notes"] = ""
    template_df["coder2_match_correct"] = ""
    template_path = PRIVATE_DIR / "dev_semantic_audit_template.csv"
    template_df.to_csv(template_path, index=False, encoding="utf-8-sig")

    meta = {
        "lexicon_version": lex.version,
        "audit_partition": "dev_70pct_only",
        "dev_n_posts": dev_n,
        "dev_window_start_utc": dev_start,
        "dev_window_end_utc": dev_end,
        "unfiltered_prefix_collisions_dev": collision_report,
        "semantic_audit_sample_size": int(len(template_df)),
        "per_category_sample_target": per_category_sample,
        "random_seed": seed,
    }
    (output_dir / "lexicon_dev_audit_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    tex_path = export_lexicon_latex_table(lexicon_path)

    print("=== DEV-ONLY LEXICON v2 AUDIT (ZERO TEST ACCESS) ===")
    print(f"Window: {dev_start} -> {dev_end} (N={dev_n})")
    print(f"Unfiltered classic collisions on Dev: {collision_report}")
    print("\nCategory Summary on Dev:")
    for _, r in summary_df.iterrows():
        print(
            f"  {r['category']:<24} | matches={r['dev_total_matches']:>5} | "
            f"posts={r['dev_posts_matched']:>4} ({r['dev_post_coverage_pct']:>5.2f}%) | "
            f"excluded={r['dev_excluded_hits']}"
        )
    print(f"\nExported: outputs/lexicon_dev_audit.csv ({len(audit_df)} rows)")
    print(f"Exported: outputs/lexicon_dev_category_summary.csv ({len(summary_df)} rows)")
    print(f"Exported (GITIGNORED): {template_path} ({len(template_df)} stratified Dev posts)")
    print(f"Exported: {tex_path}")
    return audit_df, summary_df


if __name__ == "__main__":
    run_dev_only_audit()
