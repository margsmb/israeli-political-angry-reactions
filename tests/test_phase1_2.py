"""Verification tests for Phase 1 (preprocessing & leakage) and Phase 2 (Lexicon v2 & Dev-only audit)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.lexicon import (
    LEXICON_V1_PATH,
    LEXICON_V2_PATH,
    compile_lexicon,
    extract_lexical_matches,
)
from src.preprocessing import EXPECTED_FUNNEL, chronological_split, load_and_clean

ROOT = Path(__file__).resolve().parents[1]


def test_funnel_exact_counts():
    _, df_clean, funnel = load_and_clean(strict_expected_counts=True)
    counts = dict(zip(funnel["stage"], funnel["n_rows"]))
    assert counts == EXPECTED_FUNNEL
    assert len(df_clean) == 11876


def test_chronological_split_zero_leakage():
    _, df_clean, _ = load_and_clean(strict_expected_counts=True)
    dev_raw, test_raw = chronological_split(df_clean, train_frac=0.70)
    assert len(dev_raw) == 8313
    assert len(test_raw) == 3563
    assert dev_raw["parsed_date"].max() <= test_raw["parsed_date"].min()
    assert len(set(dev_raw["clean_text"]) & set(test_raw["clean_text"])) == 0


def test_lexicon_v2_aligned_with_literature():
    v2_spec = json.loads(LEXICON_V2_PATH.read_text(encoding="utf-8"))
    feat_names = [c["feature_name"] for c in v2_spec["lexical_categories"]]
    assert "lex_urgency" not in feat_names
    assert feat_names == [
        "lex_outgroup_rival",
        "lex_antielite_corrupt",
        "lex_direct_anger",
    ]
    v1_spec = json.loads(LEXICON_V1_PATH.read_text(encoding="utf-8"))
    v1_names = [c["feature_name"] for c in v1_spec["lexical_categories"]]
    assert "lex_urgency" in v1_names


def test_prefix_collision_exclusions():
    lex = compile_lexicon(LEXICON_V2_PATH)
    anti_cat = [c for c in lex.lexical if c.feature_name == "lex_antielite_corrupt"][0]
    collision_text = "אישה מסכנה ואנשים מסכנים לבושה בשחור וכבושה ללא קשר"
    assert extract_lexical_matches(collision_text, anti_cat, apply_exclusions=True) == []
    positive_text = "זו בושה וחרפה וסכנה אמיתית ושחיתות של הממסד"
    hits = extract_lexical_matches(positive_text, anti_cat, apply_exclusions=True)
    assert "בושה" in hits
    assert "וחרפה" in hits
    assert "וסכנה" in hits
    assert "ושחיתות" in hits
    assert "הממסד" in hits

    # Approved conservative fixes on lex_outgroup_rival and lex_direct_anger
    out_cat = [c for c in lex.lexical if c.feature_name == "lex_outgroup_rival"][0]
    party_collision = "מפלגת השלטון וכל המפלגות במפלגת העבודה למפלגות הקטנות והאופוזיציה והקואליציה"
    assert extract_lexical_matches(party_collision, out_cat, apply_exclusions=True) == []
    assert "מפלג" in extract_lexical_matches("שיח מפלג ומפלגים", out_cat, apply_exclusions=True)

    anger_cat = [c for c in lex.lexical if c.feature_name == "lex_direct_anger"][0]
    place_collision = "הוא ישב במקומם והלך למקומם"
    assert extract_lexical_matches(place_collision, anger_cat, apply_exclusions=True) == []
    assert "מקומם" in extract_lexical_matches("זה מקומם ומזעזע", anger_cat, apply_exclusions=True)

    v2_spec = json.loads(LEXICON_V2_PATH.read_text(encoding="utf-8"))
    out_terms = [t["hebrew"] for t in v2_spec["lexical_categories"][0]["terms"]]
    assert "אופוזיציה" not in out_terms
    assert "קואליציה" not in out_terms


def test_dev_audit_outputs_exist_and_are_dev_only():
    summary_path = ROOT / "outputs" / "lexicon_dev_category_summary.csv"
    audit_path = ROOT / "outputs" / "lexicon_dev_audit.csv"
    template_path = ROOT / "outputs" / "private_coding" / "dev_semantic_audit_template.csv"
    assert summary_path.exists()
    assert audit_path.exists()
    assert template_path.exists()

    summary = pd.read_csv(summary_path)
    assert set(summary["audit_partition"].unique()) == {"dev_70pct_only"}

    audit = pd.read_csv(audit_path)
    assert set(audit["audit_partition"].unique()) == {"dev_70pct_only"}
    assert (audit["dev_n_posts"] == 8313).all()

    template = pd.read_csv(template_path)
    assert len(template) == 120
    assert template["target_category"].value_counts().to_dict() == {
        "lex_outgroup_rival": 40,
        "lex_antielite_corrupt": 40,
        "lex_direct_anger": 40,
    }
