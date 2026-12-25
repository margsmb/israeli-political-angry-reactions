"""
JSON-driven Hebrew lexicon loader, matcher, feature extractor, and LaTeX appendix generator.

Supports both config/lexicon_v1_ex3.json and config/lexicon_v2.json transparently.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
LEXICON_V1_PATH = CONFIG_DIR / "lexicon_v1_ex3.json"
LEXICON_V2_PATH = CONFIG_DIR / "lexicon_v2.json"


@dataclass(frozen=True)
class CompiledCategory:
    feature_name: str
    display_name: str
    literature_refs: tuple[str, ...]
    pattern: re.Pattern[str]
    raw_pattern: str
    exclusions: frozenset[str]


@dataclass(frozen=True)
class CompiledLexicon:
    version: str
    lexical: tuple[CompiledCategory, ...]
    structural: tuple[CompiledCategory, ...]
    global_exclusions: frozenset[str]

    @property
    def lexical_cols(self) -> list[str]:
        return [c.feature_name for c in self.lexical]

    @property
    def structural_cols(self) -> list[str]:
        return [c.feature_name for c in self.structural]

    @property
    def all_feature_cols(self) -> list[str]:
        return self.structural_cols + self.lexical_cols


def load_lexicon_json(path: Path = LEXICON_V2_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def compile_lexicon(path: Path = LEXICON_V2_PATH) -> CompiledLexicon:
    spec = load_lexicon_json(path)
    global_excl = frozenset(spec.get("global_exclusions", []))
    wb = spec.get("word_boundaries", {"left": r"(?<![א-ת])", "right": r"(?![א-ת])"})
    left_wb = wb["left"]
    right_wb = wb["right"]

    lexical_cats: list[CompiledCategory] = []
    for cat in spec["lexical_categories"]:
        if "pattern" in cat:
            raw_pat = cat["pattern"]
        else:
            subs = [t["subpattern"] for t in cat["terms"]]
            raw_pat = f"{left_wb}(?:{'|'.join(subs)}){right_wb}"
        cat_excl = global_excl | frozenset(cat.get("exclusions", []))
        lexical_cats.append(
            CompiledCategory(
                feature_name=cat["feature_name"],
                display_name=cat["display_name"],
                literature_refs=tuple(cat.get("literature_refs", [])),
                pattern=re.compile(raw_pat),
                raw_pattern=raw_pat,
                exclusions=cat_excl,
            )
        )

    struct_cats: list[CompiledCategory] = []
    for st in spec["structural_features"]:
        raw_pat = st["pattern"]
        struct_cats.append(
            CompiledCategory(
                feature_name=st["feature_name"],
                display_name=st["display_name"],
                literature_refs=tuple(st.get("literature_refs", [])),
                pattern=re.compile(raw_pat),
                raw_pattern=raw_pat,
                exclusions=frozenset(),
            )
        )

    return CompiledLexicon(
        version=spec["lexicon_version"],
        lexical=tuple(lexical_cats),
        structural=tuple(struct_cats),
        global_exclusions=global_excl,
    )


def extract_lexical_matches(text: str, cat: CompiledCategory, *, apply_exclusions: bool = True) -> list[str]:
    hits = cat.pattern.findall(text)
    if not apply_exclusions:
        return hits
    return [m for m in hits if m not in cat.exclusions]


def add_lexicon_features(
    df: pd.DataFrame,
    lexicon: CompiledLexicon,
    *,
    text_col: str = "clean_text",
) -> pd.DataFrame:
    """Return a copy of df with all lexical and structural count columns attached."""
    out = df.copy()
    texts = out[text_col].fillna("").astype(str)
    for cat in lexicon.lexical:
        out[cat.feature_name] = texts.apply(
            lambda t, c=cat: len(extract_lexical_matches(t, c, apply_exclusions=True))
        )
    for st in lexicon.structural:
        out[st.feature_name] = texts.apply(
            lambda t, c=st: sum(1 for _ in c.pattern.finditer(t))
        )
    return out


def _escape_latex(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
        .replace("{", r"\{")
        .replace("}", r"\}")
    )


def export_lexicon_latex_table(
    config_path: Path = LEXICON_V2_PATH,
    out_path: Path | None = None,
) -> Path:
    """Generate a reproducible LaTeX appendix summary directly from the lexicon JSON."""
    spec = load_lexicon_json(config_path)
    if out_path is None:
        out_path = ROOT / "outputs" / "tables_tex" / "lexicon_v2_appendix.tex"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "% Auto-generated from config/lexicon_v2.json by src/lexicon.py — do not edit manually.",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Complete Literature-Grounded Hebrew Lexicon v2 Specification (Audited Strictly on Dev 70\%)}",
        r"\label{tab:lexicon_v2}",
        r"\scriptsize",
        r"\begin{tabularx}{\textwidth}{@{} >{\raggedright\arraybackslash}p{0.19\textwidth} >{\raggedright\arraybackslash}p{0.23\textwidth} >{\raggedright\arraybackslash}X >{\raggedright\arraybackslash}p{0.16\textwidth} @{}}",
        r"\toprule",
        r"\textbf{Category (Feature)} & \textbf{Literature Grounding} & \textbf{Terms (English Gloss, Prefix/Suffix Rule)} & \textbf{Exclusions} \\",
        r"\midrule",
    ]
    def _wrap_hebrew_runs(s: str) -> str:
        # Wrap contiguous Hebrew letter runs in \texthebrew{...} for clean XeLaTeX rendering.
        return re.sub(r"([א-ת]+)", r"\\texthebrew{\1}", s)

    for cat in spec["lexical_categories"]:
        name = f"{_escape_latex(cat['display_name'])} (\\texttt{{{_escape_latex(cat['feature_name'])}}})"
        refs = "; ".join(_escape_latex(r) for r in cat["literature_refs"])
        term_items = []
        for t in cat["terms"]:
            rule_parts = []
            if t.get("prefix"):
                rule_parts.append(f"pre:{_wrap_hebrew_runs(_escape_latex(t['prefix']))}")
            if t.get("suffix"):
                rule_parts.append(f"suf:{_wrap_hebrew_runs(_escape_latex(t['suffix']))}")
            rule_str = f" [{', '.join(rule_parts)}]" if rule_parts else " [exact]"
            term_items.append(f"\\texthebrew{{{t['hebrew']}}} ({_escape_latex(t['gloss'])}){rule_str}")
        terms_str = "; ".join(term_items)
        seen_excl: list[str] = []
        for e in cat.get("exclusions", []):
            if e not in seen_excl:
                seen_excl.append(e)
        excl_str = (
            ", ".join(f"\\texthebrew{{{e}}}" for e in seen_excl)
            if seen_excl
            else "None"
        )
        lines.append(f"{name} & {refs} & {terms_str} & {excl_str} \\\\ \\addlinespace")

    lines.append(r"\midrule")
    struct_tex_patterns = {
        "excl_clusters": r"\texttt{!\{2,\}}",
        "quest_clusters": r"\texttt{\textbackslash ?\{2,\}}",
        "interrobang": r"\texttt{!\textbackslash ?|\textbackslash ?!}",
        "char_flooding": r"(\texthebrew{א}--\texthebrew{ת})\texttt{\textbackslash 1\{2,\}} (3+ identical letters)",
    }
    for st in spec["structural_features"]:
        name = f"{_escape_latex(st['display_name'])} (\\texttt{{{_escape_latex(st['feature_name'])}}})"
        refs = "; ".join(_escape_latex(r) for r in st["literature_refs"])
        pat = struct_tex_patterns.get(st["feature_name"], f"\\texttt{{{_escape_latex(st['pattern'])}}}")
        lines.append(f"{name} & {refs} & Regex: {pat} & None \\\\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabularx}",
            r"\end{table}",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
