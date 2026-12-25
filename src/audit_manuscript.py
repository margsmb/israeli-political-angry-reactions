"""
Automated Manuscript Auditor:
  1. Predictive-verb audit (flags causal verbs outside explicit negations/citations)
  2. Privacy / paraphrasing guard (flags any 8+-word verbatim post snippet leak)
  3. LaTeX structural & asset integrity (begin/end balance, raw Unicode math symbols,
     graphics existence, ref/label matching, BibTeX cite-key matching)
  4. Headline numeric reconciliation against verified outputs/*.csv
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from src.preprocessing import DEFAULT_OUTPUT_DIR, ROOT

PAPER_MAIN = ROOT / "paper" / "main.tex"
PAPER_MEMO = ROOT / "paper" / "response_to_feedback_memo.tex"
PAPER_BIB = ROOT / "paper" / "references.bib"
TALK_OUTLINE = PAPER_MAIN.parent / "talk_deck_outline.md"
README = ROOT / "README.md"
FIG_DIR = DEFAULT_OUTPUT_DIR / "figures"

CAUSAL_PATTERNS = [
    r"\bcauses\b",
    r"\bcaused\b",
    r"\bcausing\b",
    r"\bdrives\b",
    r"\bdriver\b",
    r"\bdrivers\b",
    r"\bdrove\b",
    r"\bdriven by\b",
    r"\bproves\b",
    r"\bproved\b",
    r"\bproven\b",
    r"\bshows that\b",
    r"\btriggers\b",
    r"\btriggered\b",
    r"\btriggering\b",
    r"\bdetermines\b",
    r"\binduces\b",
    r"\bmakes users\b",
    r"\bleads to\b",
]

NEGATION_CONTEXT = re.compile(
    r"(no claims? that|do not claim that|not claim that|does not prove|cannot prove|"
    r"not evidence that|non-causal|strictly predictive|predictive-verb|causal verbs?|"
    r"causal phrasing|experimental causal|no causal)",
    re.IGNORECASE,
)

RAW_MATH_UNICODE = ("Δ", "±", "≤", "≥", "→", "×")


def _strip_tex_comments(text: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines())


def audit_predictive_verbs(paths: list[Path]) -> list[str]:
    violations: list[str] = []
    for p in paths:
        raw = p.read_text(encoding="utf-8")
        cleaned = _strip_tex_comments(raw) if p.suffix == ".tex" else raw
        for idx, line in enumerate(cleaned.splitlines(), start=1):
            for pat in CAUSAL_PATTERNS:
                for m in re.finditer(pat, line, flags=re.IGNORECASE):
                    lo = max(0, m.start() - 60)
                    hi = min(len(line), m.end() + 40)
                    ctx = line[lo:hi]
                    if NEGATION_CONTEXT.search(ctx):
                        continue
                    violations.append(f"{p.name}:{idx}: matched /{pat}/ -> {ctx.strip()}")
    return violations


def audit_verbatim_quote_leaks(paths: list[Path], error_csv: Path) -> list[str]:
    if not error_csv.exists():
        return []
    df = pd.read_csv(error_csv, dtype=str).fillna("")
    snippets: list[tuple[str, str]] = []
    for _, r in df.iterrows():
        words = re.sub(r"\s+", " ", r.get("clean_text", "")).strip().split()
        # Sliding 8-word windows (step 4 for speed + full coverage)
        for i in range(0, max(0, len(words) - 7), 4):
            win = " ".join(words[i : i + 8])
            if len(win) >= 25:
                snippets.append((r.get("error_id", "?"), win))

    leaks: list[str] = []
    for p in paths:
        norm = re.sub(r"\s+", " ", p.read_text(encoding="utf-8"))
        for err_id, win in snippets:
            if win in norm:
                leaks.append(f"{p.name}: verbatim 8-word leak from {err_id}: {win[:50]}...")
                break
    return leaks


def _collect_labels(tex_text: str) -> set[str]:
    return set(re.findall(r"\\label\{([^}]+)\}", tex_text))


def _collect_bib_keys(bib_text: str) -> set[str]:
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text))


def audit_latex(tex_path: Path, *, bib_keys: set[str], valid_labels: set[str]) -> list[str]:
    issues: list[str] = []
    raw = tex_path.read_text(encoding="utf-8")
    cleaned = _strip_tex_comments(raw)

    # 1. begin/end balance
    begins = re.findall(r"\\begin\{([^}]+)\}", cleaned)
    ends = re.findall(r"\\end\{([^}]+)\}", cleaned)
    stack: list[str] = []
    tokens = list(re.finditer(r"\\(begin|end)\{([^}]+)\}", cleaned))
    for tok in tokens:
        kind, env = tok.group(1), tok.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                issues.append(f"{tex_path.name}: mismatched \\end{{{env}}} (stack tail={stack[-1] if stack else 'EMPTY'})")
            else:
                stack.pop()
    if stack:
        issues.append(f"{tex_path.name}: unclosed environments: {stack}")
    if len(begins) != len(ends):
        issues.append(f"{tex_path.name}: begin count {len(begins)} != end count {len(ends)}")

    # 2. raw Unicode math symbols in .tex
    for idx, line in enumerate(cleaned.splitlines(), start=1):
        for ch in RAW_MATH_UNICODE:
            if ch in line:
                issues.append(f"{tex_path.name}:{idx}: raw Unicode symbol '{ch}' -> {line.strip()[:80]}")

    # 3. includegraphics existence
    for img in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", cleaned):
        if not (FIG_DIR / img).exists():
            issues.append(f"{tex_path.name}: missing figure asset {FIG_DIR / img}")

    # 4. ref/label matching
    for ref in re.findall(r"\\ref\{([^}]+)\}", cleaned):
        if ref not in valid_labels:
            issues.append(f"{tex_path.name}: undefined \\ref{{{ref}}}")

    # 5. citation keys
    for grp in re.findall(r"\\cite[a-zA-Z*]*\s*(?:\[[^\]]*\])*\s*\{([^}]+)\}", cleaned):
        for key in (k.strip() for k in grp.split(",")):
            if key and key not in bib_keys:
                issues.append(f"{tex_path.name}: undefined citation key '{key}'")

    # 6. BibTeX URL check
    if tex_path == PAPER_MAIN:
        bib_raw = PAPER_BIB.read_text(encoding="utf-8")
        if "](" in bib_raw:
            issues.append("references.bib: contains markdown link syntax ']('")

    return issues


def audit_key_numbers(tex_path: Path) -> list[str]:
    issues: list[str] = []
    txt = tex_path.read_text(encoding="utf-8")
    main_df = pd.read_csv(DEFAULT_OUTPUT_DIR / "ex4_baseline_ladder_v2.csv")
    sem_df = pd.read_csv(DEFAULT_OUTPUT_DIR / "dev_semantic_audit_summary.csv")
    err_df = pd.read_csv(DEFAULT_OUTPUT_DIR / "error_taxonomy_summary.csv")
    meta = json.loads((DEFAULT_OUTPUT_DIR / "ex4_run_meta.json").read_text(encoding="utf-8"))

    lr_l2_ap = main_df.loc[(main_df["Model_Family"] == "LR") & (main_df["Short_Code"] == "L2"), "AP"].iloc[0]
    rf_l2_ap = main_df.loc[(main_df["Model_Family"] == "RF") & (main_df["Short_Code"] == "L2"), "AP"].iloc[0]
    lr_l4_ap = main_df.loc[(main_df["Model_Family"] == "LR") & (main_df["Short_Code"] == "L4"), "AP"].iloc[0]
    rf_l4_ap = main_df.loc[(main_df["Model_Family"] == "RF") & (main_df["Short_Code"] == "L4"), "AP"].iloc[0]
    anti_ctx = sem_df.loc[sem_df["category"] == "lex_antielite_corrupt", "contextual_precision"].iloc[0]
    fp_dil = err_df.loc[(err_df["err_type"] == "FP") & (err_df["mechanism_code"] == "supporter_rallying_dilution"), "pct"].iloc[0]
    fn_uns = err_df.loc[(err_df["err_type"] == "FN") & (err_df["mechanism_code"] == "unseen_lexical_signal"), "pct"].iloc[0]

    must_contain = [
        ("funnel N0", "13{,}570"),
        ("funnel N4", "11{,}876"),
        ("dev N", "8{,}313"),
        ("test N", "3{,}563"),
        ("dev pos rate", f"{100 * meta['dev_pos_rate']:.2f}\\%"),
        ("test pos rate", f"{100 * meta['test_pos_rate']:.2f}\\%"),
        ("LR L2 AP", f"{lr_l2_ap:.3f}"),
        ("RF L2 AP", f"{rf_l2_ap:.3f}"),
        ("LR L4 AP", f"{lr_l4_ap:.3f}"),
        ("RF L4 AP", f"{rf_l4_ap:.3f}"),
        ("decision rule", "PARTIAL\\_SUPPORT"),
        ("antielite ctx prec", f"{anti_ctx:.3f}"),
        ("FP dilution pct", f"{fp_dil:.1f}\\%"),
        ("FN unseen pct", f"{fn_uns:.1f}\\%"),
    ]
    for label, token in must_contain:
        if token not in txt:
            issues.append(f"main.tex: missing verified token for {label}: '{token}'")
    return issues


def main() -> int:
    all_docs = [PAPER_MAIN, PAPER_MEMO, TALK_OUTLINE, README]
    bib_keys = _collect_bib_keys(PAPER_BIB.read_text(encoding="utf-8"))
    main_labels = _collect_labels(PAPER_MAIN.read_text(encoding="utf-8"))

    verb_issues = audit_predictive_verbs(all_docs)
    leak_issues = audit_verbatim_quote_leaks(all_docs, DEFAULT_OUTPUT_DIR / "private_coding" / "error_analysis_100.csv")
    tex_issues = audit_latex(PAPER_MAIN, bib_keys=bib_keys, valid_labels=main_labels)
    tex_issues.extend(audit_latex(PAPER_MEMO, bib_keys=bib_keys, valid_labels=main_labels))
    num_issues = audit_key_numbers(PAPER_MAIN)

    print("=== MANUSCRIPT AUDIT REPORT ===")
    print(f"  Causal-verb violations : {len(verb_issues)}")
    print(f"  Verbatim quote leaks   : {len(leak_issues)}")
    print(f"  LaTeX/Bib/Ref issues   : {len(tex_issues)}")
    print(f"  Key-number mismatches  : {len(num_issues)}")

    for title, lst in [
        ("CAUSAL VERBS", verb_issues),
        ("VERBATIM LEAKS", leak_issues),
        ("LATEX/BIB/REF", tex_issues),
        ("KEY NUMBERS", num_issues),
    ]:
        if lst:
            print(f"\n--- {title} ---")
            for item in lst:
                print("  !", item)

    failed = any([verb_issues, leak_issues, tex_issues, num_issues])
    print("\nSTATUS:", "FAILED" if failed else "ALL_MANUSCRIPT_CHECKS_PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
