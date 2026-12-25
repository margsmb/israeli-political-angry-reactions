# Final Editorial Corrections & Change-Control Log

**Project:** *Predicting Elevated Angry Reactions in Israeli Political Facebook Posts*  
**Date:** December 2026 | **Phase:** Final Editorial Polish (Zero New Experiments, Frozen Bibliography)

## 1. Final Corrections Applied

| # | Original Wording / Issue | Location | Revised Wording / Fix | Reason | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 1 | Abstract ~249 words (dense list of CIs/p-values) | `main.tex` Abstract | Tightened to ~165 words across 5 clear sentences keeping key numbers & boundaries | ACL-style conciseness & 3-second readability | VERIFIED |
| 2 | `"End-to-end leak-free Ex4 experimental pipeline"` | `main.tex` Fig. 1 caption | `"End-to-end Ex4 chronological experimental pipeline with explicit leakage controls"` | Accurate given Ex3 test reuse & Dev overlap | VERIFIED |
| 3 | Loose `"surge"` / `"surges"` wording | `main.tex` Abstract, Sec 3.3, 4.2, 5, 6 | Explicitly defined operationally as `"elevated, author-relative Angry-reaction shares"` | Avoid implying real-time temporal growth | VERIFIED |
| 4 | Status of `60/40`, `80/20`, `Cycle 1→2`, `Cycles 1+2→3` + legacy ID | `main.tex` Sec 3.4 | Explicit sensitivity-analysis disclosure; noted `cycle1_to_cycle2_BLIND` is a legacy identifier | Accurate interpretation of overlapping splits | VERIFIED |
| 5 | Boundary difference between 1-sided `p_Holm` and 2-sided 95% CI | `main.tex` Sec 3.4 | Added explicit sentence noting primary support requires both CI > 0 and `p_Holm < 0.05` | Statistical reporting precision | VERIFIED |
| 6 | `tab:v1_vs_v2` (18 rows) interrupted Practical Effect Size & pushed Conclusion across pp. 10–11 | `main.tex` Sec 4.1 → App. D | Moved intact `tab:v1_vs_v2` to App. D (`Table 12`); preserved all summary values inline | Clean pagination (~9–9.5 pp. body, no sparse p. 12) | VERIFIED |
| 7 | Exploratory `L4 vs L3` needed clearer post-hoc framing | `main.tex` Sec 4.1 | Explicitly labeled exploratory, post-hoc, not in decision rule, RF ensemble vs per-seed mean | Prevent conflation with confirmatory tests | VERIFIED |
| 8 | `"null lift"` / `"is null"` for standalone `Out-group/Rival` | `main.tex` Abstract, Sec 4.3, Fig. 4, Sec 5, 6 | `"did not show clear evidence of positive predictive lift"` (RF `≈0`; LR allows modest `+`) | Avoid treating non-significance as proof of zero | VERIFIED |
| 9 | `"Anti-Elitism/Corruption"` wording slightly broad | `main.tex` Sec 4.3, Fig. 4, Sec 5 | `"exhibits the largest observed predictive contribution... particularly in RF, despite limited contextual alignment (42.5%)"` | Separate predictive utility from construct validity | VERIFIED |
| 10 | `"Full-vocabulary TF-IDF"` (vectorizer has `max_features=2500`) | `main.tex` Sec 5, 6 | `"Training-fitted TF-IDF (1–3g, max 2,500 features)"` & `"combined text models (L4)"` | Exact match with `src/modeling.py` | VERIFIED |
| 11 | Error taxonomy caption lacked qualitative disclaimer | `main.tex` Table 7 caption | Added: `"Error categories represent qualitative interpretations... rather than established audience intentions or causal mechanisms."` | Avoid overstating inferred intent | VERIFIED |
| 12 | Memo header wrapped awkwardly (`HIT)` orphan) & standalone `\ref{}` produced `Table ??` / `Fig. ??` | `response_to_feedback_memo.tex` | Symmetrical 4-line header; replaced all `\ref{}` with exact verified Table/Fig numbers; separated `Pre-Sub. Audit` row from Prof. Schler feedback | Clean 1-page standalone memo with 0 `??` | VERIFIED |

> **Important Note on Figure 4 (`fig3_ablation_and_robustness.pdf`):** Local `outputs/figures/fig3_ablation_and_robustness.{png,pdf}` already displays `Cycle 1 → 2 (Chrono Check)` (verified visually). Overleaf must have `figures/fig3_ablation_and_robustness.pdf` overwritten to replace the older cached PDF.

## 2. Final Change-Control Verification (100% Frozen Core)
- **Research Question & Hypothesis:** UNCHANGED
- **Dataset & Preprocessing Funnel (`13,570 → 11,876`):** UNCHANGED
- **Lexicon v2 (`config/lexicon_v2.json`) & Ex3 v1 (`config/lexicon_v1_ex3.json`):** UNCHANGED
- **Models, Tuning Grids, Seeds & Original Ex4 CSVs:** UNCHANGED (zero retraining)
- **Primary `PARTIAL_SUPPORT` Conclusion & Numbers:** UNCHANGED
- **Bibliography (`paper/references.bib`, 18 sources):** UNCHANGED (`git diff paper/references.bib` empty)
