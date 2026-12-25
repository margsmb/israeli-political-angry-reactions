# Final Minor Pre-Submission Corrections Log

**Project:** *Predicting Elevated Angry Reactions in Israeli Political Facebook Posts*  
**Date:** December 2026 | **Scope:** Reporting, figures, layout, memo accuracy, and plain MSc prose polish (zero new experiments, frozen bibliography).

| # | Issue Identified | Original Wording / Presentation | Correction Applied | File & Section | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 1 | Figure 4 (`fig3_ablation_and_robustness`) label & PDF clipping | Yellow highlight + `[BLIND]` / tight margins clipping `Dominance`, Fig. 2 title, and Fig. 5 names | Removed yellow highlight; relabeled `Cycle 1 → 2 (Chrono; Dev overlap)`; added `bbox_inches="tight", pad_inches=0.18` on all figures; widened `wspace=0.72` | `src/generate_figures.py`; `outputs/figures/*.{png,pdf}` | VERIFIED |
| 2 | Fig. 5 (`fig4_per_page_ap`) edge-case note | Missing small-sample note for Moshe kahalon | Added `(note that Moshe kahalon has only n=13, 1 positive, producing an AP=1.000 small-sample edge case)` | `paper/main.tex` Fig. 5 caption | VERIFIED |
| 3 | Abstract `p_Holm=0.004` ambiguity | `"three of four primary comparisons; p_Holm=0.004"` | `"three of four primary comparisons, each with p_Holm=0.004"` | `paper/main.tex` Abstract | VERIFIED |
| 4 | Urgency removal over-attribution | Attributed LR L4 AP drop (`0.274→0.259`) specifically to `urgency` tokens | Reworded to `"combined changes between Lexicon v1 and Lexicon v2 (category revisions and collision exclusions), rather than the removal of urgency alone"` | `paper/main.tex` Sec. 4.1 | VERIFIED |
| 5 | Target ambiguity worded as `"irreducible label noise"` | Conflated semantic ambiguity with corrupted binary label | Distinguished target-ambiguity semantic limit from omitted visual/link predictive modality; removed fixed bias-direction claim | `paper/main.tex` Sec. 5 (Limitations) | VERIFIED |
| 6 | Table 3 vs. Table 6 `μ+1.0σ` CI mismatch (`±0.002`) | Table 6 showed standalone bootstrap draws (`[+0.033,+0.078]` / `[+0.022,+0.068]`) | Aligned Table 6 main row to Table 3's exact CIs (`[+0.032,+0.078]` / `[+0.024,+0.067]`) and added 1-line note explaining `p_Holm=0.006` (6-test vs 4-test family) | `paper/main.tex` Table 6 | VERIFIED |
| 7 | Appendix C developer comment | `(compile with XeLaTeX for native Hebrew glyphs)` | Removed internal build note from Appendix C prose | `paper/main.tex` Appendix C | VERIFIED |
| 8 | Pagination (Conclusion spilling onto p. 11) + Implications | Missing concise Implications; figures slightly too wide | Added 2-sentence predictive `Implications` paragraph; tightened float spacing and figure widths (`0.73–0.77\textwidth`) | `paper/main.tex` Sec. 5 & preamble | VERIFIED (verify visually in Overleaf) |
| 9 | Natural human MSc academic style | 13+ prose em-dashes, AI clichés (`central arena`, `merit attention`, `Conversely`, `Accordingly`, `Moreover`, `echoing`, `mirroring`), 50–90 word sentences | Replaced with plain, direct, human MSc academic prose and shorter sentences across Abstract and Secs. 1–6 while keeping every number, citation, and claim limit intact | `paper/main.tex` Abstract, Secs. 1–6 | VERIFIED |
| 10 | Memo wording, prior grades & `Tables 3–6` ref | `"maps every critique... (80/72/81)"` and `Tables 3–6` | Changed to `"summarizes the key feedback received to date..."` (grades removed) and `Tables 3, 4, 6` | `paper/response_to_feedback_memo.tex` | VERIFIED |

## Change-Control Verification
- **Zero** new experiments, model retraining, or predictions generated.
- **Zero** changes to dataset, Lexicon v2, RQ, hypotheses, or original Ex4 CSV outputs.
- **Zero** changes to `paper/references.bib` (all 18 references identical; `git diff paper/references.bib` empty).
- **Pending user visual check in Overleaf:** Re-upload `paper/main.tex`, `paper/response_to_feedback_memo.tex`, and `outputs/figures/*.pdf` into `figures/`, compile with **XeLaTeX**, and verify (a) Fig. 4 shows `Cycle 1 → 2 (Chrono; Dev overlap)` with no clipping, (b) Conclusion lands cleanly on Page 10, and (c) Page 14 Hebrew glyphs in Appendix C render cleanly.
