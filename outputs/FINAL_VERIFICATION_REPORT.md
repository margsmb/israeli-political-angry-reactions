# Final Verification Report & Manuscript Freeze

**Project:** *Predicting Elevated Angry Reactions in Israeli Political Facebook Posts*  
**Author:** Margarita Simbirsky (M.Sc. CS, HIT) | **Advisor:** Prof. Jonathan Schler  
**Status:** **FROZEN FOR SUBMISSION** (December 2026)  
**Repository:** https://github.com/margsmb/israeli-political-angry-reactions

---

## 1. Existing Source Files Inspected (Zero New Experiments)
- `outputs/bootstrap_ci_and_tests_v2.csv` (Table 3 primary comparisons, 4-test `primary_L2` family)
- `outputs/ablation_and_robustness.csv` (Table 4 ablations & Table 6 robustness, 6-test `threshold_sensitivity` family)
- `outputs/ex4_baseline_ladder_v2.csv` & `outputs/rf_per_seed_log_v2.csv` (5-seed RF means)
- `outputs/confusion_and_practical_impact.csv` (5-seed RF ensemble at `p >= 0.5`)
- `outputs/exploratory_l4_vs_l3_and_topk.csv` (exploratory post-hoc checks from saved `outputs/test_predictions_v2.npz`)
- `config/lexicon_v2.json` (1:1 source of Appendix C Table 10)
- `paper/references.bib` (18 bibliographic entries, untouched)
- `paper/response_to_feedback_memo.tex` (1-page memo, untouched; `FINAL_CORRECTIONS_LOG.md` & `direction-of-bias` spelling confirmed exact)

---

## 2. Verified Table 3 vs. Table 6 Confidence Intervals (`μ + 1.0σ`, `L2 vs. L1b`)

| Source File | Model | ΔAP | 95% Page-Clustered CI | Holm Family | $p_{\text{Holm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `outputs/bootstrap_ci_and_tests_v2.csv` (Table 3) | LR | +0.054 | `[+0.032, +0.078]` | 4-test primary (`primary_L2`) | 0.004 |
| `outputs/bootstrap_ci_and_tests_v2.csv` (Table 3) | RF | +0.050 | `[+0.024, +0.067]` | 4-test primary (`primary_L2`) | 0.004 |
| `outputs/ablation_and_robustness.csv` (Table 6) | LR | +0.054 | `[+0.033, +0.078]` | 6-test threshold family | 0.006 |
| `outputs/ablation_and_robustness.csv` (Table 6) | RF | +0.050 | `[+0.022, +0.068]` | 6-test threshold family | 0.006 |

**Explanation & Fix Applied:** Minor differences (`±0.002`) between Tables 3 and 6 reflect separate bootstrap resampling runs (`src/run_ex4_experiments.py` vs. `src/run_robustness.py`), and `p_Holm` differs because Table 6 adjusts over a 6-test threshold family (`0.006`) vs. Table 3's 4-test primary family (`0.004`). Table 6 now reports the **exact** values from its cited source (`outputs/ablation_and_robustness.csv`) with a concise explanatory note beneath the table. Scientific interpretation is unchanged.

---

## 3. Additional Final Freeze Fixes
- **Figure 2 (`fig1_forest_delta_ap.{png,pdf}`) & Figure 4 (`fig3_ablation_and_robustness.{png,pdf}`):** Regenerated from saved CSVs with `pad_inches=0.25`, shortened titles (`Paired ΔAP (95% Bootstrap CIs): Primary (L2) vs. Full-Text (L4)` and `B. Robustness: Thresholds, Cycles & Dominance`), adjusted `top=0.84, bottom=0.15` so suptitle and legend sit cleanly inside canvas, and preserved `Cycle 1 → 2 (Chrono; Dev overlap)` (zero `[BLIND]`).
- **Appendix C Table 10 (`tab:lexicon_v2`):** Separated Hebrew stems/phrases (pure RTL `\texthebrew{...}` only), English glosses & escaped regex rules (pure LTR), and exclusions (pure RTL `\texthebrew{...}` only) into dedicated columns so XeLaTeX never scrambles mixed Hebrew/English parentheses or drops curly braces.
- **`scripts/reproduce_all.py`:** Added `src.run_exploratory_checks` so single-command reproduction regenerates all saved artifacts.

---

## 4. Change-Control Confirmation
- **Zero** new experiments, model retraining, bootstrap runs, or predictions.
- **Zero** changes to dataset, RQ, hypothesis, Lexicon v2, or original Ex4 CSV outputs.
- **Zero** changes to `paper/references.bib` (18 entries identical) or `paper/response_to_feedback_memo.tex`.
- **Zero** prose rewrites to Abstract, Introduction, Methodology, Discussion, or Conclusion.

## 5. Remaining Inherent Research Limitations (No Further Revision Cycle Proposed)
1. Primary 30% test window was previously examined in Ex3 (non-blind re-evaluation); Cycle 2 texts overlapped Dev 70%.
2. Dev semantic audit (120 posts) is single-coded (no inter-annotator Cohen's `κ`).
3. Upstream `ILElectionData` git commit hash unverified on local copy (SHA-256 recorded).
4. Static archival counts lack uniform accrual windows; March 2020 exhibits a `72.74%` zero-comments scraping anomaly (comment fields unused).
5. Final PDF visual inspection of Page 14 (Appendix C Hebrew) and regenerated Figs. 2 & 4 must be confirmed after uploading updated files to Overleaf and compiling with **XeLaTeX** (`xelatex` is not installed locally).

---

## 6. Final Pre-Submission Quality-Check Change Log (Frozen)
- **Appendix C (`paper/main.tex`):** Simplified Table 10 caption (removed `"Hebrew and English Separated into Pure RTL/LTR Columns"`) and added compact **Table 11 (`tab:lexicon_v2_rules`)** listing all **40 lexical terms verbatim** from `config/lexicon_v2.json` with exact prefix masks, suffix/variant rules, and clean RTL/LTR column separation.
- **Academic wording (`paper/main.tex`):**
  - Abstract: `"unseen Hebrew forms dominate false negatives (66.0%)"` → `"unseen Hebrew forms account for 66.0% of the sampled false negatives"`.
  - Sec. 4.1: `"Honest Side-by-Side Comparison"` → `"Side-by-Side Comparison"`.
  - Sec. 4.4: `"strongly positive"` → `"positive, with confidence intervals excluding zero"`.
  - Sec. 4.5: Explicitly attributed `52%`, `49%`, `66%`, and `70%` to the **sampled / rated sampled** error cases.
- **Response-to-Feedback Memo (`paper/response_to_feedback_memo.tex`):** Synced shifted Appendix table references (`Tables 10–12`, `Table 13`, `Table 14`); pending Ex4 & Dec 28 peer-review sections preserved untouched.
- **Untouched:** `paper/references.bib` (18 entries), hardware description (`31.36 GiB`), dataset, models, Lexicon v2, all numeric results, CIs, and `p`-values.
