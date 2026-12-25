# Final Academic Audit Report (7-Role Reviewer Simulation & L06 Rubric)

**Project:** *Predicting Elevated Angry Reactions in Israeli Political Facebook Posts*  
**Author:** Margarita Simbirsky (M.Sc. CS, HIT) | **Advisor:** Prof. Jonathan Schler  
**Revision Date:** December 2026 (Post-ChatGPT External Audit Integration)  
**Repository:** https://github.com/margsmb/israeli-political-angry-reactions

---

## 1. Seven-Role Academic Reviewer Simulation (After Revisions)

| Role | Finding | Severity | Evidence / Fix Applied | Verdict |
| :--- | :--- | :---: | :--- | :---: |
| **1. Number Tracer** | Every headline number maps cleanly to CSV/JSON/NPZ artifacts, scripts, configs, and seeds. Resolved the apparent RF L4 Prec/Rec gap (`31.6%/28.4%` vs `32.7%/29.2%`). | Resolved (P0) | `outputs/NUMBER_TRACEABILITY_REPORT.csv`; Table 2 = 5-seed means, Sec 4.2 = 5-seed probability-averaged ensemble (`p ≥ 0.5`). | **PASS** |
| **2. Setup Referee** | Critical `Cycle 1→2` terminology fix completed: Cycle 2 overlapped Dev 70% texts used in Lexicon v2 refinement, so it is no longer called "blind." Baseline ladder (`L0–L4`) table added; decision-rule timing clarified as post-Ex3/pre-Ex4. | Resolved (P0–P1) | `main.tex` Sec 3.1, 3.4, Table `tab:ladder`, Fig 3, memo, slides, README, `EXPERIMENT_DECISION_LOG.md`. | **PASS** (with honest non-blind limits) |
| **3. Evidence Reader** | Corrected `"Holm-corrected CIs"` → `"paired page-clustered 95% bootstrap CIs and Holm-adjusted p-values"`. Added exploratory `L4 vs L3` (`LR +0.007` inconclusive; `RF +0.020 p=0.008`) and shared Top-10% alert budget (`100` reviewed/1,000). | Resolved (P1) | `src/stats_tests.py` verified; `outputs/exploratory_l4_vs_l3_and_topk.csv`; `main.tex` Sec 4.1–4.2. | **PASS** |
| **4. Robustness Skeptic** | Gains hold across `0.5/1/2σ`, `≥20/≥50` reactions, `60/40`, `80/20`, `shift(1)` expanding history, Netanyahu-excluded (`+0.042/+0.036`), and `20/23` LR / `16/23` RF pages. Cluster-count limit (`23` pages) and shared national-event dependence explicitly noted. | Minor open | Perturbation checks reuse primary Dev-tuned hyperparams (disclosed in Sec 3.4); Cycle 1→2 RF marginally crosses zero. | **PASS** |
| **5. Error Analyst** | Quantified LR L4 recovery of unseen-lexical FNs (`12/33 = 36.4%`, `14/50 = 28.0%` all FN). Clarified unprefixed `מקומם` (`2` FP) and `המקומם` (`1` FP) vs excluded `במקומם/למקומם`. Framed dilution/backlash labels as coded interpretations, not proven user intent. | Resolved (P1) | Verified against `error_analysis_100_coded.csv` (privacy preserved, 0 verbatim quotes). Dev semantic audit remains single-coded (no `κ`). | **PASS** |
| **6. Claim Auditor** | Predictive-verb audit passes with **0 violations** (incl. `driver`/`drivers`/`shows that`). Separated predictive lift from construct validity (`Anti-Elitism` `42.5%` context precision). Qualified March 2020 anomaly, `"AP ceiling"` → `"observed limit"`, and Conclusion's transformer next step. | Resolved (P1) | `src/audit_manuscript.py` (`ALL_MANUSCRIPT_CHECKS_PASSED`); `main.tex` Sec 4.3, 5, 6. | **PASS** |
| **7. Academic Editor** | Tightened 5-sentence Abstract (~165 words), streamlined 3-bullet contributions, relocated `tab:v1_vs_v2` to App. D (`Table 12`) to fix pagination, replaced loose `"null lift"` / `"Full-vocabulary"` / `"surge"` wording, fixed XeLaTeX `bidi` bug and float-page gap, and rebuilt standalone `response_to_feedback_memo.tex` header with **zero `??` refs** (1 A4 page). | Resolved (P2) | Verify final PDF pagination in Overleaf (XeLaTeX) after uploading updated `main.tex`, memo, and `fig3_ablation_and_robustness.pdf`. | **PASS** (pending Overleaf visual check) |

---

## 2. Honest L06 Paper Rubric Estimate (60-Point Scale)

> **Syllabus Note (Flagged for Prof. Schler Confirmation):** L06 slides contain two minor internal inconsistencies: main-body length (`6–8` vs `8–10` pages) and paper rubric total (`60` vs `65` points). Below uses the detailed 60-point breakdown.

| Criterion (L06 Detailed Rubric) | Max | Pre-Revision Est. | Post-Revision Est. | Justification & Remaining Deductions |
| :--- | :---: | :---: | :---: | :--- |
| Red thread (RQ → gap → method → results → conclusion) | 10 | 8.5 | **9.5** | Tightened 3-bullet contributions, explicit `L0–L4` table, clean alignment across all sections. |
| Abstract & title | 10 | 8.5 | **9.5** | Concise 5-sentence Abstract with exact numbers, non-blind & Cycle 1→2 overlap disclosure, accurate Holm phrasing. |
| Literature, RQ, method & results | 25 | 21.0 | **23.5** | Strong rigor, traceability CSV, RF aggregation clarity, exploratory `L4 vs L3` & Top-K; minor deductions for non-blind primary test reuse, single-coder Dev audit (no `κ`), and shared hyperparams on some perturbations. |
| Discussion & limitations | 15 | 12.5 | **14.0** | Candid predictive-vs-construct distinction, informative narrow null, 5-axis Rathje contrast, direction-of-bias + fix, qualified March 2020 anomaly, and honest dual-use ethics. |
| **Total (Paper Component)** | **60** | **50.5 / 60 (84.2%)** | **56.5 / 60 (94.2%)** | Honest estimate assuming clean Overleaf XeLaTeX PDF pagination inside 8–10 pages. |

---

## 3. Remaining Open Limitations (Honestly Disclosed, Not Concealed)
1. **No truly independent post-2020 blind test window** within this archive (primary 30% window was inspected in Ex3; Cycle 2 texts overlapped Dev 70%).
2. **Single-coder Dev semantic audit (120 posts)** — no inter-annotator Cohen's `κ` available.
3. **Upstream `ILElectionData` git commit hash** not captured on local copy (SHA-256 hash verified and logged in `outputs/dataset_provenance.json`).
4. **Static archival reaction counts** lack uniform accrual windows; **March 2020** exhibits a `72.74%` zero-comments scraping anomaly (comment fields unused, residual archival uncertainty remains).
5. **Unverified external references** (`Elmalech et al., 2026`; `Nave et al., 2018`) were intentionally excluded until primary sources are inspected.
6. **Final Overleaf XeLaTeX visual check** pending user re-upload of updated `paper/main.tex`, `paper/response_to_feedback_memo.tex`, and `outputs/figures/fig3_ablation_and_robustness.pdf`.
