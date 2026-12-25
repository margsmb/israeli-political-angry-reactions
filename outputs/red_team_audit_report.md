# Mandatory 6-Role Red-Team Audit Report (Ex4 / Final Seminar Package)

**Project:** *Predicting Elevated Angry Reactions in Israeli Political Facebook Posts*  
**Auditor stance:** Adversarial pre-submission review across all 6 L06 reviewer roles.  
**Date:** December 2026  

---

## Overall Verdict: **Strong Submission — Ready for Overleaf Compile & GitHub Push, With Candid Known Limitations**

No fatal leakage, fabrication, privacy leak, or causal-overclaiming bugs were found. Below are the exact verification checks passed and every real weakness a tough reviewer can still attack.

---

## Role 1 — Number Tracer
**Question:** *Does every single number in tables, figures, abstract, prose, memo, and slides trace directly to a saved CSV/JSON?*
- **Verified PASS:** `src/verify_all_numbers.py` reports `ALL_CHECKS_PASSED` (7/7 checks: funnel arithmetic `13,570 → 12,984 → 12,606 → 12,090 → 11,876`, zero leakage across 60/40, 70/30, 80/20, Cycle 1→2, Cycle 1+2→3, confusion matrix reconciliation, RF per-seed mean/SD reconciliation, bootstrap/Holm bounds, `.gitignore` guard, clean `.tex` exports).
- **Verified PASS:** `dev_pos_rate` reconciled across `main.tex`, `README.md`, and `outputs/ex4_run_meta.json` (`751 / 8,313 = 9.03%`, correcting the old Ex3 `9.02%` rounding drift).
- **Weakness Flagged (Low–Medium):** Controlled perturbation checks in `src/run_robustness.py` (add-one-in, leave-one-out, `ge_20`, `ge_50`, `60/40`, `80/20`, `shift(1)`, `netanyahu_excluded`) reuse primary Dev-tuned hyperparameters rather than running fresh inner tuning on each perturbed dataset (`sigma_0.5`, `sigma_2.0`, `cycle1_to_cycle2_BLIND`, and `cycles12_to_cycle3` *do* run fresh inner tuning). This is disclosed explicitly in Section 3.4.
- **Weakness Flagged (Low):** Subgroup rows in `outputs/ablation_and_robustness.csv` (caretaker vs. election peak; top-tertile vs. mid/low activity) report descriptive `ΔAP` without bootstrap CIs. Clearly labeled `(descriptive)` in Table 5.

## Role 2 — Setup Referee
**Question:** *Is the evaluation leak-free, fair across ladder tiers, reproducible, and free of hidden researcher degrees of freedom?*
- **Verified PASS:** Strict chronological splits with zero date overlap and zero exact text overlap; frozen training-window thresholds; post-publication engagement (`comments`, `shares`, reaction totals, user comments) strictly excluded; `src/audit_lexicon_dev.py` drops the entire 30% test split before matching; identical inner 56/14 tuning budget (`LR C` 7 values, `RF max_depth` 5 values) across `L1a–L4`.
- **Verified PASS:** Full Ex3→Ex4 deviations table (Table 1) and pinned environment (`Python 3.14.0`, 8 pinned packages in `requirements.txt` and `outputs/environment_info.json`).
- **Weakness Flagged (Medium–High — Honest Disclosure Mandatory):** The primary 30% test window (`12 Nov 2019 – 31 Mar 2020`) is a **non-blind re-evaluation** because Ex3 inspected it during pilot error analysis. Although we added an untouched **blind** Cycle 1→2 split (`N_test=2,683`, 14 pages), that blind window is smaller and precedes the third election cycle.
- **Weakness Flagged (Low–Medium):** `outputs/dataset_provenance.json` records a verified SHA-256 hash (`ea3015cb...6507109`) of `AllPosts201811_202003.csv`, but the upstream `jschler/ILElectionData` **git commit hash** is marked `unverified_local_copy`. Running `python scripts/download_data.py --download` on a clean machine will capture it.
- **Weakness Flagged (Low):** Local machine lacks `pdflatex`/`xelatex`, so final PDF layout, page count (target 8–10 pages main body), and Hebrew glyph rendering in Appendix C must be visually verified in Overleaf using **XeLaTeX**.

## Role 3 — Evidence Reader
**Question:** *Do the headline claims match the tables and CIs without cherry-picking?*
- **Verified PASS:** Pre-declared decision rule yields **`PARTIAL_SUPPORT`** (`3/4` primary L2 page-clustered CIs > 0 at `p_Holm=0.004`), honestly highlighting that **LR L2 vs. L1a** marginally crosses zero at the page level (`+0.037 [-0.012, +0.077]`, `p_Holm=0.054`).
- **Verified PASS:** Side-by-side Ex3 v1 vs. Ex4 v2 table openly reports that **LR L4 AP is slightly lower under v2 than v1 (`0.259` vs. `0.274`)** despite higher ROC-AUC (`0.741` vs. `0.736`).
- **Verified PASS:** Practical effect size translated per 1,000 posts (`LR L2` halves alerts `423→213` and false alarms/TP `7.98→4.01`; `RF L4` `32.7%` precision, `2.06` false alarms/TP), honestly noting it is for *triage*, not autonomous decisions.
- **Weakness Flagged (Low):** Notice `RF L4` achieves higher precision (`32.7%`) only at a lower recall (`29.2%`) under default threshold `p=0.5`, whereas `LR L4` has higher recall (`48.5%`) and lower precision (`24.1%`); comparing them at matched alert rate or plotting `fig2_pr_curves` prevents misleading threshold comparisons. (Both curves are shown in Figure 2.)

## Role 4 — Robustness Skeptic
**Question:** *Could a single page, threshold quirk, low-denominator artifact, or time window explain the result?*
- **Verified PASS:** Gains hold across `0.5σ / 1.0σ / 2.0σ`, `total_reactions >= 20 / >= 50`, `60/40`, `80/20`, expanding-history `shift(1)`, Cycles 1+2→3 (`+0.055 / +0.060`), and **Netanyahu-excluded** (`N_test=3,008`, 22 pages: LR `+0.042`, RF `+0.036`). Per-page breakdown shows `L2 > L1b` on **20/23 pages (87.0%)** in LR and **16/23 (69.6%)** in RF.
- **Weakness Flagged (Medium):** On the untouched **blind Cycle 1→2** window (`14` eligible pages), **LR L2** is significant (`+0.040 [+0.010, +0.070]`, `p_Holm=0.016`), but **RF L2** marginally crosses zero (`+0.029 [-0.004, +0.062]`, `p_Holm=0.045`).
- **Weakness Flagged (Medium–High — Substantive Finding):** Standalone **`Out-group / Rival`** references show **null AP lift** (`LR +0.013 [-0.009, +0.034]`, `RF +0.000 [-0.021, +0.007]`), sharply contrasting with US findings (Rathje et al., 2021). This is framed candidly as a core empirical finding rather than hidden.
- **Weakness Flagged (Low):** Note `Moshe kahalon` has only `N_test=13` (`1` positive) and `Bezazel Smotrich` only `2` positives in Test, making individual AP numbers noisy for those tiny pages (Table 8 in Appendix D shows exact `N_test` and `Pos.` transparently).

## Role 5 — Error Analyst
**Question:** *Is the 100-post audit complete, privacy-safe, and informative about construct validity?*
- **Verified PASS:** Exactly `50 FP + 50 FN` stratified across `22` active test pages each, upgraded from Ex3's `30` posts. `src/audit_manuscript.py` confirmed **0 verbatim 8-word leaks** across `main.tex`, `response_to_feedback_memo.tex`, `talk_deck_outline.md`, and `README.md`.
- **Verified PASS:** Rich linguistic diagnosis: supporter-rallying dilution (`52%` FP), empathetic/homograph contexts (`30%` FP), unseen Hebrew forms/double prefixes (`66%` FN), sarcasm/media (`14%` FN), external "Angry AT author" backlash (`8%` FN).
- **Weakness Flagged (Medium):** **Dev semantic audit (`120` posts) was coded by a single annotator**, so inter-rater reliability (**Cohen's `κ`**) could not be computed.
- **Weakness Flagged (Medium):** **`lex_antielite_corrupt`** achieved `80.0%` surface precision but only **`42.5%` contextual precision (`17/40`)** on Dev (broad terms *disaster*/*danger* frequently appeared in non-anti-elitist contexts) — proving that predictive lift does not equal clean semantic construct validity.
- **Weakness Flagged (Low):** One Dev row (`DEV_110`, noted unclear) has blank `contextual_alignment` (`n=119/120` coded), and one Test FP row (`FP_34`) has blank `fixable_or_label_noise` (`n=99/100` coded). Both are reported transparently without imputation.

## Role 6 — Claim Auditor
**Question:** *Are verbs strictly predictive, privacy/dual-use addressed, and open items honestly disclosed?*
- **Verified PASS:** Automated `src/audit_manuscript.py` (expanded to flag `\bdriver\b`, `\bdrivers\b`, and `\bshows that\b` in addition to prior causal verbs) caught and fixed earlier subtle wording (`triggering`, `Drives`×2, and `driver` in the Fig. 3 caption) and reports **0 causal-verb violations**, **0 verbatim quote leaks**, **0 LaTeX/Bib/Ref issues**, and **0 key-number mismatches**.
- **Verified PASS:** Post-audit polish applied across `paper/main.tex` (tightened 5-sentence Abstract, `854` raw `Data` duplicate reconciliation, `6,029` missing shares note, `>20%` Arabic design-choice label, Sec 2.2/2.3 precision wording, informative narrow null for `Out-group/Rival`, 5-axis contrast with Rathje et al. 2021, explicit voter-scope disclaimer, direction-of-bias + fix on every limitation bullet, 1-paragraph 4-move Conclusion), `paper/response_to_feedback_memo.tex` (now covers **Ex1–Ex3** + L04–L06 on 1 page), and `paper/talk_deck_outline.md` (Slide 10 repo URL + 1-line AI-use statement; `Author (Year)` citations).
- **Verified PASS:** Live GitHub URL embedded across `paper/main.tex`, `paper/response_to_feedback_memo.tex`, `paper/talk_deck_outline.md`, and `README.md`: `https://github.com/margsmb/israeli-political-angry-reactions`.
- **Verified PASS:** 4-part AI-use statement (Appendix E & `README.md`) includes rejected drafts and bugs caught. Dual-use risk, March 2020 zero-comments anomaly (`72.74%`), unequal archival accrual windows, and target ambiguity are all explicitly addressed.
- **Remaining User Action Items:**
  1. Upload `paper/main.tex`, `paper/references.bib`, and `outputs/figures/*.pdf` to Overleaf, compile with **XeLaTeX**, and verify final page count (8–10 pages main body + 1-page `response_to_feedback_memo.tex`, zero overfull hboxes, crisp Hebrew table in Appendix C).
  2. Fill the 2-row placeholder table at the bottom of `paper/response_to_feedback_memo.tex` after receiving Ex4 feedback and 28.12 workshop peer review.
