# Conference Talk Deck Outline (~10 Slides, Strict 10:00 Timing + Backup Slides)

**Title:** Predicting Elevated Angry Reactions in Israeli Political Facebook Posts  
**Presenter:** Margarita Simbirsky (M.Sc. CS, HIT) | **Advisor:** Prof. Jonathan Schler  
**Design Rules (L06):**
- Minimum body font size: **20 pt** (captions/footnotes >= 14 pt)
- One clear takeaway per slide; **sentence-style message titles** (never generic labels like "Results")
- Maximum ~35–45 words per slide + 1 main visual
- **Privacy rule:** Paraphrase all post examples; **zero** verbatim quotes and **zero** commenter names
- **Claim rule:** Strictly predictive phrasing throughout (no causal verbs)

---

## Slide 1 (0:00–0:45 | 45 s) — Title Slide
**Message Title:** Can Pre-Publication Hebrew Text Predict Author-Relative *Angry* Surges on Israeli Political Facebook?  
- **Visual:** Clean title block + small icons (Text + Metadata → Chronological Split → *Angry* Surge Ranking).
- **On-Slide Text:** Margarita Simbirsky | Applied Research Seminar (HIT) | Prof. Jonathan Schler | Retrospective, out-of-time, non-causal predictive study.
- **Speaker Notes:**
  - State clearly that this is a *predictive*, non-causal study using only pre-publication text and metadata.
  - Note the core tension: *Angry* reactions mix anger *at* the author with anger *with* the author.
  - Preview the headline answer: partial support for our predefined Hebrew lexicon, stronger gains for full-vocabulary TF-IDF.

## Slide 2 (0:45–1:30 | 45 s) — Research Gap & RQ
**Message Title:** Prior Work Explains *Angry* Counts In-Sample, Leaving Out-of-Time Hebrew Prediction Untested  
- **Visual:** 2-column contrast card: *Explanatory Studies* (Rathje et al. (2021), Jost et al. (2020), Humprecht et al. (2024)) vs. *Predictive Benchmarks* (Pool & Nissim (2016), Basile et al. (2018), Benedetto et al. (2023)).
- **On-Slide Text:** Author baselines account for huge variance (ICC = 0.66, Jost et al. (2020)). RQ: Do predefined Hebrew features beat author + posting-time metadata out of time?
- **Speaker Notes:**
  - Highlight why we normalize *Angry* share within each politician's training history instead of raw counts.
  - Mention removing *urgency* from Ex3 to align Lexicon v2 1:1 with the literature review.
  - State our claim boundary: active Hebrew political pages in 2018–2020.

## Slide 3 (1:30–2:25 | 55 s) — Data & Leak-Free Pipeline
**Message Title:** We Built a Leak-Free Chronological Pipeline Across 11,876 Israeli Election Posts  
- **Visual:** Simplified 5-box horizontal pipeline (adapted from Figure 1 in `paper/main.tex`).
- **On-Slide Text:** `ILElectionData` (13,570 → 11,876 clean Hebrew posts, 25 Dev / 23 Test pages). Outcome: $\text{AngryRatio} > \mu_{p,\text{train}} + 1\sigma_{p,\text{train}}$. Mar 2020 0-comment anomaly (72.7%) does not affect Reactions.
- **Speaker Notes:**
  - Walk briefly through exclusions: `No Text`, non-Hebrew (Ayman Odeh dropped), zero-reaction, and 214 text duplicates.
  - Disclose clearly: 30% test window is a *non-blind re-evaluation* of Ex3; Cycle 1→2 is an *additional chronological check* (Cycle 2 texts overlapped Dev 70%).
  - Confirm zero comments, shares, or future thresholds enter features or labels.

## Slide 4 (2:25–3:20 | 55 s) — Literature-Grounded Lexicon v2 & Setup
**Message Title:** Four Literature-Grounded Hebrew Categories Were Audited Strictly on Dev Before Testing  
- **Visual:** Clean 4-row mini-table (Category | Key Citation | Dev Post Coverage):
  1. Out-group / Rival (10.4%) — Rathje et al. (2021); Jost et al. (2020)
  2. Anti-Elitism / Corruption (6.0%) — Jost et al. (2020); Humprecht et al. (2024)
  3. Direct Anger (1.3%) — Bene (2017); Eberl et al. (2020)
  4. Expressive Punct. / Flooding (0.3%–0.7% each) — Pool & Nissim (2016)
- **On-Slide Text:** Matched L0–L4 ladder; inner 56/14 forward validation tuning; LR + 5-seed RF; paired page-clustered 95% bootstrap CIs and Holm-adjusted *p*-values.
- **Speaker Notes:**
  - Note the two Dev-only collision catches we fixed before freezing v2 (*party* inflections and *in/to their place*).
  - Emphasize identical hyperparameter tuning budget for every ladder tier (`LR C`, `RF max_depth`).
  - State the pre-declared decision rule (`PARTIAL_SUPPORT` = 2–3/4 page CIs > 0).

## Slide 5 (3:20–4:30 | 70 s) — Headline Out-of-Time Result
**Message Title:** Predefined Hebrew Features Earn Partial Support (3/4 Page CIs > 0), While Full Text Leads  
- **Visual:** `outputs/figures/fig1_forest_delta_ap.png` (large, full width).
- **On-Slide Text:**
  - **L2 vs. L1b:** LR +0.054 [+0.032, +0.078], RF +0.050 [+0.024, +0.067] (*p* = 0.004)
  - **L2 vs. L1a:** RF +0.068 [+0.031, +0.111]; LR +0.037 [-0.012, +0.077] (crosses 0)
  - **L4 Full Text:** AP 0.259 (LR) / 0.263 (RF) — all 8 CIs > 0
- **Speaker Notes:**
  - Point straight to the vertical zero line on the forest plot: 3/4 primary L2 bars clear zero; LR vs. L1a marginally crosses zero at the page level.
  - Remind the audience this 30% window is non-blind relative to Ex3.
  - Highlight why clustering by page matters when author styles vary.

## Slide 6 (4:30–5:25 | 55 s) — Practical Effect Size ("So What?")
**Message Title:** Adding Hebrew Text Cuts False Alarms per True Surge From 8 Down to 2–4  
- **Visual:** Compact bar/callout chart per 1,000 incoming posts (source: `outputs/confusion_and_practical_impact.csv`).
  - LR L1b (Metadata): 423 alerts | 11.1% precision | **7.98** false alarms / TP
  - LR L2 (Lexicon v2): 213 alerts | 20.0% precision | **4.01** false alarms / TP
  - RF L4 (Full Text): 91 alerts | 32.7% precision | **2.06** false alarms / TP
- **Speaker Notes:**
  - Translate AP into real analyst workload per 1,000 posts (note: RF confusion counts use the 5-seed probability-averaged ensemble `p >= 0.5`: `32.7%` prec / `29.2%` rec, vs. per-seed mean `31.6%` / `28.4%` in Table 2).
  - Exploratory shared Top-10% alert budget (`100` reviewed/1,000): LR catches `15.7 → 24.7 → 30.3` and RF `20.8 → 25.8 → 31.2` true surges (`L1b → L2 → L4`).
  - Emphasize the honest ceiling: 2–4 false alarms remain per true surge, so use for *triage/ranking*, not autonomous decisions.
  - Mention `fig2_pr_curves_L0_L4.png` is available in the paper.

## Slide 7 (5:25–6:35 | 70 s) — Key Surprise: Category Ablation & Dev Audit
**Message Title:** Anti-Elitism Accounts for Lexical Lift While Standalone Out-Group References Show Null Gain  
- **Visual:** `outputs/figures/fig3_ablation_and_robustness.png` Panel A (crop or focus left panel) + 3-line semantic precision badge.
- **On-Slide Text:**
  - Anti-Elitism add-one-in: RF +0.029 [+0.004, +0.050] (but only **42.5%** Dev contextual precision!)
  - Out-group / Rival alone: LR +0.013 [-0.009, +0.034], RF +0.000 (null)
  - 120-post Dev audit: **86.7%** surface | **65.5%** contextual precision
- **Speaker Notes:**
  - Contrast directly with US findings (Rathje et al., 2021): in multiparty Israeli politics, *the left* acts as both rival attack and in-group identity label.
  - Emphasize the nuance: Anti-Elitism predicts *Angry* surges best even though broad words (*disaster*, *danger*) often appear in non-populist contexts.
  - Note single-coder limitation (no Cohen's $\kappa$).

## Slide 8 (6:35–7:35 | 60 s) — Robustness & Additional Chronological Check
**Message Title:** Lexical Gains Persist Across Thresholds, Netanyahu Exclusion, and 87% of Test Pages  
- **Visual:** `outputs/figures/fig4_per_page_ap.png` OR `fig3` Panel B (recommend `fig4_per_page_ap.png` for instant visual clarity!).
- **On-Slide Text:**
  - **Cycle 1→2 (Chrono check):** LR +0.040 [+0.010, +0.070] (*p* = 0.016) | RF +0.029 [-0.004, +0.062]
  - **Netanyahu excluded** (3,008 posts, 22 pages): LR +0.042 | RF +0.036
  - **Per-page wins (L2 > L1b):** 20/23 pages in LR (87%), 16/23 in RF (70%)
- **Speaker Notes:**
  - Point out that results hold at 0.5/1/2$\sigma$, $\ge 20/\ge 50$ reactions, 60/40, 80/20, and expanding-history labels.
  - Candidly flag that Cycle 2 texts overlapped Dev 70% (so Cycle 1→2 is an additional chronological check, not an independent blind test) and RF marginally crossed zero on those 14 pages.
  - Confirm Netanyahu (15.6% of corpus) does not account for the lift.

## Slide 9 (7:35–8:50 | 75 s) — 100-Post Paraphrased Error Analysis
**Message Title:** Supporter Dilution Dominates False Positives; Missing Hebrew Forms Dominate False Negatives  
- **Visual:** Side-by-side horizontal bar chart of `50 FP` vs. `50 FN` mechanisms (source: `outputs/error_taxonomy_summary.csv`).
- **On-Slide Text (strictly paraphrased):**
  - **FP (50):** Supporter-rallying dilution **52%**, empathetic/homograph contexts **30%**, media/sarcasm **12%**, near-cutoff **6%**
  - **FN (50):** Unseen Hebrew forms/prefixes **66%**, sarcasm/media **14%**, external “angry at author” backlash **8%**, empathetic crises **8%**, near-cutoff **4%**
- **Speaker Notes:**
  - Give 2 *paraphrased* examples: (1) coalition-realignment announcement drawing heavy audience anger despite conciliatory tone; (2) harsh judicial/corruption attack missed because of double prefixes (*and-the-*, *that-the-*) and inflected shaming verbs.
  - Note unvocalized homographs (e.g., *their place* vs. *outrageous*) and partisan camp inversion spotted during manual coding.

## Slide 10 (8:50–10:00 | 70 s) — Honest Limits, Ethics & Conclusion
**Message Title:** Surface Hebrew Rules Hit a Clear Ceiling; Contextual Multimodal Models Are the Next Step  
- **Visual:** Clean 3-column summary (Takeaway | Key Limits | Next Steps).
- **On-Slide Text:**
  - **Takeaway:** Partial support for Lexicon v2 (3/4 page CIs > 0); TF-IDF reaches AP ~0.26; strictly predictive.
  - **Limits:** Non-blind 30% window, target ambiguity, static accrual, single-coder audit, Hebrew morphology/homographs, dual-use ethics.
  - **Next:** Contextual Hebrew transformers (e.g., AlephBERT/DictaBERT) + image/video cues + dual-coded validation.
  - **Repo:** https://github.com/margsmb/israeli-political-angry-reactions
  - **AI-use:** Generative AI assisted code refactoring, LaTeX formatting, and English editing; all code, numbers, and 220 manual Hebrew codings were verified by the author.
- **Speaker Notes:**
  - Reiterate privacy compliance: no raw data or comments in GitHub; all examples paraphrased.
  - State the honest bottom line without inflating effect sizes.
  - Invite questions and note backup slides are ready.

---

## Backup Slides (For 5-Min Q&A — After Slide 10)

### Backup 11 — Ex3 Lexicon v1 vs. Ex4 Lexicon v2 (Side-by-Side)
- Table from `outputs/ex4_v1_vs_v2_comparison.csv`: v2 beats v1 on L2 (LR `0.174` vs `0.169`, ROC `0.623` vs `0.591`; RF `0.186` vs `0.184`) and RF L4 (`0.263` vs `0.261`), while **LR L4 AP is slightly lower under v2 (`0.259` vs `0.274`)** despite higher ROC-AUC (`0.741` vs `0.736`).

### Backup 12 — Full Hyperparameter Tuning Curves & Reproducibility
- Visual: `outputs/figures/fig5_val_tuning_curves.png`.
- Pinned versions (`Python 3.14.0`, `pandas 3.1.2`, `scikit-learn 1.10.0`), single command `python scripts/reproduce_all.py`, 7 automated checks in `src/verify_all_numbers.py`, and March 2020 zero-comments audit (`771/1,060 = 72.74%`).

### Backup 13 — Full Dev Semantic Precision Breakdown & Hebrew Linguistic Notes
- Table from `outputs/dev_semantic_audit_summary.csv` (`lex_direct_anger`: 97.5% / 76.9% [n=39]; `lex_outgroup_rival`: 82.5% / 77.5%; `lex_antielite_corrupt`: 80.0% / 42.5%).
- Paraphrased examples of Hebrew homographs (*confiscating* vs. *boycotting*; *their place* vs. *outrageous*), double prefixes (*she-ha-*, *ve-ha-*), and uncaptured verb/adjective inflections.
