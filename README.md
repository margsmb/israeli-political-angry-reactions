# Predicting Elevated Angry Reactions in Israeli Political Facebook Posts

**Author:** Margarita Simbirsky (M.Sc. Computer Science, Holon Institute of Technology — HIT)  
**Course:** Applied Research Seminar: Textual Analysis of Large Databases (Advisor: Prof. Jonathan Schler)  
**Repository:** https://github.com/margsmb/israeli-political-angry-reactions  
**Claim Scope:** Strictly **predictive** (retrospective, out-of-time, non-causal). We do not claim that text features cause audience anger.

---

## Research Question

> Can predefined Hebrew lexical and structural text features improve out-of-time prediction of unusually high, author-relative *Angry*-reaction shares in Israeli political Facebook posts, compared with author and posting-time metadata alone?

---

## Headline Verified Results (Non-Blind 30% Test Window + Cycle 1→2 Chronological Check)

Evaluated on $N_4 = 11,876$ cleaned Hebrew posts (`ILElectionData`, 1 Nov 2018 – 31 Mar 2020 UTC; Dev 70% `N=8,313`, 25 eligible pages, `9.03%` positive; Test 30% `N=3,563`, 23 active pages, `10.19%` positive) against frozen training-window thresholds ($\mu_{p,\text{train}} + 1\sigma_{p,\text{train}}$).  
*Note: The 30% test window is a **non-blind re-evaluation** of the Ex3 pilot window. Election Cycle 1→2 (`N_test=2,683`, 14 pages) is an **additional chronological robustness check** rather than a fully independent blind evaluation, because Cycle 2 texts overlapped the 70% Dev window used for Lexicon v2 refinement.*

| Level | Model (Inner 56/14 Tuned) | AP | ΔAP vs. L1a [95% Page CI] | ΔAP vs. L1b [95% Page CI] | ROC-AUC | Prec (C1) | Rec (C1) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **L0** | Dummy Prior | 0.102 | — | — | 0.500 | 0.000 | 0.000 |
| **L1a** | LogReg (`C=5.0`) | 0.137 | — | — | 0.541 | 0.111 | 0.466 |
| **L1a** | RF 5-seed (`d=None`) | 0.118±0.000 | — | — | 0.530 | 0.108 | 0.342 |
| **L1b** | LogReg (`C=5.0`) | 0.120 | — | — | 0.540 | 0.111 | 0.463 |
| **L1b** | RF 5-seed (`d=8`) | 0.137±0.001 | — | — | 0.583 | 0.132 | 0.479 |
| **L2** | LogReg (`C=0.05`) | **0.174** | +0.037 [-0.012, +0.077] | **+0.054 [+0.032, +0.078]** | 0.623 | 0.200 | 0.416 |
| **L2** | RF 5-seed (`d=16`) | **0.186±0.001** | **+0.068 [+0.031, +0.111]** | **+0.050 [+0.024, +0.067]** | 0.635 | 0.182 | 0.439 |
| **L3** | LogReg (`C=2.0`) | 0.252 | — | — | 0.734 | 0.236 | 0.468 |
| **L3** | RF 5-seed (`d=None`) | 0.242±0.003 | — | — | 0.727 | 0.304 | 0.260 |
| **L4** | LogReg (`C=2.0`) | **0.259** | **+0.122 [+0.085, +0.165]** | **+0.139 [+0.101, +0.173]** | 0.741 | 0.241 | 0.485 |
| **L4** | RF 5-seed (`d=None`) | **0.263±0.005** | **+0.145 [+0.086, +0.204]** | **+0.126 [+0.085, +0.161]** | 0.742 | 0.316 | 0.284 |

- **Pre-declared Decision Rule (`L2`, fixed post-Ex3 / pre-Ex4):** **`PARTIAL_SUPPORT`** (3/4 primary paired page-clustered 95% bootstrap CIs > 0 with Holm-adjusted $p_{\text{Holm}} = 0.004$; LR vs. L1a crosses 0 at page level, $p_{\text{Holm}} = 0.054$).
- **RF Aggregation Note:** Table metrics above are **5-seed means** (`seeds 42–46`; e.g., RF L4 Prec `31.6%`, Rec `28.4%`). Confusion-matrix workload counts in `outputs/confusion_and_practical_impact.csv` evaluate the **5-seed probability-averaged ensemble** (`mean(p) >= 0.5`; RF L4 Prec `32.7%`, Rec `29.2%`, `TP=106`, `FP=218`).
- **Additional Chronological Check — Cycle 1→2 (`N_test=2,683`, non-independent of Dev 70%):** LR L2 `+0.040 [+0.010, +0.070]` ($p_{\text{Holm}} = 0.016$); RF L2 `+0.029 [-0.004, +0.062]` ($p_{\text{Holm}} = 0.045$).
- **Exploratory Post-Hoc Checks (`outputs/exploratory_l4_vs_l3_and_topk.csv`):** `L4 vs L3` — LR `+0.007 [-0.008, +0.029]` ($p=0.183$, inconclusive), RF ensemble `+0.020 [+0.003, +0.036]` ($p=0.008$). Shared Top-10% review budget (`100` reviewed/1,000): LR catches `15.7 → 24.7 → 30.3` and RF `20.8 → 25.8 → 31.2` true surges (`L1b → L2 → L4`).
- **Human Audits:** 120 Dev posts (`86.7%` surface / `65.5%` contextual precision; `n=119` context-coded); 100 Test errors (`50` FP + `50` FN across 22 pages each; fixability `n=99` rated).

---

## Repository Structure

```text
├── config/
│   ├── lexicon_v1_ex3.json           # Frozen Ex3 pilot lexicon (comparison only)
│   └── lexicon_v2.json               # Primary literature-grounded Hebrew Lexicon v2
├── scripts/
│   ├── download_data.py              # Fetches & verifies ILElectionData CSV (SHA-256)
│   └── reproduce_all.py              # Single-command full pipeline reproduction
├── src/
│   ├── preprocessing.py              # Funnel cleaning, March 2020 audit, chronological splits
│   ├── lexicon.py                    # JSON regex compiler, feature extractor, LaTeX exporter
│   ├── audit_lexicon_dev.py          # Strict Dev-only lexicon audit (drops test before matching)
│   ├── modeling.py                   # Matched inner 56/14 tuning, LR & 5-seed RF
│   ├── stats_tests.py                # 1,000-draw paired/page bootstrap + Holm–Bonferroni
│   ├── run_ex4_experiments.py        # Main L0–L4 ladder, v1 vs v2, practical impact
│   ├── run_robustness.py             # Ablations, thresholds, C1→C2 chrono check, Netanyahu exclusion
│   ├── run_exploratory_checks.py     # Exploratory post-hoc L4 vs L3 & shared-budget Top-K (read-only)
│   ├── generate_figures.py           # 5 publication-ready 300 DPI PNG + PDF figures
│   ├── build_coding_html.py          # Offline RTL Hebrew coding UIs (private_coding/)
│   ├── compute_semantic_audit.py     # Anonymized Dev semantic precision aggregator
│   ├── compute_error_taxonomy.py     # Anonymized 50 FP + 50 FN mechanism & fixability aggregator
│   ├── verify_all_numbers.py         # Master numeric, leakage, & .gitignore verifier
│   └── audit_manuscript.py           # Causal-verb, verbatim-quote, & LaTeX integrity audit
├── tests/                            # pytest unit tests (preprocessing, lexicon, stats)
├── outputs/                          # Verified CSV/JSON logs, figures/, tables_tex/, red-team report
├── paper/
│   ├── main.tex                      # Complete Overleaf/XeLaTeX seminar paper
│   ├── references.bib                # 18 verified BibTeX references with DOIs
│   ├── response_to_feedback_memo.tex # Mandatory 1-page response-to-feedback memo
│   └── talk_deck_outline.md          # 10-slide 10:00 talk outline + 3 backup slides
├── requirements.txt                  # Exact pinned Python library versions
└── .gitignore                        # Strictly excludes data/ & outputs/private_coding/
```

---

## Environment & Pinned Dependencies

Tested on **Windows 11 (16 CPUs, 31.36 GB RAM)** with **Python 3.14.0** (see `outputs/environment_info.json`):

```text
pandas==3.1.2
numpy==2.5.5
scikit-learn==1.10.0
scipy==1.18.1
matplotlib==3.11.2
seaborn==0.13.2
statsmodels==0.15.0
pytest==9.2.0
```

Fixed random seeds: global seed **`42`**; Random Forest seeds **`42–46`** (`n_estimators=300`, `min_samples_leaf=3`, `class_weight="balanced"`).

---

## Data Acquisition & Privacy Notice

> **Privacy Guardrail:** The raw dataset (`AllPosts201811_202003.csv`), user comment dumps, and private manual-coding spreadsheets/HTML files (`outputs/private_coding/`) are **never committed** to this repository (enforced by `.gitignore` and verified via `git check-ignore`).

Obtain the original public corpus from [jschler/ILElectionData](https://github.com/jschler/ILElectionData) (Schler et al., 2020, `dataset/posts/AllPosts201811_202003.csv.zip`) using:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python scripts/download_data.py --download
```

Local reference SHA-256 recorded in `outputs/dataset_provenance.json`:  
`ea3015cbf4fe8f34318652911f1aa8868287e9c05b158425116d8b0b36507109` (`13,570` rows, `9,587,483` bytes).

---

## Reproducing All Results

**Single-command reproduction:**

```bash
python scripts/reproduce_all.py
```

**Unit tests & manuscript audits:**

```bash
pytest tests/ -v
python -m src.verify_all_numbers
python -m src.audit_manuscript
```

**Aggregating private manual codings** (requires local coded CSVs under gitignored `outputs/private_coding/`):

```bash
python -m src.compute_semantic_audit
python -m src.compute_error_taxonomy
```

**Compiling `paper/main.tex` on Overleaf:** Upload `paper/main.tex`, `paper/references.bib`, and `outputs/figures/*.pdf` into a `figures/` folder; set compiler to **XeLaTeX** (required for native Hebrew script in Appendix C).

---

## Key Output Artifacts

- `outputs/funnel_audit_log.csv`, `outputs/monthly_data_audit.csv`, `outputs/page_eligibility_audit.csv`
- `outputs/lexicon_dev_audit.csv`, `outputs/lexicon_dev_category_summary.csv`
- `outputs/ex4_baseline_ladder_v2.csv`, `outputs/ex4_v1_vs_v2_comparison.csv`
- `outputs/bootstrap_ci_and_tests_v2.csv`, `outputs/hyperparam_tuning_log.csv`, `outputs/rf_per_seed_log_v2.csv`
- `outputs/confusion_and_practical_impact.csv`, `outputs/ablation_and_robustness.csv`, `outputs/per_page_ap_breakdown.csv`
- `outputs/dev_semantic_audit_summary.csv`, `outputs/error_taxonomy_summary.csv`, `outputs/error_fixability_summary.csv`
- `outputs/figures/fig1_forest_delta_ap.{png,pdf}` through `fig5_val_tuning_curves.{png,pdf}`
- `outputs/verification_report.json` (`ALL_CHECKS_PASSED`), `outputs/red_team_audit_report.md`
- `outputs/exploratory_l4_vs_l3_and_topk.csv` (exploratory post-hoc checks from saved predictions)
- `outputs/NUMBER_TRACEABILITY_REPORT.csv`, `outputs/EXPERIMENT_DECISION_LOG.md`, `outputs/ACADEMIC_AUDIT_REPORT.md`

---

## AI-Use & Evidence-Check Statement (4 Parts)

1. **Tools Used:** Generative AI assistants (Antigravity/Gemini and ChatGPT) alongside Python development in PyCharm/VS Code.
2. **Purpose:** Pipeline refactoring, automated LaTeX table/figure formatting, literature-check assistance, English editing, and interactive guidance during the author's manual Hebrew coding.
3. **Verification Checks:** All numbers are generated programmatically and checked by `src/verify_all_numbers.py` and `pytest`; all 18 BibTeX entries were checked against publisher/proceedings metadata; manuscript prose was audited by `src/audit_manuscript.py` for causal verbs, verbatim quotes, and broken references; all 120 Dev semantic-audit posts and 100 test error posts were coded manually by the author.
4. **What Was Rejected / Did Not Work:** Two Lexicon v2 regex collisions caught on Dev (*party* inflections and *in/to their place*) plus neutral camp labels (*opposition/coalition*) were rejected before modeling; the ungrounded Ex3 *urgency* category was dropped from primary v2; causal wording was stripped during the verb audit; and two pandas 3.1 parsing bugs (microsecond timestamps and `"None"` strings) were caught by assertions/visual inspection and fixed.
