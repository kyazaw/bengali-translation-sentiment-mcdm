# How Translation Quality Alters Sentiment Analysis of Bengali Text: A Multi-Criteria Evaluation — code and data

This repository holds the data and analysis code for the article

> Karmaker, C. L., Aziz, R. A., Thowai, K. Z., & Nath, N. *How Translation Quality Alters Sentiment Analysis of Bengali Text: A Multi-Criteria Evaluation.* (under review)

The data are 15,019 Bengali Facebook comments in five rumour categories, each with a manual sentiment label. Each comment also has the outputs of nine sentiment models:
- five fine-tuned transformers (BanglaBERT_BUET_NLP, BanglaBERT_Sagor, BanglaBERT_Kowsher, mBERT, XLM-R);
- four lexicon pipelines: VADER and TextBlob, each applied after manual and after Google Translate translation.

The code regenerates every table and figure in the paper that is computed from these outputs: metrics, bootstrap confidence intervals, McNemar and Friedman/Nemenyi tests, the translation-effect analysis, consistency, CRITIC–TOPSIS, CRITIC–COPRAS and the sensitivity analysis.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/run_all.py                # about 15 seconds
python tests/verify_against_paper.py # compares the outputs with the manuscript
```

Outputs are written to `results/tables/` (CSV) and `results/figures/` (PDF).

## Repository layout

```
data/
  raw/combined_comments.csv        15,019 comments, manual labels, outputs of 9 models
  inputs/execution_times.csv       execution time per comment (s), by model and category
  inputs/fine_tuning_summary.csv   overall results and training time of the fine-tuned transformers
  inputs/table09_selected_rows.csv rows shown in Table 9
src/
  common.py                        loading, model names, helpers
  mcdm.py                          CRITIC, TOPSIS, COPRAS
  01_dataset.py … 09_extra_checks.py
  run_all.py                       runs 01–09 in order
tests/verify_against_paper.py      checks regenerated values against the manuscript
results/                           generated tables and figures (also committed for convenience)
```

## Paper item → script → output

| Paper item | Script | Output in `results/` |
|---|---|---|
| Table 3 (dataset composition) | `01_dataset.py` | `tables/table03_dataset_composition.csv` |
| Figure 2 (Cohen's kappa) | `08_figures.py` | `data/inputs/cohen_kappa.csv` → `figures/figure02_cohen_kappa.pdf` |
| Figures 3–4 (label distributions) | `08_figures.py` | `figures/figure03_*.pdf`, `figure04_*.pdf` (+ CSV) |
| Figures 5–6 (accuracy, weighted F1) | `02_metrics.py`, `08_figures.py` | `tables/metrics_accuracy_f1_with_ci.csv`, `figures/figure05_*`, `figure06_*` |
| Figure 7 (execution time) | `08_figures.py` | `figures/figure07_execution_time.pdf` |
| Figures 8–9 (consistency) | `03_consistency.py`, `08_figures.py` | `tables/consistency.csv`, `figures/figure08_*`, `figure09_*` |
| Figure 10 (consistency vs accuracy), ρ = 0.91 / −0.80 | `08_figures.py`, `09_extra_checks.py` | `figures/figure10_*`, `tables/check_consistency_vs_accuracy.csv` |
| BanglaBERT_Sagor checks (Section 4) | `09_extra_checks.py` | `tables/check_sagor.csv` |
| Tables 4–5 (bootstrap CIs) | `02_metrics.py` | `tables/metrics_accuracy_f1_with_ci.csv` |
| Table 6 (McNemar, Holm) | `04_statistics.py` | `tables/table06_mcnemar.csv` |
| Table 7 (Friedman, Nemenyi, Kendall's W) | `04_statistics.py` | `tables/table07_friedman_nemenyi.csv` |
| Table 8 (manual vs Google translation) | `05_translation_effect.py` | `tables/table08_translation_effect.csv` |
| Table 9 (examples) | `05_translation_effect.py` | `tables/table09_examples.csv`, `table09_candidate_pools.csv`, `table09_seed42_draw_unscreened.csv` |
| Table 10 (CRITIC weights) | `06_mcdm.py` | `tables/table10_critic_weights.csv` |
| Tables 11–12 (TOPSIS) | `06_mcdm.py` | `tables/table11_topsis_all_categories.csv`, `table12_topsis_ranks.csv` |
| Tables 13–14 (COPRAS) | `06_mcdm.py` | `tables/table13_copras_all_categories.csv`, `table14_copras_ranks.csv` |
| Figures 11–12, Table 15 (sensitivity) | `07_sensitivity.py`, `08_figures.py` | `figures/figure11_*`, `figure12_*`, `tables/sensitivity_all_schemes.csv`, `table15_first_ranked.csv`, `sensitivity_summary_counts.csv` |
| Duplicate counts (data note) | `01_dataset.py` | `tables/note_duplicates_within_category.csv` |

Figure 1 is the method flowchart. Figure 2 is drawn from the Cohen's kappa values in `data/inputs/cohen_kappa.csv` (computed by the authors from the three annotators' labels, which are not part of this release). Figures 2–12 use the plotting code of the authors' visualization notebook (same chart types, colours and labels); only the input differs, because every number is read from the generated tables instead of being typed in. The Figure 10 file is also written as a PNG, as used in the manuscript.

## Methods in brief

- **Metrics:** accuracy and support-weighted F1 against the manual labels. CIs are 95% percentile bootstrap intervals (1,000 resamples of comments, seed 42).
- **Statistical tests:**
  - exact McNemar tests on paired correctness, with Holm adjustment over the ten comparisons within each scope (all comments, or one category);
  - Friedman tests over the five categories (blocks), with Nemenyi post-hoc tests and Kendall's W.
- **Consistency:** the agreement of a model with the argmax of the equal-weight mean class scores of its own family. Ties are broken in the order Positive, Negative, Neutral. A leave-one-out variant is also reported.
- **MCDM:** one decision matrix per family × category, with criteria accuracy, weighted F1, execution time (cost) and consistency.
  - CRITIC: min-max normalisation, population SD, Pearson correlation.
  - TOPSIS: vector normalisation.
  - COPRAS: sum normalisation.
- **Sensitivity:** equal weights; 0.7 on accuracy, F1 or time (0.1 on the other criteria); CRITIC without consistency; and a check without execution time.

See `DATA_NOTES.md` for the handling of the one comment without manual-translation lexicon output, the duplicates, and what cannot be regenerated from this release.

## Licence and citation

The code is under the MIT licence (`LICENSE`); the data and results are under CC BY 4.0 (`LICENSE-DATA.md`). Please cite the article and the archived release (`CITATION.cff`).

Contact: Ridwan Al Aziz (corresponding author), ridwanalaziz@ipe.buet.ac.bd
