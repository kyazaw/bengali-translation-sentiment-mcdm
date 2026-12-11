# Data notes and scope of this release

## Decisions encoded in the code

1. **Label whitespace.** Some manual labels in Politics carry a trailing space (`"Positive "`, `"Neutral "`). They are stripped before any metric is computed.
2. **One missing manual-translation output.** One Politics comment (row 15018, `শুভকামনা।`) has no VADER_Manual or TextBlob_Manual output. The handling depends on the analysis:
   - Per-model accuracy and F1 use every comment for which that model has an output. The transformers and the automatic-translation pipelines are scored on 15,019 comments, and the two manual-translation pipelines on 15,018.
   - Paired comparisons use the 15,018 comments on which all nine models have an output. This covers the McNemar tests, Table 8, and the lexicon consistency and MCDM inputs.
   - Including or excluding this comment does not change any reported value at three decimals.
   - The outputs from Google Translate exist for this comment, so the gap most likely comes from a missing manual English translation for this last Politics row. The values were left blank rather than imputed.
3. **Consistency** is computed within each family and is a secondary stability indicator, not a correctness measure. The reference label is the argmax of the equal-weight mean of the class scores of the 5 transformers or the 4 lexicon pipelines, with ties broken in the order Positive, Negative, Neutral.
4. **MCDM inputs.** These are accuracy and weighted F1 at full precision, execution time (a cost criterion), and consistency rounded to three decimals as reported in Figures 8–9. With these inputs the CRITIC weights in Table 10 are reproduced exactly.
5. **COPRAS without a cost criterion.** In the "no time" sensitivity check there is no cost criterion, so the COPRAS Q reduces to S+.

## Known limitations of what can be regenerated

| Item | Status |
|---|---|
| Tables 3, 6, 7, 8, 10–15; point estimates in Tables 4–5; Figures 3–12; in-text checks | Regenerated exactly from the released data (`tests/verify_against_paper.py`). |
| Bootstrap CI bounds in Tables 4–5 | The script uses 1,000 resamples with seed 42 (NumPy `default_rng`). The original random-number stream is not recorded, so bounds can differ from the printed ones by up to about 0.003 (Monte Carlo error). Point estimates are identical. |
| Table 9 | The original selection drew two comments per group at random (seed 42) and then excluded comments with profanity, insults or sexual references after **manual** screening. The script writes the full candidate pools and the unscreened seed-42 draw. Table 9 itself is rebuilt from the published row indices (`data/inputs/table09_selected_rows.csv`). The first group's draw is identical to the published one. |
| Figure 2 (Cohen's kappa between annotators) | Not reproducible from this release, because annotator-level labels are not included. Only the final (validated) label is released. |
| Fine-tuning of the transformers | Training scripts, train/validation splits, hyper-parameter logs and checkpoints are not part of this release. The released model outputs are the predictions used in the paper. |
| Translation and lexicon scoring | The English texts (manual and Google Translate) and the VADER/TextBlob scoring scripts are not part of this release. The released lexicon outputs are those used in the paper. |
| Execution times | Provided as recorded values (`data/inputs/execution_times.csv`). The timing code and hardware log are not included. |

## Duplicates

Within categories, 9,064 rows repeat a comment text that appears earlier in the same category. These rows involve 9,737 rows in total; short expressions such as `আলহামদুলিল্লাহ।` occur many times. Duplicates were not removed in the paper's analyses. `results/tables/note_duplicates_within_category.csv` gives the counts per category.
