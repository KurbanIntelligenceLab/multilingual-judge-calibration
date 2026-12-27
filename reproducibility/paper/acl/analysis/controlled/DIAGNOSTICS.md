# Supplementary diagnostics

These are post hoc checks of tie handling, complete and incomplete judgments, calibration-task deletion, the threshold range, and judge omission. They use the frozen 25-task calibration archive and the four scoring judges used for the Study B and C evaluation panels. The separate 55-task archive analysis fits each leave-one-task-out panel on its other 54 tasks. These checks do not add new model calls or independent trials. The counts describe this dataset and should not be read as general accuracy estimates.

## Reproduction

Run from this directory with Python 3.10 or newer.

```sh
python -B diagnostics.py --check
```

The check recomputes the diagnostics and compares them with `diagnostics.json`. Inputs are read directly from the extracted release tree. These include `../prospective/counts.json`, `../prospective/diagnostic_inputs.json`, `inputs.json`, `paired_inputs.json`, `paired_results.json`, and `../../../analysis/task_level_scores.csv`. The script uses only the Python standard library. It does not make network or provider calls, execute the example programs, or read private reviewer material.

To write a fresh result file, choose a path that does not already exist.

```sh
python -B diagnostics.py --output diagnostics-rebuilt.json
```

The script refuses to overwrite an existing file. Its assertions check the main archived counts, the released paired-result bounds, the observed inversion, and the sensitivity results.

## Tie behavior and observed inversion

The gate uses a strict score threshold of 25 percent. A raw score equal to 25 therefore fails. The frozen Conservative CBC rule also leaves a raw tie as a failure. A post hoc alternative promotes a raw tie only when its adjusted score is greater than 25 plus two fitted standard errors. All other decisions are unchanged.

The Spanish GPT-4o checkpoints P04.1 and P04.2 show why the tie rule matters. P04.1 received credit for 1 of 8 criteria, or 12.5 percent. Its corrected score was 31.58, above the 27.39 promotion cutoff, so Conservative CBC passed it. P04.2 received credit for 2 of 8 criteria, or 25 percent. Its criteria include those credited for P04.1, but the raw score is exactly tied with the gate. The frozen rule therefore leaves it failed even though its corrected score is 44.08. The alternative tie rule passes P04.2 and removes this observed inversion.

The alternative changes more decisions and creates more disagreements across languages than the frozen rule on each panel below. The conflict counts are descriptive and do not measure correctness.

| Panel | Raw conflicts | Conservative CBC conflicts | Tie alternative conflicts | Conservative switches from raw | Tie-alternative switches from raw |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archive leave-one-task-out | 1,503 | 1,342 | 1,345 | 73 | 80 |
| Study B | 146 | 240 | 245 | 22 | 29 |
| Original Study C | 76 | 253 | 291 | 31 | 43 |

A conflict is an unordered pair of languages in which the same judge reaches different decisions on the same case. The archive row uses 55 held-out tasks and six judges. Study B uses 14 cases and four scoring judges. Original Study C uses 24 cases and four scoring judges. Original Study C contains 17 missing criterion votes across 768 decisions, which allow 131,072 binary completions. The script enumerates every attainable per-case count combination, which covers those completions for these count-based metrics. The reported original Study C conflict and switch ranges are exact under those completions. For example, the Conservative CBC and tie-alternative counts are fixed at 253 and 291 conflicts, while the CBC conflict count ranges from 477 to 489.

## Paired Study C follow-up

One comparison pairs the passing and failing implementation of the same library family, language, and judge. The follow-up contains 15 library families and 480 comparisons, or 960 individual decisions. A success means the passing implementation passes and the failing implementation fails. All methods use the same 25-task calibration fit. Missing criterion votes are completed in every possible way within each comparison, with the same completion used across rules. The bounds below are sums of the per-comparison extrema. They are not formed by subtracting unrelated endpoints.

| Result | Raw | CBC | Conservative CBC |
| --- | ---: | ---: | ---: |
| Paired successes across all completions | 275–283 | 230–234 | 255–261 |
| Complete-comparison successes | 274 | 229 | 254 |
| Complete-comparison losses versus raw | 0 | 53 | 21 |
| Complete-comparison gains versus raw | 0 | 8 | 1 |

Fifteen comparisons contain at least one missing criterion vote, leaving 465 complete comparisons. In 242 of these, the judge matched every criterion outcome on both implementations. Of the 21 complete-comparison losses under Conservative CBC, 19 also had every criterion vote correct. Six of those 19 became false passes and 13 became false failures. They span nine library families. GPT-4o accounts for 11, GPT-5.4 for six and Gemini 3 Flash Preview for two. We count only observed verdicts in this breakdown.

For each of those 19 cases, the signed distance from the threshold remained greater than one refitted standard error in the same wrong direction in all 25 one-task calibration deletions. In 16 cases, it remained greater than two refitted standard errors, so the full Conservative CBC decision also held after every deletion. Each deletion refits the offset and standard error using the other 24 calibration tasks. The same 15 evaluation libraries remain in the test throughout.

Omitting one judge only from scoring leaves 360 comparisons and keeps the frozen fit unchanged. The endpoint is the Conservative CBC change in paired success relative to raw.

| Scoring judge omitted | Change from raw |
| --- | ---: |
| Claude Sonnet 4.6 | −23 to −19 |
| GPT-4o (2024-08-06) | −7 |
| GPT-5.4 | −17 to −13 |
| Gemini 3 Flash Preview | −22 to −18 |

Leaving out one language at a time also leaves fewer paired successes under Conservative CBC in all eight subsets of 420 comparisons. The report gives the bounds for each language under `scoring_only_omit_one_language`. These scoring subsets overlap.

Across all 480 comparisons the original rule loses 21 to 24 raw successes and gains one or two, depending on the missing votes. The net loss of 19 to 23 comes from comparing the rules under matched assignments. Allowing raw ties to pass when the adjusted score clears the same margin still gives 18 to 22 fewer paired successes than raw scoring.

## Threshold sensitivity

The same 480 comparisons were reevaluated at every whole-percentage threshold that preserves all 15 reference pairs. The largest failing reference is 25 percent and the smallest passing reference is 2/7, so those thresholds are 25, 26, 27, and 28 percent. The calibration fit, cases, and reference outcomes stay fixed. Each row therefore describes a narrow, conditional sensitivity check.

| Threshold | Raw successes | CBC successes | Conservative CBC successes | Conservative change from raw | Losses where completed votes match outcomes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | 275–283 | 230–234 | 255–261 | −23 to −19 | 19–20 |
| 26% | 275–283 | 235–239 | 252–258 | −26 to −22 | 23–24 |
| 27% | 275–283 | 224–228 | 239–244 | −40 to −35 | 40–42 |
| 28% | 275–283 | 210–214 | 238–243 | −41 to −36 | 41–43 |

The comparison uses the same 480 paired cases at every threshold. It does not provide independent confirmation. The final column counts Conservative CBC losses under completions where all criterion votes match the executable outcomes. It includes some completions of originally missing votes, so it is not restricted to the 465 observed complete comparisons.
