# Calibration transfer and decision consistency

The 55-task archive and staged pilot informed the choice of the two-standard-error margin. The archive comparisons are development evidence. The seven OpenHands projects (Study B) and 24 constructed libraries (Study C) use the frozen 25-task archive fit. They share four deployed judges and eight instruction languages. The new diagnostics below are exploratory. Neither constructed completion nor model agreement supplies independent human labels.

Run the commands in [the controlled study guide](README.md). The numerical reports are [Study C outcomes](results.json), [transfer checks](transfer_checks.json) and [OpenHands diagnostics](../prospective/diagnostic_results.json). Each study compares language pairs within a fixed workspace and judge. Each changed decision participates in seven pairs. Projects, not these dependent pairs, are resampled.

## Reading Table 5

Each column covers one panel. The first row gives the number of language pairs compared within the same case and judge. The archive uses leave-one-task-out fits on the other 54 tasks. OpenHands and the libraries use the same fixed 25-task fit. The lower rows compare Conservative CBC with raw decisions. Subtract resolved conflicts from the raw count and add new conflicts to obtain 1,342 on the archive, 240 on OpenHands and 253 on the libraries.

Equal scores can result from different verdicts on individual requirements. In the archive, Conservative CBC created 41 conflicts among 3,359 pairs with equal raw scores. On OpenHands it created 102 among 1,341 such pairs. In 100 of those 102, verdicts matched on every requirement. The “Same verdicts” row counts this subset of new conflicts. It applies only to the two panels with fixed English criteria because the archive used localized requirements.

Of 2,688 library pairs, 2,321 to 2,339 have identical criterion vectors. Of 190 new conflicts, 173 to 174 occur on these vectors. This large share also reflects how often judges gave identical verdicts. The lower and upper endpoints use all feasible completions of missing votes and need not coincide for different statistics. In the worked example, the first case in the anonymous input, GPT-4o (2024-08-06) credited the same two of six requirements in each language. The score 33.333 minus the English offset 12.578 gives 20.755, below the conservative boundary of 21.242. In Chinese, the same raw score falls to 24.429, above the reversal cutoff of 20.264. Conservative CBC retains the pass. Only English switched to failure. Figure 1 displays these two decisions using unrounded inputs. Seven conflicts resulted from one switch. The switch agreed with the executable outcome on the parking library and contradicted it on the café library. See the [paired examples and the check for missing functions](README.md).

| Deployed judge | Library switches | Raw conflicts | Conservative conflicts |
|---|---:|---:|---:|
| Claude Sonnet 4.6 | 0 | 0 | 0 |
| GPT-4o (2024-08-06) | 21 | 61 | 174 |
| GPT-5.4 | 7 | 15 | 58 |
| Gemini 3 Flash Preview | 3 | 0 | 21 |

Refitting on the same 25 archive tasks with only the four deployed judges gives 295 conflicts on the libraries. The original analysis retains four columns of the six-judge fit. Only the projection diagnostic double-centers these columns again. The projection ranges from −0.05562 to 0.02036 across missing-vote assignments. These extrema describe possible completions. It concerns the average interaction under full CBC. It gives no guarantee about threshold decisions.

## Sensitivity to the threshold and language assignment

| Threshold | OpenHands raw | Conservative | Libraries raw | Conservative | Paired increase on libraries |
|---|---:|---:|---:|---:|---:|
| 10 | 60 | 171 | 15 | 186 | 171 |
| 25 | 146 | 240 | 76 | 253 | 177 |
| 50 | 0 | 14 | 82–101 | 142–161 | 55–60 |

The primary threshold is 25. The last column compares methods under the same vote assignments. Subtracting arbitrary endpoints would combine incompatible completions.

We also reassigned all eight language rows, keeping every offset and standard error together and using one permutation across judges, projects and folds. These descriptive checks ask whether a different mapping of the same rows could suffice. They do not test exchangeability or select a mapping for deployment.

| Panel | Pairs | Raw | Original mapping | Minimum to maximum | Mappings at least as consistent as original, of 40,320 |
|---|---:|---:|---:|---:|---:|
| Development archive | 9,240 | 1,503 | 1,342 | 1,334–1,794 | 4 |
| OpenHands | 1,568 | 146 | 240 | 207–247 | 30,024 |
| Libraries, complete pairs | 2,607 | 74 | 250 | 213–270 | 33,480 |

The library minimum of 213 on complete pairs alone exceeds the full raw count of 76. Adding pairs with missing votes cannot rescue any permutation. Smaller adjustments or recent training data are separate questions.

The equal-score safeguard keeps raw decisions for the entire group when a proposed correction would split identical raw scores for the same judge and workspace. It retains 46 of 73 archive switches with 1,345 conflicts and blocks all 22 OpenHands and 31 library switches. It requires multilingual scores jointly and was designed after observing the outcomes. It differs from protecting an exact tie at the threshold.

## Interpreting accuracy and transfer

With one binary reference per workspace, opposite switches cancel in the difference in correct counts. Sum the absolute within-workspace changes in pass counts and divide by the number of decisions. The resulting upper bounds on absolute accuracy change are 16/448 on OpenHands and 25/768 on libraries. Only 17 libraries contribute a nonzero pass-count change. The bounds alone do not determine the direction. Section 9 evaluates the changes using the available evidence. The [reference comparison](../ratings/README.md) reports the unresolved labels. The [behavioral replay](README.md) checks measured examples separately and reports constant controls and class-specific agreement.

The controlled library set contains 3, 7, 7, 4 and 3 cases in the construction bands [0,15], (15,25], (25,40], (40,70] and (70,100] percent. Functional examples check the intended subsets. They do not guarantee a particular balance of human outcomes. Omitting any one library leaves an increase of 5.82 to 6.91 percentage points. A future comparison could train on matched projects under joint localization, translated instructions alone and repeated English instructions while holding test inputs, judge versions, evidence access and pooling fixed. The present data cannot isolate these factors.

## Baseline and missing-panel details for Section 5.3

Both shrinkage methods in [the baseline analysis](../transfer/analyze_baselines.py) multiply a nonzero fitted interaction B by max(0, 1 − V/‖B‖²), using the squared Frobenius norm. A zero interaction remains zero. Let w be task draw counts, W their sum, m the number of distinct sampled tasks and R the sum of squared Frobenius deviations of task interactions from B weighted by w. Empirical Bayes uses V = R/[W(n_eff − 1)] with n_eff = W²/Σw². Crossed random effects use V = R/[W(m − 1)]. Neither estimates task-specific slopes.

Over 1,000 random masks per fraction, masking 5% or 10% of the scores and centering observed means shifts the fitted interaction by 0.45 or 0.65 points RMS. Weighting 10% removal by exp(−score/20) gives 0.47. Hiding each complete judge-language cell in turn and predicting its mean with additive effects gives 7.60 points RMS error, a different quantity. See [panel checks](../../sensitivity/panel_checks.json) and [archive transfer](../../sensitivity/archive_transport.json).

## Additional preference checks

The external preference comparison uses a different task from the code gates. Identical texts received different ratings in 35 of 270 groups. On the 952 items without fallback digit parsing or identical candidates, agreement was 64.04% raw, 63.53% for CBC and 66.57% for cell centering. Selecting judges by language or globally used training labels, averaging tied winners. The held-out values were 72.30% and 71.48% respectively. See [cross-language results](../cross_language.json).

## Additional development and pilot checks

* In Section 5.2, checking all single deletions while protecting ties gives 133 switches and 1,378 conflicts. A margin of one standard error gives 99 and 1,354. Twice the median standard error across cells gives 82 and 1,337. In the threshold checks at 10 and 50 the raw counts are 1,670 and 765, CBC gives 1,494 and 601, and Conservative CBC gives 1,382 and 606. The arcsine transformation uses the square root of the proportion. The logit clips at 0.0001 and 0.9999. Both checks invert the transformed scale before thresholding.
* Over 500 overlapping random five-fold partitions with refitting, both rules reduce disagreement by 1.64 percentage points on average, with 152.4 switches for CBC and 70.6 for Conservative CBC. These are repeated splits of one archive.
* Of 1,095 Qwen3.5-9B responses per language, 413 in Spanish and 356 in Swahili have a single valid tag and no failed step. Empty outputs count as unsatisfied in the archive.
* Study A requested temperature zero and top-p 0.9. Seeds were local only. Saved verdicts reproduce the final scores. The 1,120 log entries cover 1,000 of 1,440 requested scores. Of these 1,000, 29 have conflicting logged values and five lack a match to the final score. Treating the missing Hindi Qwen3.5-9B verdict as satisfied leaves pooled disagreement unchanged.
* In the bilingual control, 175 of 216 decisions match assisted reference sheets. On task 39 the reversal recurs with the English and both Spanish rubrics. Of 12 later task-by-rubric comparisons, one reverses, with the alternate Spanish criteria. The Spanish rubrics lack independent bilingual adjudication. The nine-case eight-language run had 41 raw conflicts and 38 under CBC.
* In the six-checkpoint pilot, the nine-case fit gave 11 CBC switches, including nine promotions from exactly 25. Conflicts rose from 29 to 74 of 672. Conservative CBC made no switches. Its margin left at most 0.73 points for an upward shift and no room for a downward shift. The pilot used rubrics of 5, 7 or 8 criteria, so the highest score strictly below 25 was 20 (one of five). In the broader archive grid of 3 through 9 and 14 criteria, the highest such score was 200/9 (22.22). Neither grid allows a conservative switch with the nine-case fit. The separate six-judge fit on 41 archive tasks excludes the 12 OpenHands tasks and two placeholders. Using the four deployed judges, Conservative CBC changed seven decisions and gave 74 conflicts. CBC changed 23 decisions and gave 116 conflicts.
* In Study B, among 39 CBC switches away from exact ties, a uniform subset of 22 gives 243.3 expected conflicts. Keeping the 22 farthest beyond the threshold yields 234–238 across six ways of breaking the cutoff tie. These checks condition on the observed number of changes. See the [OpenHands diagnostics](../prospective/DIAGNOSTICS.md).
