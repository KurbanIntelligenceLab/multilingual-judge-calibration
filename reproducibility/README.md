# Does Calibration Make LLM Code Judges More Consistent Across Languages?

This package reproduces the numerical analyses and three figures from saved judgments. It requires no account, credentials, GPU or model calls. The supplied reports preserve the reference results. The runner works in a temporary copy and writes the three TikZ sources under `paper/acl/figures/`.

## Reproduce the paper

If you received separate software and data ZIPs, extract both into the same empty folder so the two `paper/` trees merge. Run the commands below from the folder containing `paper/`. The tested environment was Python 3.11.9. Install the dependencies in a fresh environment if needed. The analysis runs offline once the packages are installed.

```sh
python -m pip install -r paper/acl/requirements.txt
python -B paper/acl/analysis/reproduce.py
python -B paper/acl/sensitivity/verify.py
```

The first command after installation checks 22 analyses against the included JSON, text and CSV reports and regenerates all three figures. It stops on a discrepancy. The bootstrap routines use the CPU and may take several minutes. Run these commands one at a time to limit memory use. No provider logs are used to replace the final score matrix.

The 22 analyses include the first seven checks below. Run them separately to inspect Studies B and C. The last two commands reproduce the reader comparisons in Section 9 and the exploratory refits in Section 7.3. Run from the extraction root.

~~~sh
python -B paper/acl/analysis/prospective/reproduce.py --check
python -B paper/acl/analysis/prospective/diagnose.py --check
python -B paper/acl/analysis/controlled/check.py --check
python -B paper/acl/analysis/controlled/paired.py --check
python -B paper/acl/analysis/controlled/prompts.py --check
python -B paper/acl/analysis/controlled/diagnostics.py --check
python -B paper/acl/analysis/controlled/transfer_checks.py --check
python -B paper/acl/analysis/ratings/check.py
python -B paper/acl/analysis/controlled/refit.py
~~~

To reproduce Table 7 and the paired comparison in Section 9, run the packaged Python examples. Review the examples first and use only trusted copies. No model calls are needed.

~~~sh
python -B paper/acl/analysis/controlled/behavior.py --test-sources
python -B paper/acl/analysis/controlled/paired.py --check --test-sources
~~~

See [the two exploratory analyses](paper/acl/analysis/controlled/README.md) for expected results and interpretation. The replay compares all 159 requirement outcomes with function presence and checks the 24 library decisions against the supplied ratings. All 57 implemented functions pass their examples. The other 102 are missing. The refit analysis uses only scores, holds out both checkpoints of each test project together and counts switches. After refitting, Conservative CBC makes no changes in either study.

Study B uses 14 linked checkpoints from seven projects. Its 25-task archive fit is separate from the 41-task pilot fit. From 448 satisfaction counts, the replay checks language disagreements, changes from raw decisions, uncertainty by project and single-task deletions. The nine-case fit is a separate control. Section 9 compares decisions with supplied ratings. Their independence could not be verified.

To reproduce the archive decisions and earlier OpenHands controls, run the following commands in a disposable copy. These write `conservative.json` and `openhands.json` in place. The two main verification commands preserve the reference reports.

```sh
python -B paper/acl/analysis/conservative.py
python -B paper/acl/analysis/openhands.py
```

The optional LaTeX source ZIP is separate from the software and data. With that archive, run these commands in the directory containing `main.tex` using LaTeX, BibTeX and TikZ.

```sh
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

If the log still reports a line-number warning, run pdflatex once more before using line references.

## Additional checks

The sensitivity script checks the combined file manifest (`SHA256SUMS.txt`) in the distributed package and verifies 12 analyses in a temporary directory. In the manuscript checkout it compares against the local reports directly. Paths below are relative to `paper/acl/sensitivity/`.

| Section | File | Question |
| --- | --- | --- |
| 3.2, 5.2 | decision_audit.py | Which accepted switches still clear a recomputed one-standard-error margin after each single deletion? Which cases are blocked? |
| 4, 5.1, 5.2 | criteria_audit.py, criteria_counts.csv, criteria_inventory.csv | Which criteria appear verbatim in the archived Python lists? How do scores change after excluding them? |
| 5.1, 7 | logged_inputs.json, exclusion_check.py | How do discrepancies differ between current copies and recorded inputs? How stable are judge gaps under instruction-only localization? |
| 5.2 | gate_sensitivity.py | Compare raw, CBC, two standard errors, common margin, and a fixed switch budget. The last uses the observed batch count. |
| 5.3 | refit_check.py | Refit on 500 random five-fold partitions and separate the three archive labels. |
| 5.1, 5.3 | panel_checks.py, panel_checks.json | Compare scale transformations, inspect all 48 simultaneous interaction intervals and predict each omitted judge-language mean. |
| 6 | repeat_control.py | Compare across-language and same-language disagreement on identical pairs of repeats. |
| 6, Table 4 | transfer/matched_refresh_calibration.py | Compare original and recent training data for the same five task IDs. Hold out the other five pooled tasks. |
| 7 | reachable_switches.py | Use exact arithmetic to enumerate every attainable score under each fitted rule. |
| 7 | archive_transport.py | Exclude all twelve test task IDs and two placeholders, train on 41 archive tasks, and apply the four matching judge columns. |
| 8 | preference/analyze_preference_sensitivity.py | Refit after leaving out one judge at a time, holding out whole prompt groups. |
| 8.1 | offset_agreement.py, offset_agreement.json | Test whether negative offsets predict poor within-language agreement with source preferences, holding out whole prompt groups. |

The counts and input-audit summaries are derived from the original records. Section 5.1 counts 28 task translations with differences in the recorded inputs. The provenance report finds 14 when it compares the current task files instead. Each check covers 385 task translations. These are literal differences in backtick-delimited text, not a semantic translation rating. For the English lists, extraction compares each recorded criterion with string constants assigned to REQUIREMENT_CRITERIA in Python files. A rationale mention is a literal occurrence of the identifier in the saved reason field. It does not establish why a verdict was given.

The package omits the original DevAI workspaces, raw responses and private reader data. Section 7.2 includes the separate synthetic code and example tests. The offline runner verifies the numerical analyses from counts and summaries. It cannot re-extract text matches. With the original tree available, set BENCHMARK_ROOT to the benchmark root and run criteria_audit.py --extract and logged_inputs.py in a disposable copy to regenerate those inputs.

For the separate human rating comparison, see [the counts, agreement rates and sensitivity analysis](paper/acl/analysis/ratings/README.md). All resolved cases in A and B failed. Only C includes both outcomes.

The sensitivity checks are exploratory. Scores, verdicts, switches, pair disagreements and repeated calls have different denominators. No test labels or model calls enter the new gate rules. None of the code analyses measures an improvement against blinded human labels. Table 3 uses a fixed 45-task fit. Table 4 compares two fits on the same five training tasks. The earlier comparison against 45 training tasks is a separate diagnostic.

## Reading the files

Paths in the middle column are relative to `paper/acl/analysis/`. The shared score files are under `paper/analysis/`.

| Paper location | Run or inspect | What to check |
| --- | --- | --- |
| Sections 3 and 4 | `provenance/summarize.py`, `provenance/repeats.py` | Workspace manifest equality, criterion IDs, translation checks, saved verdict counts and partial logs |
| Sections 3.2 and 5, Figure 2, Table 1 | `decisions.py`, `conservative.py` and their JSON reports | Leave-one-task-out fits, deletion bounds, exact ties, judge subsets, pass/fail switches and language-pair disagreements |
| Section 5 | `decisions.py`, `decisions.json` | Reversal bands, threshold and scale checks, reference substitutions and review flags |
| Section 5, Table 2 | `transfer/analyze_baselines.py`, `transfer/baseline_summary.json` | Same 1,000 task draws for all estimators, including two shrinkage rules |
| Section 5 | `robustness.py`, `robustness.json` | Interaction band, omitted scores and task heterogeneity |
| Section 6, Figure 3, Tables 3 and 4 | `transfer/analyze_transfer.py`, `transfer/analyze_interaction_transfer.py`, `conservative.py`, `update.py` | Study A uses the fixed 45-task fit for Table 3 and Figure 3. For Table 4 use the [matched five-task analysis](paper/acl/sensitivity/transfer/matched_refresh_calibration.json) |
| Section 7, bilingual controls | `controls/cohorts.py`, `controls/analyze.py`, `controls/reversals.py` | English and Spanish instructions, matched assisted references, translation conditions and exact rational arithmetic |
| Section 7, eight languages | `openhands.py`, `openhands.json`, `controls/eight_language_scores.csv` | Separate nine-case run (288 decisions) and six pilot checkpoints from three other tasks (192 decisions) |
| Section 7.1, OpenHands diagnostics | prospective/diagnose.py, prospective/diagnostic_inputs.json, prospective/diagnostic_results.json, prospective/DIAGNOSTICS.md | Equal raw scores, identical criterion verdicts, projection, matched-count controls, accuracy bound and sensitivity to panel composition. No independent human labels. |
| Sections 7.1 and 7.2, Table 5 | [Transfer diagnostics and baseline details](paper/acl/analysis/controlled/TRANSFER.md), controlled/transfer_checks.py and controlled/transfer_checks.json | Compare identical votes, project effects, thresholds, offset permutations, matched judge panels and the equal-score safeguard across the studies. |
| Section 7.2, controlled study | controlled/check.py, controlled/inputs.json, controlled/results.json | 24 purpose-built libraries, 768 gates and uncertainty from 17 missing criterion votes. The default replay does not execute example code. |
| Section 7.1, prospective test | prospective/reproduce.py, prospective/counts.json, prospective/summary.json | Seven projects, 448 decisions, disagreement intervals and deletion checks. The second citation-network checkpoint is P07.2. |
| Section 7.3 | controlled/refit.py | Refit on the other six projects or 23 libraries under the same protocol |
| Sections 7.2 and 9 | [Exact Study C prompts](paper/acl/analysis/controlled/PROMPTS.md), controlled/prompts.py and study_c_templates.json | Reconstruct the planned messages in eight languages and check their fingerprints for 5,088 original and 6,144 paired criterion slots before retries. |
| Sections 3.2, 7.1 and 9 | [Decision checks](paper/acl/analysis/controlled/DIAGNOSTICS.md), controlled/diagnostics.py and diagnostics.json | Recalculate the raw tie example, alternative tie handling, fully test-aligned verdicts, calibration-task deletions and threshold sensitivity. |
| Section 9, faulty functions | [Paired study](paper/acl/analysis/controlled/PAIRED.md), controlled/paired.py, paired_inputs.json and paired_results.json | 15 libraries in two versions, 480 matched comparisons and 16 missing votes |
| Section 9, Table 7 | controlled/behavior.py, controlled/inputs.json | Executable tests, constant predictions, agreement by class, function presence and omission of individual libraries |
| Section 9, human ratings | ratings/check.py, ratings/counts.csv | Agreement counts and percentages, including all eight assignments of unresolved checkpoints |
| Section 8 | `preference/audit.py`, `preference/summary.json` | Signed-margin ranking and historical tie audit |
| Section 8, Table 6 | `cross_language.py`, `cross_language.json` | Leave-one-prompt-group-out comparisons, parser sensitivity, shifts, tie handling and labeled judge selection |
| Sections 1 and 7.2, Figure 1 | figures.py, controlled/inputs.json, prospective/counts.json and controlled/transfer_checks.json | GPT-4o on the parking example. Each cutoff equals 25 minus twice the standard error for that language and judge. |
| Figures 2 and 3 | figures.py, decisions.json, conservative.json and transfer/interaction_transfer.json | Score gaps, signed reductions in disagreements, and projections with task bootstrap intervals |

The figure script computes the English and Chinese examples from the votes and the same 25-task fit used in Study C. It writes three editable TikZ figures (overview.tex, archive.tex and transfer.tex), typeset in the text font by the manuscript. All calculations use unrounded quantities. For Figure 2B, each judge contributes 55 × 28 language pairs. For Figure 3, the five rows use the same ten tasks. Rounding the third repeat's upper bound to two decimals would obscure its relation to 0.5. The figure reports three decimals.

The controls, preference, provenance and transfer directories document the input schemas and assumptions. Some individual scripts write reports in place. Run them on a copy if you wish to keep the reference files unchanged. The three control scripts print their reports. The optional extractors in the provenance and preference directories require the original local data and are outside the offline replay.

## Interpreting Conservative CBC

The reports use `cbc` for ordinary CBC and `two_se` for Conservative CBC. The conservative rule retains raw ties and changes a decision only if the corrected score crosses the threshold by more than twice the standard error of the estimated offset. The `one_se`, `protect_ties` and `deletion` variants check the roles of the margin, ties and individual tasks. All variants use the same underlying CBC scores for ranking.

For complete, equally weighted calibration tasks, the script checks that every one-task deletion changes the offset by at most the original standard error and preserves each accepted crossing. A newly calculated margin could still block that switch. The check says nothing about correctness. We designed the safeguards after the pilot and selected the two-standard-error rule after inspecting the archive comparisons. We then froze the rule before generating the seven new implementations.

In Table 4 each of 252 overlapping splits uses five whole tasks for training and the remaining five for testing. Both fits use the same training IDs. One uses the original MetaGPT-labeled scores and the other averages three later calls per cell. Both evaluate the same pooled test scores. Each split contributes 240 decisions and 840 unordered language pairs. The separate 45-task comparison uses a different training set.

### Two additional checks

The original rule keeps raw scores of exactly 25 as failures. In the two Spanish GPT-4o checkpoints of project P04, it passed a score of 12.5 and failed a score of 25. An exploratory change lets scores of 25 pass if they clear the same adjusted margin. It removes this inversion but increases disagreements from 1,342 to 1,345 on the archive, from 240 to 245 in Study B and from 253 to 291 on the original Study C libraries.

The primary paired analysis covers all 480 comparisons. Conservative CBC gives 19 to 23 fewer paired successes than raw scoring when each missing verdict receives the same value under both rules. A separate post hoc analysis uses the 465 comparisons with no missing verdicts. It finds 21 losses and one gain. Among 242 comparisons where all verdicts on both versions matched the tests, 19 lost a success. The adjusted scores in these 19 cases stayed on the wrong side of the threshold after every single calibration-task deletion. The full refitted rule still switched in 16 of those 19 cases under every deletion. The [diagnostic report](paper/acl/analysis/controlled/DIAGNOSTICS.md) distinguishes the two checks.

## Scope of the evidence

* The primary archive has 55 tasks, eight languages, six judge models and three labels. Each task uses the same workspace across all three labels. All resampling keeps the task together. The threshold is strictly greater than 25 on a 0 to 100 scale unless specified otherwise.
* In the archive, DeepSeek, Sonnet, Gemini and Qwen denote DeepSeek-V3.2, Claude Sonnet 4.6, Gemini 3 Flash Preview and Qwen3.5-9B. GPT-4o and GPT-5.4 use their displayed names. Where known, the route strings are in the metadata and preference export code. Provider snapshots for all original calls are unavailable.
* Scores and decisions are separate outcomes. The 1,098 historical criterion records do not establish correctness on these exact workspaces. The nine bilingual cases use assisted references. Only task 39 in that control has a separate reader sheet, completed after a worked example. There are no independent pilot labels. A reduction in disagreement does not establish a gain in accuracy.
* The M-RewardBench ratings were collected for this study. The 2,000-item export contains all 1,500 items in the historical analysis. The main cross-language test retains 1,822 complete items and uses benchmark preference labels. Translated pairs have no new bilingual ground truth. Strict preferences and half-credit ties are different measures.
* Both readers agreed to research use of their ratings and sharing anonymous counts. The package excludes private conversations, reader identities, comments, raw model explanations and code trajectories. It supports score-level recomputation. It cannot recreate historical API responses, translation review or independent human judgments. DevAI was released under MIT. Treat the M-RewardBench AlpacaEval subsets as CC BY-NC 4.0 and observe the original dataset terms. Sources are cited in the paper.

## Research assistance

We used AI assistants for experiment planning, coding, analysis, drafting, editing and figure design. The offline scripts regenerate all three figures from the recorded results.
