# Fixed evidence follow-up analyses

Run `python analyze.py`, `python cohorts.py` and `python reversals.py` from
this directory with Python 3.10 or newer. All scripts use the standard
library. Scores are 100 times the unweighted fraction of satisfied criteria.
The gate passes strictly above 25. Corrected scores are not clipped.

## Fixed English criteria

`scores.csv` contains 120 earlier and 96 fresh judgments. Each cohort uses
four judges, two instruction languages and three repeats per artifact.
`references.csv` contains the reference counts. The five earlier artifacts
are tasks 39, 21, 30, 54 and 44. Task 39 uses the pinned upstream OpenHands
workspace and trajectory. The other four were generated using OpenHands
SDK 1.63.1 with GPT-4o-2024-08-06 as the requested developer model. The four
fresh artifacts are tasks 02, 13, 22 and 50, generated separately with the
same requested developer model and SDK. They were selected using historical
labels and fixed iteration budgets to obtain partial work. All four were
retained. The earlier sample was selected for feasibility and gate coverage.

For the earlier cohort, fit on the other four artifacts. For the fresh cohort,
fit on all five earlier artifacts. Average repeats within each cell, weight
artifacts equally, and double center the language by judge grid. The scripts
use exact fractions for these fits. The fresh archive sensitivity uses a
separately fitted 44-task panel with eight languages and six judges. Its
excluded task IDs are 02, 04, 13, 21, 22, 30, 39, 44, 50, 52 and 54. Tasks
04 and 52 were placeholder-only cases. The 44-task fit has 2,112 score cells.
The saved archive offsets in `offsets.csv` are rounded to the precision of
the archived CSV. `cohorts.py` reports gate and score results for all four
judges. Repeats share artifacts and are not independent tasks.

Earlier references were AI assisted. Matching human labels were reported for
some cases, but separate sheets are unavailable. For task 39, one supplied
sheet scored 5/7 and matched the AI assisted sheet. Its rater had seen a worked
example. `task39.csv` contains 24 judgments and the archived full-panel fit
excluding task 39, from `task39_artifact_check/human_label_comparison`.
That calculation gives raw MAE 15.48 and corrected MAE 21.71. The five-task
analysis uses a different fit and gives 15.48 and 15.80 for that case.
Fresh references were AI assisted and frozen before judging. Independent
human verification is unavailable. The results do not estimate population
accuracy.

## Eight instruction languages

`eight_language_scores.csv` records one evaluation per case, instruction
language and judge. The columns give the panel, DevAI task ID, case ID,
language, judge and counts of satisfied and total criteria. The four judges
are GPT-4o (2024-08-06), GPT-5.4, Claude Sonnet 4.6 and Gemini 3 Flash
Preview. Within a case the English query, English requirements, workspace
and trace stay fixed. Evidence retrieval runs separately in each language.

* `nine` reuses the nine cases above in a new run, with one call per cell
  instead of three repeats. Its 288 decisions are separate from the earlier
  216 English and Spanish decisions. Each test case uses the other eight to
  estimate the offset and standard error. The assisted references enter
  only when measuring agreement.
* `pilot` contains tasks 05 (CartPole), 23 (wine prediction) and 48 (stock
  trading). Each has two successive OpenHands checkpoints, A and B, created
  under incremental work orders with a budget of eight iterations per stage
  and GPT-4o-2024-08-06 as the requested developer model. Both checkpoints
  use the full task rubric. All 192 decisions use the same fit on the nine
  other cases. The six checkpoints represent three tasks. No independent
  human references are available for these checkpoints.

Run `python -B ../openhands.py` from this directory with the dependencies in
`../../requirements.txt` installed. It reconstructs scores and decisions
from the counts, checks that calibration and pilot tasks are disjoint, and
refits after each possible single omission. The resulting `../openhands.json`
includes the individual pilot switches, their sensitivity to omissions,
and separate summaries for all three experiments. The extracts omit code,
trajectories, response text and raw logs.

## Translation sensitivity

`rubric_scores.csv` contains 144 judgments from four fresh artifacts, two
judges, three repeats, two instruction languages and three fixed criterion
sources. Each source is held fixed when instruction language changes.
The sources are original English, archived Spanish and separately prepared
Spanish. The last source was prepared and checked with AI assistance. The
archived Spanish source follows a protocol specifying GPT-4o. Neither Spanish source has
independent bilingual human validation.

The 48 English-criteria factorial arms use the same artifacts and conditions
as a subset of the 96 main fresh judgments. The run directories contain
separate receipts. `overlap.csv` records comparisons of the saved criterion
verdict vectors and request digests. For English criteria, 36 of 48 verdict
vectors match and none of the 48 full request-digest sequences match. The
660 matching individual request digests out of 972 reflect shared prompt
content across runs. Treat the factorial as repeated evaluation of the same
artifacts, with separate receipts. Do not add it to the main cohort as
independent evidence. The translation analysis reports mean absolute changes
in the GPT-4o minus GPT-5.4 score gap between instruction languages, after
averaging repeats in each task and criterion source. The 12 blocks share four
artifacts. Gate summaries use the frozen AI-assisted references. All three changes
in the 96-judgment archive-transfer check and all eight in the 144-judgment
rubric check are from FOH-B (task 13). They depend on a single reference
gate. The same-protocol fits changed no decisions across the 216 main
judgments. Their difference in gate accuracy must therefore be zero for
any assignment of fixed reference gates.

## Raw order reversals

`reversals.py` averages three repeats before comparing judges. A strict
reversal requires opposite nonzero signs for the English and Spanish
instruction gaps. The four-judge earlier cohort has one reversal in 30
task-pair comparisons, on task 39. The fresh cohort has none in 24
comparisons. Task 39 also has a separate factorial with one reversal per
criterion source. Its English condition uses contemporaneous calls and differs
from the earlier four-judge sample.

The archived task 39 runner `task39_translation/run_factorial.py` checks the
pinned workspace and 34-step trajectory. Its derived specification retains the
English query and changes only criterion text across sources. The instruction
language changes the Locate, Retrieve and Judge prompts. The efficient
workflow excludes the direct query field from prompts, although raw
trajectories can contain query text. Evidence selection and summaries are
generated again and can change. The alternative Spanish criteria were
produced by Claude Sonnet 4.6. Three of seven Spanish criteria have identical
text across sources. There was no independent bilingual human validation.

For the earlier and fresh fixed English cohorts, the source runner
`openhands_gate25_packets/run_gate25.py` verifies input manifests and uses
English specifications in both instruction arms. The fresh runner
`near_gate25_followup/run.py` invokes the same judge runner on its own
frozen inputs. The translation control
`near_gate25_followup/translation_review/control/run_control.py` checks
that only criterion strings change across sources and checks the fixed
English query. Locate, Retrieve and Judge can generate different evidence
across calls.

## Provenance

The extracts come from the saved `openhands_gate25_packets`,
`task39_artifact_check`, `task39_translation` and
`near_gate25_followup` analyses. They omit workspace files, trajectories,
criterion text and reviewer identities. They allow recomputation of the
reported metrics. The original inputs are needed to audit criterion meaning
and evidence selection.
