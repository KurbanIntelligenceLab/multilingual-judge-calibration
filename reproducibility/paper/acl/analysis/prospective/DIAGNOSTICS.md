# Exploratory transfer diagnostics

These analyses were designed after inspecting the prospective outcomes. They
describe the saved panel and do not estimate human accuracy. They do not
change the prospective protocol or the frozen methods in `reproduce.py`.

## Offline reproduction

From the repository root, using the tested Python 3.11 environment, NumPy and pandas, run

```powershell
python -B paper/acl/analysis/prospective/reproduce.py --check
python -B paper/acl/analysis/prospective/diagnose.py --check
```

The second command compares a complete regenerated report with
`diagnostic_results.json`. To write a separate report, use `--output PATH` with
a path that does not already exist. No network access or private files are
needed for replay.

`diagnostic_inputs.json` contains the 448 criterion bit masks, the 55-task
archive tensor and the seven matched task panels under each archive label.
Bit k records the binary verdict for English criterion k, using the order in
the corresponding rubric. The dimensions of the masks are checkpoint,
language and judge in the order of `counts.json`. The number of set bits
must equal the saved satisfied count. Archive tensors use the six-judge axis
of `counts.json`. The seven matched tasks follow the order of its project
codes. Archive framework labels share code within each task. The four live
judges use columns of the original six-judge fit.

## Interpretation

The score partition counts pairs of languages with equal and unequal raw
scores. The vector comparison requires every criterion verdict to match.
The projection double-centers the four deployed offset columns and the
test mean. This diagnostic uses the test scores and cannot select a scale
prospectively. Gate predictions retain the original frozen six-judge columns.
The four-judge fit is a separate exploratory sensitivity check.

The distance comparison selects the observed number of conservative changes
from eligible non-tie CBC changes, ranked by distance past the threshold.
All choices among tied cutoff values are reported. The uniform-subset
comparison enumerates counts by checkpoint and judge and checks its mean
against the pairwise flip-probability calculation. Its fraction of subsets
with no more conflicts is descriptive, not a significance test. The archive
comparison is conditional on the observed archive switch count.

The prospective panel contains seven selected projects with two linked
checkpoints each. Its language pairs and decisions are dependent. The
archive and new implementations differ in collection, localization and
aggregation. The matching of task IDs does not control these differences.
The shared-label bound assumes one common binary reference per checkpoint.
It gives the largest possible absolute accuracy change and supplies no labels.

## Rebuilding inputs

The extractor requires the original local Study B run directory and archive
score files. Run it with a new output path and compare the result with
`diagnostic_inputs.json`.

```powershell
python -B paper/acl/analysis/prospective/diagnostic_extract.py --run RUN_DIRECTORY --archive TASK_SCORES_CSV --frameworks RUN_SCORES_CSV --out NEW_JSON_PATH
```

The extractor checks receipt and count alignment and exports only verdict
bits and score tensors. It does not copy prompts, traces, source identifiers
or human labels. It cannot independently verify the original model calls.
