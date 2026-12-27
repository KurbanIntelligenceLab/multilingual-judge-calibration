# Prospective validation

This offline analysis evaluates the fixed archive-trained gate rules on 14
checkpoints from seven projects. Each checkpoint has eight instruction languages
and four judges. A decision uses the proportion of satisfied English criteria.
The checkpoints are paired by project. The artifacts contain no human labels,
source code, prompts, provider responses, account details or traces.

## Reproduce

From the repository root, with Python, NumPy and pandas installed, run

```powershell
python -B paper/acl/analysis/prospective/reproduce.py --check
```

The script uses `../conservative.py` for the decision rules and compares the
entire recomputed report with `summary.json`. To write a new report, pass
`--output PATH` with a path that does not exist. The default refuses to
overwrite an existing report.

`counts.json` contains anonymous satisfaction counts and denominators for all
448 decisions. It also contains the 25-project archive calibration tensor,
the separate nine-project instruction-only calibration tensor and axis names.
The archive fit is centered over all six judges before selecting the four
evaluated columns. The matched fit uses the four-judge panel directly. Both
calibration sets exclude the seven evaluation projects.

## Interpretation

The strict gate passes scores above 25. Conservative CBC preserves raw ties
and requires a crossing by more than twice the fitted standard error. For
each calibration deletion, all 22 conservative switches remain across the
threshold by more than one original standard error and more than one
recomputed standard error. Only 20 clear twice the recomputed standard
error after every deletion. The deletion summary reports these totals.
For each of the 46 ordinary CBC switches it also records the number of
deletions that preserve the crossing and the number that meet the full
refitted conservative rule.

Language disagreement counts unordered pairs within each checkpoint and judge.
The intervals use 10,000 paired project-block bootstrap draws with seed
20261224 and fixed calibration. They describe this selected seven-project
sample. The sign of reduction is raw disagreement minus adjusted disagreement.
The maximum absolute accuracy change assumes a single shared binary reference
per checkpoint. It is a bound and requires no human labels.

## Design and collection

We inspected possible score increments and alternative fits during planning.
The rule, eligible tasks, offsets and evaluation order were recorded locally
before the corrected run. There was no external preregistration. The initial
development batch included an unrelated trading instruction on every second
turn. After inspecting file inventories and completion status, we discarded
both stages for all seven tasks before live judging and restarted all seven
with only that sentence removed. All subsequent checkpoints were retained.

We used OpenHands SDK 1.63.1 with GPT-4o (2024-08-06), at most eight
iterations per stage, in offline workspaces without benchmark downloads.
The tasks covered image classification, image generation, mushroom
classification, lane detection, tracking, summarization and citation
networks. We requested successive partial implementations near the
threshold. Two projects retained identical files across stages. Their
traces differed. One produced only an empty file. Three stages reached the
iteration limit. We assessed the full English requirements at each stage.

The same four judges used all eight instruction languages once per checkpoint.
We requested temperature zero and top-p 0.9 for locating files, retrieving
trace evidence and deciding each criterion. The 3,136 criterion judgments
used 9,408 model requests. Counts reproduce the assessment outcomes without
reconstructing provider responses. The archive calibration excludes all
OpenHands study tasks, the ten repeat-study tasks and two placeholder tasks,
with overlapping exclusions counted once. It relies on joint localization.
The nine-task control uses instruction-only localization.

## Source extraction

The compact counts are sufficient for the public replay. If the original local
run and research inputs are available, `extract.py` can independently rebuild
them with explicit paths. The output must be a new file. Supply the original
run directory, archive task scores, eight-language controls and replication
scores through `--run`, `--archive`, `--controls` and `--replication`
respectively. Compare the rebuilt file with `counts.json` before use.
The extractor reads private receipts locally and copies only counts, calibration
scores and public axis labels. It does not verify provider calls or grant access
to private data.
