# Matched baselines and transfer

Run from the repository root using the dependencies in requirements.txt.

```powershell
python paper/acl/analysis/transfer/analyze_baselines.py
python paper/acl/analysis/transfer/analyze_transfer.py
python paper/acl/analysis/transfer/analyze_interaction_transfer.py
```

The scripts read the saved score tables under `paper/analysis` and write
`summary.json` and `repeat_metrics.csv` in this directory. The baseline
summary is named `baseline_summary.json`. No provider calls are made.

## Matched baselines

The 1,000 task bootstrap draws use seed 7 and the original random-control
permutation draws to match the original out-of-bag splits. All methods use
the same six evaluators, eight languages, training tasks and omitted tasks.
The endpoint is mean pairwise Kendall tau-b across languages or the mean
over evaluators of the range of language pass rates at a strict score >25.

CBC subtracts the double-centered interaction. Matched empirical Bayes
shrinks this same interaction by a scalar estimated from weighted task
residuals. The crossed random-effects sensitivity model also shrinks the
same interaction using a working inverse-frequency variance model. Neither
baseline estimates arbitrary task-specific language by evaluator slopes.
The shared target makes similar rankings unsurprising. The scalar
shrinkage models are working alternatives and do not establish unique
statistical identification of variance components.

## Transfer across calls

Study A uses ten MetaGPT-labeled tasks, eight languages, six judges and
three repeats. We sorted the 55 tasks by requirement count and selected
every sixth position, starting at the first and ending at the last. To
avoid ambiguity among tied counts, use the recorded IDs 06, 08, 16, 23,
24, 41, 45, 49, 51 and 55 in the saved scores. These IDs appear under
`panel.tasks` in `summary.json`.

Table 3 and Figure 3 use the disjoint 45-task fit. The full-panel offsets use the 55 original
framework-averaged tasks, including all ten rerun task IDs. The disjoint
offsets use only original MetaGPT-labeled records for the other 45 tasks.
The two fits differ in framework pooling as well as task overlap.

Table 4 uses [matched training sets](../../sensitivity/transfer/matched_refresh_calibration.json).
Each split trains on the same five task IDs twice, using either their
original scores or their three-call means. Both fits predict the other
five tasks using pooled test scores. The 252 splits overlap.

The pooled endpoint first averages the three scores for each task,
language and evaluator. The strict gate is then applied to that mean.
The per-repeat endpoints apply the gate to each repeat separately. The
rerun calculation treats absolute gaps within 1e-9 as ties. The matched
baselines round language means to nine decimal places before ranking.
This affects two raw splits relative to the historical stored values,
with no change to the three-decimal mean. The transfer script treats an undefined tau from fully tied ranks as zero.
The matched baseline uses the finite pairwise tau values. Neither endpoint
measures correctness against human labels.

A paired bootstrap draws ten task IDs with replacement 10,000 times using
seed 20261121. Every draw retains all languages, evaluators and repeats.
Percentile intervals for differences condition on the fitted offsets.
They exclude offset fitting and future provider-call uncertainty. The
small, selected sample limits conclusions about transfer to new tasks.

All scripts consume archived outputs. Framework labels do not establish
independent workspaces. Exact provider snapshot replay is unavailable.

## Transfer of the interaction

The third script writes `interaction_transfer.json`. It centers the language
by evaluator means of the ten test tasks to obtain Q and fits B on the other
45 tasks. It reports the root mean squared entries of Q and Q minus B, the
projection coefficient of Q on B, and the reduction in mean squared entries
after subtracting B. Positive reductions indicate a smaller residual
interaction. These quantities describe variation across the observed
language and evaluator cells. They do not measure accuracy.

The primary fit uses the original MetaGPT-labeled records. Sensitivity fits
average the original framework labels within each task or exclude GPT-4o
and recompute both centering and the fit. The original ten-task panel and
each repeat are reported separately. The pooled panel averages the three
scores before calculating interactions and gate disagreements.

The paired 95% percentile intervals resample the ten test tasks 10,000 times
with seed 20261121. Each draw retains all languages and evaluators and
recomputes Q. B remains fixed, so intervals exclude uncertainty in fitting B
and future calls. Gate disagreement averages unequal pass decisions over
tasks, evaluators and unordered language pairs. The repeats share tasks and
are dependent. The small selected sample limits generalization.

## Pooling the repeat calls

For example, Claude Sonnet 4.6 scored task 16 in Hindi at 28.6, 14.3 and 28.6. Conservative CBC kept all three individual decisions. Applied to the mean, it raised 23.8 to 31.4 and only Hindi then passed. Changing the one missing verdict in the first repeat to a positive verdict left the pooled disagreement counts in Table 3 unchanged.
