# M-RewardBench checks

Run `python paper/acl/analysis/preference/audit.py` from the repository root.
The script reads the saved score panel and original sample under
`paper/analysis/archive/data/mrewardbench/` and writes `summary.json`.
It requires NumPy, pandas and SciPy. No model calls are made.

The original collector (omitted from this offline analysis package) sends
one response per request. Its loop visits the chosen response first and
the rejected response second. The prompt does not disclose the role.
The code supplies no randomized ordering. Scores are integers from 1 to 5
and the stored margin is chosen minus rejected. Subtracting the same
language and judge offset from both scores cancels in the margin. The
original CBC analysis subtracts an offset directly from the margin.
Those two operations answer different questions. The second can change
an individual judge's preference without producing corrected pointwise
scores consistent with the same offset on both responses.

The agreement calculation counts a strictly positive mean margin as
agreement with the dataset's chosen response. Ties within 1e-9 count as
non-agreement. The complete-panel calculation requires five observed
margins. In such groups the mean CBC offset is zero, so the mean margin
is invariant. In incomplete groups the observed judges need not have
zero mean offset. Changes in those groups are reported separately.
The dataset's chosen labels are the reference supplied by the benchmark.
This audit does not establish how those labels were produced.

The historical 700 item-language records include 697 complete groups and three incomplete groups. They contain 55 apparent flips under
the original saved floating-point decision rule. Using a common tolerance
gives 68.7% agreement before and after correction, with zero changed
decisions. The complete five-judge panel has 10,465 item-language groups
and 66.46% strict agreement under both methods. Across all 10,500 groups,
including 35 incomplete groups, five signs change. These changes arise
only among incomplete groups.

The ranking diagnostic resamples 1,500 item IDs with replacement using
seed 7, fits CBC on the in-bag scores and evaluates language-specific
judge rankings on omitted items. It retains languages and judges
together within each item and excludes missing margins from each mean.
The 1,000 replicate mean Kendall tau values are 0.430 raw and 0.900
after CBC. These measure consistency across languages. They do not
establish improved preference agreement or judging accuracy.

## Comparing answers across languages

Section 8.1 and Table 6 use [the extended comparison](../cross_language.py).
Of 2,000 items, 1,822 have all 70 ratings. They cover 801 distinct English
prompts. Each held-out prompt and all its items are excluded from fitting.
Each item contributes 42 ordered language pairs per judge, or 382,620
comparisons overall. A tie receives half credit here. Of the 111,149
raw ties, CBC puts the preferred answer first in 53,566 comparisons and
last in 57,521, leaving 62 ties. Unequal integer ratings keep their order.
This accounts for the drop from 63.97% to 63.45%. The supervised judge
selection analysis uses training labels separately.

## Extended pair export

`pairs.csv` contains 70,000 rows for the first 2,000 composite item IDs,
seven languages and five judges. The numeric `item_id` is the zero-based
English row index, not the dataset's within-subset ID. `prompt_group` is
assigned in first-occurrence order using exact English prompt strings.
No prompts, responses or model-generated explanations are included.
Missing scores are written as `NaN`. Judge aliases denote the routes
listed in `export_pairs.py`.

To reproduce from local inputs, use the M-RewardBench snapshot
`04120fd1f0ef4faed0d6fd4fb632a14476fb0498`, the five archived route
directories with both `run_pair_margins.csv` and `run_raw_scores.jsonl`,
and the earlier `pilot_complete_panel.csv`. Substitute local paths in
the command below.

```sh
python paper/acl/analysis/preference/export_pairs.py \
  --routes-dir ROUTES_DIR --dataset-dir SNAPSHOT_DIR \
  --prior-panel PRIOR_PANEL_CSV \
  --output paper/acl/analysis/preference/pairs.csv \
  --report paper/acl/analysis/preference/export_report.json
```

The script checks composite IDs and candidate model IDs across languages,
the 52,500 prior score pairs against the extended archive, and all 140,000
raw role records against the score tables and the collector's parser.
The first 2,000 English rows contain 805 distinct prompts. The exact
English prompt groups neither split nor merge in the localized files.
This establishes grouping alignment, not translation quality.

The archived collector sends one candidate at a time and iterates chosen
before rejected. All archived adjacent role records follow that order.
The collector does not randomize order. The metadata reports resumed runs
and does not pin the dataset revision, so file order does not establish
the complete provider execution history. Model route names do not prove
immutable provider snapshots. There are 1,372 scores parsed by the
collector's fallback digit rule and 218 unparsed scores, including four
records with an error. A fallback digit may come from text other than
the intended score. The 270 pairs with identical chosen and rejected
text include 35 with different observed scores. These discrepancies can
reflect call variation or collection effects. The archive alone cannot
identify their cause. The report lists `identical_candidate_item_ids`
for sensitivity analysis.

## Cross-language sensitivity in Section 8.1

Table 6 uses 1,822 complete items from 801 prompts and gives ties half
credit. The stricter check in `../cross_language.json` under `strict_parse`
excludes items with fallback parses or identical candidates. It retains
952 items from 632 prompts. Agreement is 64.04% raw and 63.53% with CBC.
These comparisons use answers in different languages. The earlier
700-group comparison uses a strictly positive mean margin within a
language and gives ties no credit.
