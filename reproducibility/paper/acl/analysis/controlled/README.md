# Controlled software study

The anonymous inputs contain 24 purpose-built software examples, their
English rubrics, partial and reference source, behavioral test cases, and
individual criterion verdicts for eight languages and four judges. A null
verdict means an unusable assessment. The examples are constructed software
and do not represent independently annotated human ground truth.

## Reproduce the results

From the repository root, with the tested Python 3.11 environment, NumPy and pandas installed,
run

```powershell
python -B paper/acl/analysis/controlled/check.py --check
```

This checks `results.json` against a fresh calculation without executing
example source. Use `--output NEW_PATH` to write a report to a new file.
The computation uses the 25-task six-judge calibration in the adjacent
`prospective/counts.json`, retaining the same four columns and the strict
25-point gate. The two-standard-error rule and tolerance are implemented in
`../conservative.py`.

Each of the 17 missing binary criterion outcomes can be either value.
The script enumerates feasible integer satisfied counts within each workspace
and adds the minimum and maximum for each statistic across workspaces.
This gives exact marginal bounds over all 131,072 binary completions. Different
statistics can attain their extrema under different assignments. Language
conflicts count the 28 unordered pairs within each workspace and judge.

## Exploratory transfer checks

Run the following command to verify the additional analyses of the archive,
Study B and Study C from the anonymous saved inputs.

```powershell
python -B paper/acl/analysis/controlled/transfer_checks.py --check
```

Use `--output NEW_PATH` to write a separate JSON report. Integer results are
checked exactly and floating-point results use an absolute tolerance of
10^-10. The script makes no model calls and does not execute the example code.
These checks were developed after examining the outcomes. They do not provide
independent validation or human accuracy estimates.

The exact Study C prompt strings, reconstruction rule and offline fingerprints
are documented in [PROMPTS.md](PROMPTS.md). Additional frozen-rule sensitivity
checks are documented in [DIAGNOSTICS.md](DIAGNOSTICS.md).

The report includes the following analyses.

- All 40,320 permutations of the eight language rows move each judge's
  offset and standard error together. The same permutation is used across
  judges and items. The archive uses its leave-one-task-out fits. Studies B and
  C retain the frozen 25-task fit. The Study C permutation counts use only
  pairs with complete verdicts. These are descriptive comparisons and do not
  establish exchangeability or select a deployable mapping.
- Thresholds 10, 25 and 50 use the same fitted offsets and standard errors.
  Study C bounds enumerate missing binary verdicts within each workspace.
  Minima and maxima for different quantities need not occur together.
- The score projection uses the double-centered four-column offset and
  reports extrema over missing verdict assignments. Gate decisions retain
  the original fitted columns. The projection concerns squared interaction,
  and does not predict threshold accuracy.
- The example reports the first anonymous workspace's GPT-4o verdicts.
  The exploratory safeguard retains raw decisions for an equal-score group
  whenever the correction would split it. It requires all language scores
  for the same workspace and judge and was not prospectively tested.
- Project sensitivity reports counts by anonymous input order, leave-one-out
  differences, and a descriptive 95% interval. The interval resamples 24
  whole projects 10,000 times with the fit fixed. Net project counts are
  sorted before the seeded draws so the result does not depend on anonymous
  case order. The seed is 20261224. The interval is conditional on these
  selected projects and does not establish generalization.

For trusted local copies of the curated examples, the following optional
command also executes source code to check the reference tests and the
construction strata. Review the source before using this option. The AST
checks are not a security sandbox.

```powershell
python -B paper/acl/analysis/controlled/check.py --check --test-sources
```

## Input provenance

`inputs.json` contains source and test examples, ordered by the hash of each
English specification. No reader identifiers or mappings are included.
Verdicts use the order of the rubric and the language and judge axes in
`prospective/counts.json`. Reference implementations and tests are
provided for inspection and were not shown to the judges.

To regenerate the input locally, use the original Study C artifacts and
write to a new path.

```powershell
python -B paper/acl/analysis/controlled/extract.py --run RUN_DIRECTORY --out NEW_PATH
```

Compare the generated file with `inputs.json`. The extractor copies
specifications, source, tests and verdicts only. It does not verify provider
calls or costs. No network access or private artifacts are needed for replay.

## Refitting under the same protocol, Section 7.3

Run the following from the extraction root. Both new analyses are exploratory. Neither determined the primary frozen fit, the threshold, or the choice of the two-standard-error rule.

~~~sh
python -B paper/acl/analysis/controlled/refit.py
~~~

We keep both checkpoints of the held-out OpenHands project together and average the two checkpoints of each training project before fitting. Each fold uses six project units for estimating the offset standard error. For the libraries we omit one entire library and fit on 23. Both analyses use the four observed judges. No case ratings or test outcomes enter the fits. Folds overlap.

| Study | Fit | Raw conflicts | CBC conflicts | Conservative conflicts | CBC switches | Conservative switches |
|---|---|---:|---:|---:|---:|---:|
| B | Frozen archive | 146 | 314 | 240 | 46 | 22 |
| B | Other projects | 146 | 133 | 146 | 13 | 0 |
| C | Frozen archive | 76 | 477–489 | 253 | 83–85 | 31 |
| C | Other libraries | 76 | 117–138 | 76 | 15–23 | 0 |

In B, CBC removed six net conflicts on project P04 and seven on P05 with the local fit. Counts did not change on the five others. In both studies the refitted conservative rule retained every raw decision. Its identical conflict counts reflect zero switches and provide no evidence that it improved decisions. In C, enumerating the satisfied count within each incomplete cell reduces 131,072 binary completions to 55,296 distinct score panels. Each completion is used consistently across training and testing. Ranges are attainable extrema for each statistic. They are not sampling intervals. Both refits change the training sample, the calibration panel and the estimated margin. These comparisons cannot isolate the cause of the difference.

## Executable comparison, Section 9 and Table 7

The following command executes packaged examples. Inspect the curated source first and run only on trusted copies. The script reads the score inputs, the example functions and tests, and the anonymous rating totals. It never uses the ratings to determine which tests pass.

~~~sh
python -B paper/acl/analysis/controlled/behavior.py --test-sources
~~~

The script first checks that the complete versions pass all examples. A missing function or any failed example counts as a failure for that function. A library passes when more than one quarter of its functions pass. We used the examples to construct the libraries and withheld them from the judges.

The script parses each partial implementation and checks whether the expected name appears in a top-level function definition. All 57 defined functions passed all their examples, while 102 functions were absent. This simple presence check agrees with the executable outcome for all 159 requirements. This part of Study C isolates omissions. The [paired follow-up](PAIRED.md) tests incorrect code inside existing functions. The original counts and reader comparisons below exclude the new variants.

The two worked examples use the same original fit and the same judge, GPT-4o (2024-08-06). In each library, GPT-4o credited the same two of six requirements in every language, and Conservative CBC changed only English from pass to fail. The underlying requirements differ by library.

| Case in inputs.json | Subject | Functions passing examples | Test decision | Effect of the English change |
|---|---|---:|---|---|
| 1 | Parking fees | 1/6 | Fail | Corrected a false pass |
| 6 | Café orders | 2/6 | Pass | Introduced a false failure |

Each switch created seven language conflicts. Their opposite effects on agreement with the tests illustrate why a conflict count alone cannot tell us which decision was correct.

| Rule | Matches on 14 passing libraries / 448 | Matches on 10 failing libraries / 320 | Total / 768 | Balanced agreement |
|---|---:|---:|---:|---:|
| Always fail | 0 | 320 | 320 | 50% |
| Always pass | 448 | 0 | 448 | 50% |
| Raw | 427 | 255 | 682 | 87.50% |
| CBC | 384–386 | 229 | 613–615 | 78.64–78.86% |
| Conservative CBC | 411 | 248 | 659 | 84.62% |

Balanced agreement is the mean of the two class-specific rates. Each library contributes 32 related decisions. With the frozen fit, CBC lost matches on 16–17 libraries, tied on 6–7 and gained on one. Conservative CBC lost matches on 16, tied on seven and gained on one. Omitting one library at a time from evaluation leaves a deficit of 55–73 matches for CBC and 18–24 for Conservative CBC against raw. This omission check keeps the archive fit fixed. It differs from training on the remaining libraries in Section 7.3.

Table 7 gives the executable results. Overall agreement is the number of matches divided by 768. The pass and fail columns count correct decisions among 448 and 320 decisions, respectively. The two constant predictors give balanced agreement of 50% by definition.

The example tests and the [supplied case ratings](../ratings/README.md) agree on each library's binary decision. The anonymous case order is shared across these two files. The comparisons reuse the same cases.
