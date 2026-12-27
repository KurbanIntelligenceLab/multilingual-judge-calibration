# Does Calibration Make LLM Code Judges More Consistent Across Languages?

A judge can pass code in one language and fail the same code in another. We test
whether adjusting for a judge's relative leniency in each language reduces these
disagreements. The answer depends on where the correction is applied.

**[Reproduce the study](reproducibility/README.md)** · [Paired code tests](reproducibility/paper/acl/analysis/controlled/PAIRED.md) · [Decision diagnostics](reproducibility/paper/acl/analysis/controlled/DIAGNOSTICS.md) · [File guide](docs/FILES_RATIONALE.md)

## What transferred?

Consensus-based calibration (CBC) subtracts an estimated judge-by-language effect.
Conservative CBC requires a two-standard-error margin to reverse a decision and
leaves raw ties unchanged. Both rules reduced disagreements on held-out archive
tasks but increased them on new code.

| Evaluation set | Language pairs compared | Raw conflicts | CBC | Conservative CBC |
| --- | ---: | ---: | ---: | ---: |
| 55 archived DevAI tasks | 9,240 | 1,503 | 1,340 | 1,342 |
| 14 OpenHands checkpoints from 7 projects | 1,568 | 146 | 314 | 240 |
| 24 controlled Python libraries | 2,688 | 76 | 477 to 489 | 253 |

Table 5 counts a conflict when the same judge passes a case in one language and
fails it in another. A score must be **strictly above 25%** to pass. Each archived
task uses a fit on the other 54 tasks. Both new panels share one fit on 25 archived
tasks. The range covers all assignments of 17 missing
verdicts. Code and review procedures changed together across panels.

## Can a stable correction overturn a correct decision?

We paired each of 15 libraries with a version containing a one-line defect.
Success required passing the working version and failing the faulty one.
Across 480 comparisons (15 libraries, 4 judges and 8 languages), Conservative CBC
had **19 to 23 fewer successes** than raw scoring under matched assignments of
missing verdicts. This tests defects near the chosen threshold.

Two post hoc checks help explain these decisions.

- Among 465 complete comparisons, Conservative CBC lost 21 successes and gained one.
  In 19 of those losses, every verdict on both versions matched the tests. All 19
  adjusted scores stayed on the wrong side of the threshold after each single
  calibration-task deletion. In 16 cases the full rule still switched every time.
- For two checkpoints of one project, Conservative CBC passed a GPT-4o score of
  12.5 in Spanish and failed a score of 25. Allowing exact ties to qualify for promotion
  removed this inversion but raised OpenHands conflicts from 240 to 245. Even
  with this change, paired successes fell by 18 to 22 compared with raw scoring.

See the [paired comparison](reproducibility/paper/acl/analysis/controlled/PAIRED.md)
and [sensitivity checks](reproducibility/paper/acl/analysis/controlled/DIAGNOSTICS.md)
for the test cases, missing-verdict bounds and post hoc analyses.

## Reproduce the results

The [reproducibility folder](reproducibility/) runs on its own. From a clone of
this repository, use a fresh Python 3.11 environment and run the commands in order.
The analyses run on CPU without provider calls, API keys or model downloads.

```sh
cd reproducibility
python -m pip install -r paper/acl/requirements.txt
python -B paper/acl/analysis/reproduce.py
python -B paper/acl/sensitivity/verify.py
```

Run all study commands from `reproducibility/`. The component guides call this
directory the repository root. The dependency file is `paper/acl/requirements.txt`.

The first script checks **22 analyses** and regenerates the three TikZ figures in
`paper/acl/figures/`. The second verifies the file manifest and **12 sensitivity
analyses**. Allow several minutes for resampling. The
[full guide](reproducibility/README.md) gives the commands for individual tables,
reader comparisons, refits and optional execution of the supplied Python examples.

```text
reproducibility/
├── README.md                   Reproduction guide and paper section index
├── SHA256SUMS.txt              Checksums for 135 files
└── paper/
    ├── acl/
    │   ├── requirements.txt    Pinned Python dependencies
    │   ├── analysis/           Analysis scripts, controlled programs and reports
    │   └── sensitivity/        Sensitivity checks and reference outputs
    └── analysis/               Saved scores, replication records and inputs
```

### Evidence and scope

- [Study A](reproducibility/paper/acl/analysis/transfer/README.md) tests later calls.
  [Study B](reproducibility/paper/acl/analysis/prospective/README.md) follows linked
  checkpoints. [Study C](reproducibility/paper/acl/analysis/controlled/README.md)
  checks decisions against executable examples.
- [Study C prompts](reproducibility/paper/acl/analysis/controlled/PROMPTS.md) include
  templates in eight languages. The scripts check planned inputs and saved results.
  Historical provider responses cannot be recreated exactly.
- [Reader comparisons](reproducibility/paper/acl/analysis/ratings/README.md) use
  anonymous counts. The records do not establish independent review. Only executable
  examples assessed the paired defects.
- [External preferences](reproducibility/paper/acl/analysis/preference/README.md)
  measure a separate outcome. An earlier estimate of a 7.9 percentage point gain
  counted 55 numerical ties as wins. With consistent tie handling, strict agreement
  on that 700-group sample is 68.7% both before and after CBC.

## Earlier rank reversal study

The [earlier paper](paper/main.pdf) and its [reproduction guide](docs/REPRODUCE.md)
retain the original ranking analyses and figure instructions. The top-level
`paper/`, `agent_as_a_judge/`, `data/`, `scripts/` and `src/` directories support that
work. Use the files under `reproducibility/` for the study above.

## License

The repository code uses the [MIT license](LICENSE). Upstream data retain their
own terms. DevAI uses MIT. The M-RewardBench AlpacaEval subsets are subject to
CC BY-NC 4.0. See the [data notes](reproducibility/README.md#scope-of-the-evidence)
before reusing these files.
