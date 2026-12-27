# Does Calibration Make LLM Code Judges More Consistent Across Languages?

[Paper (PDF)](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Reproduction guide](REPRODUCING.md) · [Results by section](REPRODUCING.md#reading-the-files)

An LLM judge can pass the same code in one language and fail it in another. We test
whether adjusting for each judge’s relative leniency in eight languages makes
these decisions more consistent. Both calibration rules reduced disagreement on
held-out tasks from the original archive. Applying them to new code increased it.

## Quick start

Run these commands in a fresh Python 3.11 environment from the repository root.
After installation, the analyses run offline on CPU. They require no model
weights, API keys or external services.

```sh
python -m pip install -r requirements.txt
python -B analysis/reproduce.py
python -B sensitivity/verify.py
```

The first script checks **22 analyses** against saved reports and regenerates
all three figures in a temporary directory. It compares the TikZ files with
those in [paper/figures](paper/figures/). The second script verifies the
[checksums](SHA256SUMS.txt) and runs **12 sensitivity analyses**, including all
252 matched recalibration splits. Run the scripts in order and allow several
minutes for resampling.

The [full guide](REPRODUCING.md) also covers the
[paper build](REPRODUCING.md#build-the-paper), the
[human rating comparison](analysis/ratings/README.md) and the
[executable tests](analysis/controlled/PAIRED.md#reproduce-section-9).

## What changed across languages?

Consensus-based calibration (CBC) subtracts the estimated interaction between
the judge and the language. Conservative CBC requires a margin of two standard
errors to reverse a decision and keeps exact ties unchanged.

A score must exceed 25% to pass. Table 5 counts a disagreement when the same
judge passes a case in one language and fails it in another.

| Evaluation set | Language pairs | Raw | CBC | Conservative CBC |
| --- | ---: | ---: | ---: | ---: |
| 55 archived DevAI tasks | 9,240 | 1,503 | 1,340 | 1,342 |
| 14 OpenHands checkpoints from 7 projects | 1,568 | 146 | 314 | 240 |
| 24 controlled Python libraries | 2,688 | 76 | 477 to 489 | 253 |

Each archived task uses a fit on the other 54 tasks. Both new panels share a
fit on 25 archived tasks. The range covers all assignments of 17 missing
verdicts. The code and review procedures changed together across panels.

## Did the decisions agree with the tests?

For each of 15 libraries near the threshold, we compared a working version
with one containing a single faulty line. A judge had to pass the first and
fail the second. Across 480 comparisons (15 libraries × 4 judges × 8 languages),
Conservative CBC produced **19 to 23 fewer correct pairs** than raw scoring.
We used the same assignments of missing verdicts for both rules.

Among the 465 complete comparisons, Conservative CBC lost 21 correct pairs and
gained one. In 19 losses, every original verdict on both versions matched the
tests. The corrected scores stayed on the wrong side of the threshold after
each single calibration-task deletion. The full rule still switched in 16 of
those 19 cases after every deletion. See the [paired experiment](analysis/controlled/PAIRED.md)
and [threshold diagnostics](analysis/controlled/DIAGNOSTICS.md).

## Repository guide

| Path | Contents |
| --- | --- |
| [paper/](paper/) | Current review PDF, LaTeX source, bibliography, ACL style files and TikZ figures |
| [data/](data/) | Archived task scores, bootstrap draws, replication records and preference data |
| [analysis/](analysis/) | Reproduction script, calibration methods, study inputs and reference outputs |
| [analysis/transfer/](analysis/transfer/) | Study A, repeated evaluations and matched baselines |
| [analysis/prospective/](analysis/prospective/) | Study B, linked OpenHands checkpoints |
| [analysis/controlled/](analysis/controlled/) | Study C, Python libraries, paired defects, [prompt templates](analysis/controlled/PROMPTS.md) and diagnostic results |
| [analysis/ratings/](analysis/ratings/) | Anonymous reader counts, instructions and sensitivity to unresolved ratings |
| [analysis/preference/](analysis/preference/) | External preference comparison and numerical tie audit |
| [sensitivity/](sensitivity/) | Robustness checks, matched splits and reference reports |

## Evidence and reuse

The analyses start from saved judgments. Historical provider responses and
private code traces cannot be reconstructed from these files. Two readers
assessed Studies A, B and C. The paired follow-up uses executable tests alone.
The [ratings guide](analysis/ratings/README.md) explains the review procedure
and how unresolved items were counted.

An earlier estimate of a 7.9 percentage point gain on external preferences
counted 55 numerical ties as wins. With a common tolerance, agreement on the
700-group sample is 68.7% before and after CBC. See [Section 8](paper/main.pdf#page=7)
and the [preference audit](analysis/preference/README.md).

The repository code uses the [MIT license](LICENSE). Upstream materials retain
their own terms. DevAI uses MIT. The M-RewardBench AlpacaEval subsets use
CC BY-NC 4.0. See the [data notes](REPRODUCING.md#scope-of-the-evidence)
and the paper’s references before reuse.
