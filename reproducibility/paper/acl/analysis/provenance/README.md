# Archived artifact provenance

Run `python summarize.py` to regenerate the aggregate counts from the
sanitized diagnostic tables. The tables contain task numbers, framework and
language labels, counts, binary checks, and SHA-256 digests of file manifests.
They contain no source code, prompts, traces or human annotations.

The extraction script can be run with a locally available copy of the
original benchmark input tree and the released human-label CSV:

`python extract.py --benchmark-root BENCHMARK_ROOT --gold HUMAN_CSV --output OUTPUT_DIR`

The extractor reads all six judge directories. The 7,920 records in
all_workspaces.csv include 6,930 non-English trees. Each matches the
corresponding English task and framework under GPT-4o. Trace digests
record the available task 39 evidence. All 30 copies agree, spanning six
judges and five languages (English, Turkish, Japanese, Spanish and
Swahili). These are copies in the available directories. A saved file
does not prove that a call used its contents. Compare its CSV
outputs with the released diagnostics. The full workspace files are
necessary to reproduce the digest and marker checks from source.

The three framework labels have identical workspace file names and bytes
for every one of the 55 tasks in this archive. In 52 tasks at least one
Python file contains the semantic implementation marker. Absence of the
marker in the other three does not establish original agent provenance.
The archived English trajectory directories contain one trajectory, for
task 39 under the OpenHands label. Its presence alone cannot establish
which trace each historical judge actually received. The benchmark
preparation checklist describes generating semantic workspaces and copying
the OpenHands workspace to the other labels. These records do not identify
the model that generated each archived workspace. The developer models
reported for the original DevAI benchmark refer to that benchmark's runs.
The recovered trace contains 34 steps recording gpt-4o-2024-05-13 in
their usage metadata.

Criterion IDs match the released human labels for 54 tasks under each
framework label. Task 52 has four archived criteria and five human labels
per framework. Matching IDs do not prove that human raters and judges saw
the same workspace or trace. Task 39 has a separately recovered trace and
artifact check, but it cannot validate the other 54 tasks.

The translation check compares multisets of literal backtick spans in the
English and translated queries and criteria. When comparing the current task files, four tasks account for 14
mismatches among 385 task and language pairs. Section 5.1 instead checks
the fields saved with the judgments, where 28 pairs differ on six tasks.
See [the two input comparisons](../../sensitivity/logged_inputs.json). This is a structural check and
does not measure semantic translation quality. The translation script
defaults to GPT-4o, which was also a judge. The default alone does not
establish the model used for every translation. Attribution to the judge
alone remains uncertain.

## Study A selection and repeat evaluations

The recorded plan lists 51, 06, 45, 08, 41, 49, 16, 24, 23 and 55, in that order.
The corresponding requirement counts are 3, 5, 6, 6, 7, 7, 7, 7, 7 and 14.
The sampling code took positions 1, 7, 13, 19, 25, 31, 37, 43, 49 and 55
after sorting by count. It specified no tie-break. Sorting tied counts
again can change the selected IDs. Use the recorded list in this audit.
The 45 training tasks are the remaining archive tasks.

Each selected task has 144 evaluations (six judges, eight languages and
three repeats). The 1,440 scores have 9,936 expected requirement verdicts
and 9,935 recorded verdicts. The same ten tasks are used in each round.
In Table 3 the pooled row applies the threshold after averaging scores.
The comparison across repeats in Section 6 thresholds each evaluation
first and compares decisions from different rounds.

Run `python repeats.py` for a count-level audit. The script recomputes
all final scores from the exported verdict counts and compares each with
the saved score table. The optional `--runs REPLICATION_RUNS_DIR` flag
extracts the counts again if the original judgment files are available.
One Hindi Qwen3.5-9B record for task 51 has two failed criteria and a
third missing verdict. The recorded score is zero whether the denominator
is two or three. The alternative 1/3 case is in decisions.json under
missing_criterion_satisfied. The pooled disagreement counts do not change.

There are 1,120 log entries for 1,000 of the 1,440 distinct rerun keys.
Twenty-nine keys have multiple logged scores and five keys have no entry
matching the final score. The stored seed was not sent to the provider.
We use the final score matrix verified against saved verdicts. The logs
do not give an exact replay history.
