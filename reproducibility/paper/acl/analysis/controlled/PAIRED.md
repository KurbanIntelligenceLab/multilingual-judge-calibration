# Study C follow-up | Faulty implementations

The original libraries test omissions. Every function that was present passed the supplied examples. The follow-up asks whether a judge can pass the version that satisfies enough requirements and fail the version with one defective line. A function-name check cannot distinguish the two versions. The reference is the result of the executable examples. These 30 versions have no reader ratings.

## Reproduce Section 9

From the extraction root, run the first command to reproduce the results from the supplied outcomes and saved verdicts. After inspecting the curated programs, run the second command to execute the original reference code and the new variants against the examples. Use a trusted copy. The runner does not contact any provider.

~~~sh
python -B paper/acl/analysis/controlled/paired.py --check
python -B paper/acl/analysis/controlled/paired.py --check --test-sources
~~~

Use `--output NEW_PATH` in place of `--check` to write a separate report. The numerical replay also runs in the main reproduction script. Inputs are in this directory.

The exact localized prompt templates and their offline fingerprints are in
[PROMPTS.md](PROMPTS.md). The frozen-rule sensitivity checks are in
[DIAGNOSTICS.md](DIAGNOSTICS.md).

* `inputs.json` supplies the original libraries in anonymous order. The one-based `library` index in `paired_inputs.json` selects the task, English requirements, function names, initial tests and reference implementation. The pairs reuse these tasks. Never add them to the original 24 as independent libraries.
* `paired_inputs.json` gives the affected function, defect description and two extra examples. Append those examples only to the tests of that function. Each arm contains the code shown, per-requirement test outcomes and eight by four arrays of criterion verdicts. Read the language and judge order from the file. A null means no usable vote.
* `../prospective/counts.json` supplies the original 25-task, six-judge archive fit. Fit on all six before selecting the four columns. Preserve the task standard errors and 1e-9 tie tolerance. Raw passes above 25. CBC subtracts the fitted language and judge interaction. Conservative CBC keeps raw ties and requires the corrected score to cross the threshold by more than two standard errors.
* `paired_results.json` contains exact low and high counts by metric and library, subgroup counts in input order and descriptive intervals. The key `two_se` denotes Conservative CBC. The control arrays give counts of complete pair successes and individual matches respectively.

## Design and collection

We knew the first Study C results. We chose the follow-up cases by the initial source and tests, before collecting any new predictions. Include every original library with either floor(n/4) or floor(n/4) + 1 implemented requirements, where n is the requirement count. There were ten libraries with six requirements, four with seven and one with eight. Seven original libraries passed and eight failed. Each new pair has floor(n/4) + 1 defined functions in both versions. We retained the working functions from the original library and added one from the reference when needed. One line changes, with identical remaining code, names and English requirements. Only the target requirement changes test outcome. The other missing functions remain missing.

For example, parking duration is zero for reversed times. Taking the absolute difference still works for increasing times but gives a positive duration for reversed times. We included an ordinary example and a counterexample for each target, for 162 input and expected output pairs across 96 requirements per arm. Each requirement must pass all its examples. Passing the examples does not verify behavior on every input.

We fixed the pairs, selection rule, threshold, fit, parser, randomized order and primary comparison before the first new call. The first 32 decisions formed a cost pilot within the design. We kept every case. Each request contained only the localized Study C instructions, one English requirement, the English task and one version of the code. The pilot covered each language and judge combination once. We shuffled the remaining combinations with a fixed seed (20261227). The model saw no earlier replies, other version, pair identifier, test, defect description or label.

We used GPT-4o (2024-08-06), GPT-5.4, Claude Sonnet 4.6 and Gemini 3 Flash Preview. Each reviewed the variants separately in Arabic, Chinese, English, Hindi, Japanese, Spanish, Swahili and Turkish. Settings were temperature 0, top-p 0.9, up to 2,048 output tokens, no tools. We retained the first stopped response containing exactly one verdict type. Up to three attempts were allowed per criterion. Of 6,191 attempts, 6,128 produced valid verdicts, 62 failed the parser and one returned a transport error. That request was repeated unchanged within its attempt limit. There were 16 unresolved criteria out of 6,144 across 16 decisions. None were coded automatically as failures.

## Main outcome

Within each library, judge and language, a success requires passing the working version and failing its faulty counterpart. The two judgments are separate calls. The 32 comparisons within a library share tasks and are dependent. We average paired success within each library and weight all 15 libraries equally. The primary contrast is Conservative CBC minus raw. CBC is secondary. All differences are calculated on the same vote assignments before taking limits.

| Rule | Both decisions correct / 480 | Paired success (%) | Change from raw (points) | Outer 95% bootstrap limits (points) |
| --- | ---: | ---: | ---: | ---: |
| Raw | 275–283 | 57.29–58.96 | 0 | 0 |
| CBC | 230–234 | 47.92–48.75 | −10.42 to −9.17 | −14.58 to −5.42 |
| Conservative CBC | 255–261 | 53.13–54.38 | −4.79 to −3.96 | −6.67 to −1.88 |
| Always pass, always fail or check names | 0 | 0 | | |

Each control predicts the same decision for both members of a pair. Conservative CBC gained 1–2 paired successes and lost 21–24, for a net loss of 19–23. CBC gained 8–9 and lost 53–58, for a net loss of 44–50. Separate extrema need not occur together. The deficits persisted after omitting any one library, ranging from 3.35 to 5.13 percentage points for Conservative CBC and 8.26 to 11.38 for CBC.

For the missing outcomes, the replay enumerates all binary assignments within each library. Because the fit is fixed and the endpoints add across libraries, the sum of the library minima and the sum of their maxima are the exact bounds over all 65,536 assignments. Within a library the same verdict contributes to every affected language pair. The reported ranges express missing verdicts, separate from sampling variation.

For the bootstrap, draw 15 whole libraries with replacement 10,000 times in ascending library order using NumPy default_rng(20261227). Use the same draws for all rules. In each draw average the lower and upper paired differences separately. The outer limits are the 2.5th percentile of the lower differences and the 97.5th percentile of the upper differences. These descriptive limits condition on the frozen fit and the selected library families.

## Secondary checks

| Rule | Individual matches / 960 | False passes / 480 | False failures / 480 | Errors fixed | Errors introduced | Language conflicts / 3,360 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw | 752–761 | 147–149 | 52–59 | 0 | 0 | 292–329 |
| CBC | 708–712 | 153–155 | 95–97 | 21–23 | 66–71 | 721–739 |
| Conservative CBC | 732–739 | 156–159 | 65–69 | 9–10 | 29–32 | 472–501 |

Each arm contributes 480 decisions. Overall and balanced agreement therefore coincide. The three controls each match 480 individual decisions. Conservative CBC switched 38–42 decisions (18–20 new passes and 20–22 new failures). CBC switched 87–94 (27–29 new passes and 60–65 new failures). A conflict compares two languages for the same judge and version. The denominator is 30 versions times 4 judges times 28 language pairs.

On the changed requirement alone, the judge credited the correct implementation and rejected its faulty counterpart in 335–345 of 480 comparisons. This is a check on the criterion verdict before aggregation. Neither correction edits those verdicts.

| Judge | Raw successes / 120 | CBC / 120 | Conservative CBC / 120 |
| --- | ---: | ---: | ---: |
| Claude Sonnet 4.6 | 74–78 | 65–68 | 74–78 |
| GPT-4o (2024-08-06) | 57–61 | 38–39 | 44–46 |
| GPT-5.4 | 83 | 72 | 77 |
| Gemini 3 Flash Preview | 61 | 55 | 60 |

These are descriptive subgroups. The design tests selected single-line changes in small partial libraries near one threshold. It does not estimate the prevalence of such defects in deployed code.
