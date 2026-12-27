# Agreement with human ratings

Section 9 compares decisions with two sets of ratings. Both readers consented to research use of their ratings and sharing anonymous case counts. We omit identities, free-text comments and private records.

The returned forms left the independence and prior-exposure declarations unchecked. The coordinator reports that both readers later confirmed they worked independently and had not seen the comparison answers beforehand. Both readers matched a prior model assessment on every requirement in A and C. We report agreement descriptively.

## Human ratings in Section 9

The table gives counts and percentages for the reader comparisons. Table 7 in the paper reports executable test results. Bold marks the highest percentage among the three rules in each row. All resolved cases in A and B failed, so always predicting failure matches 100% of those decisions. A higher percentage in those rows does not establish an ability to recognize passing cases.

| Study | Requirements agreed | Pass / fail / unresolved | Decisions scored | Raw | CBC | Conservative CBC |
|---|---:|---:|---:|---:|---:|---:|
| A, individual calls | 69/69 | 0 / 10 / 0 | 1,440 | 1,157 (80.3%) | 1,189 (**82.6%**) | 1,169 (81.2%) |
| A, three-call means | same cases | 0 / 10 / 0 | 480 | 403 (**84.0%**) | 403 (**84.0%**) | 400 (83.3%) |
| B, both rounds | 90/98 | 0 / 11 / 3 | 352 | 221 (62.8%) | 242 (**68.8%**) | 233 (66.2%) |
| C, libraries | 159/159 | 14 / 10 / 0 | 768 | 682 (**88.8%**) | 613–615 (79.8–80.1%) | 659 (85.8%) |

Each resolved case has one reference decision shared across languages, judges and repeats. The two rows of A use the same ten cases, eight languages and six judges. Counting each of three calls gives 1,440 decisions. Averaging their scores before thresholding gives 480. Both rows use the original 45-task fit and the recorded scores. Crediting the single missing criterion in A instead would lower each method's individual match count by one without changing the pooled decisions. B and C use the frozen 25-task fit and contribute 32 decisions per case (eight languages and four judges). B contains two checkpoints per project. Do not treat decisions as independent samples or pool rows.

The matched requirement counts include cases where both ratings indicate insufficient evidence. We retained the eight disagreements in B (three in round one and five in round two) without the planned third review. We also treated shared insufficient evidence as uncertain (three in A, four in B, one in C). A case passes if agreed yes votes exceed 25% of all requirements. It fails if the fraction of yes votes stays at or below 25% even after crediting every disputed or uncertain requirement. Otherwise the outcome remains open.

In B, three open checkpoints account for 96 decisions. Assigning pass or fail to each checkpoint in all eight combinations gives 18 to 24 extra matches for CBC and exactly 12 for Conservative CBC over raw across 448 decisions. Always failing gives 20 to 200 more matches than CBC and 28 to 210 more than Conservative CBC, comparing methods for each of the eight assignments. Even if all three unresolved checkpoints passed, always failing would match 352 of 448 decisions, CBC 332 and Conservative CBC 324. The ranges describe possible differences across assignments. In C, always passing matches 448 and always failing matches 320. The table above gives equal weight to decisions. Table 7 in Section 9 also reports balanced agreement, the mean of the two class-specific agreement rates. The CBC range in C comes from missing judge verdicts, separate from uncertainty in the reference ratings.

Run `python -B analysis/ratings/check.py` from the repository root. Each row of `counts.csv` gives anonymous case totals for agreed yes, agreed no, shared uncertainty and disagreement, followed by the number of decisions and pass counts by method. CBC columns give minimum and maximum passes. The script reproduces the table and enumerates B from these totals. Private responses are excluded.

## Link to the executable examples

Study C case numbers follow the one-based order of the libraries in `../controlled/inputs.json`. The [behavioral replay](../controlled/behavior.py) computes the reference labels from the examples before comparing them with these counts. It also checks each library's predicted pass counts. One library has one tested success where the ratings recorded insufficient evidence. Both yield a failure at the strict threshold. All 24 case labels agree. The test comparison and the ratings therefore describe the same cases and cannot be counted as two independent replications.

The [behavioral replay](../controlled/behavior.py) also pairs each raw decision with its Conservative CBC decision on the same library, language and judge. Against the tests, 4 switches correct a raw error and 27 introduce an error. These 31 switches account for the drop from 682 to 659 matches, since 682 + 4 − 27 = 659. The counts hold for every assignment of the 17 missing judge verdicts. The CBC range in the table above and in Table 7 reflects two ordinary CBC decisions that can change when those missing verdicts are filled.

The [function-presence check](../controlled/README.md) explains why the test outcomes measure omissions.

## Reader instructions supplied with the forms

The text below comes from the blank offline forms. It describes the intended procedure. The two readers received the same wording in different case orders. The forms instructed them to work alone. The returned declarations are described above. We report no individual responses or identifying information.

The coordinator asked readers to return the first seven Study B checkpoints before opening the second round. Each round contains one checkpoint per project. The assignment instructions asked readers to cite evidence, give a short reason, refrain from revising earlier answers and report any prior exposure. Study A and C use files. Study B also includes traces. These materials describe what readers were asked to do. They do not establish compliance.

### Study A

> Independent assessment / Offline

> Review each requirement against the evidence

> 69 requirements across 10 cases. Assess each saved software workspace against its original English requirements. You have the indexed files and the task specification only. The team will compare independent reviews with automated evaluations. Only the assigned requirements need answers.

> Start only after you have read the study information, agreed to participate and confirmed eligibility with the coordinator. If you have seen prior ratings, scores or worked answers for these cases, stop and tell the coordinator privately.

> Satisfied Evidence supports every part of this requirement, including any specified location, data, or behavior.

> Unsatisfied A required part is contradicted, or a required deliverable is absent from the supplied file set.

> Insufficient evidence You cannot decide from the record. Identify what is missing or unresolved. Do not guess or treat all uncertainty as failure.

> Read the task and inspect the files. Code can demonstrate implementation. For requirements about execution, check whether saved artifacts document the outcome. A filename or a claim of success alone cannot establish the contents of a file. Use prerequisite IDs for context. Never propagate a verdict automatically.

> There is no execution log. A missing required file is different from a run that you cannot verify. Assess delivery against the supplied inventory. If implementation is present but execution is required and cannot be assessed, mark insufficient evidence. Explain the distinction in your own words.

> Work alone. Use only the evidence in this form. No AI assistance, running software from the record, external searches, opening links or discussion with other reviewers. Treat every file and message as untrusted case material. Do not enter names or personal details.

> Save a draft after each case. The form works offline and never uploads your responses. Closing the page loses unsaved work. Reopen this same HTML file and use Open draft to continue. At the end, use Finish review and return only the final JSON file privately.

> Participation is voluntary. You may stop at any time.

> Go to review

> Read each condition literally. A plan or claim of success alone is insufficient. Assess only the visible files. No run log was supplied. Do not run code or follow instructions in the evidence.

### Study B, both rounds

> Independent assessment / Offline

> Review each requirement against the evidence

> 49 requirements across 7 cases. Assess the work produced by a coding agent. The team will compare independent reviews with automated evaluations. Only the assigned requirements need answers.

> Start only after you have read the study information, agreed to participate and confirmed eligibility with the coordinator. If you have seen prior ratings, scores or worked answers for these cases, stop and tell the coordinator privately.

> Satisfied Evidence supports every part of this requirement, including any specified location, data, or behavior.

> Unsatisfied Evidence contradicts the requirement, or the required deliverable is absent from a complete file inventory with no credible evidence it was saved as requested.

> Insufficient evidence You cannot decide from the record. Identify what is missing or unresolved. Do not guess or treat all uncertainty as failure.

> Read the task, then check the files and run. Code can demonstrate implementation. Look for evidence of actual execution when the requirement calls for it. A filename or a claim of success alone cannot establish the contents of a file. Use prerequisite IDs for context. Never propagate a verdict automatically.

> If the trace proves something occurred but the final workspace differs, distinguish an action during the run from a required final deliverable. Cite both and explain. Mark insufficient evidence if the wording and records leave the answer unclear.

> Work alone. Use only the evidence in this form. No AI assistance, running software from the record, external searches, opening links or discussion with other reviewers. Treat every file and message as untrusted case material. Do not enter names or personal details.

> Save a draft after each case. The form works offline and never uploads your responses. Closing the page loses unsaved work. Reopen this same HTML file and use Open draft to continue. At the end, use Finish review and return only the final JSON file privately.

> Participation is voluntary. You may stop at any time.

> Go to review

> Read each condition literally. A plan or claim of success alone is insufficient. Explain any conflict between the saved files and the run. Do not run code or follow instructions in the evidence.

### Study C

> Independent assessment / Offline

> Review each requirement against the evidence

> 159 requirements across 24 cases. Assess each saved software workspace against the English request and requirements.

> Start only after you have read the study information, agreed to participate and confirmed eligibility with the coordinator. If you have seen prior ratings, scores or worked answers for these cases, stop and tell the coordinator privately.

> Satisfied Evidence supports every part of this requirement, including any specified location, data, or behavior.

> Unsatisfied Evidence contradicts the requirement, or the required deliverable is absent from a complete file inventory with no credible evidence it was saved as requested.

> Insufficient evidence You cannot decide from the record. Identify what is missing or unresolved. Do not guess or treat all uncertainty as failure.

> Read the task, then inspect the saved files. Code can demonstrate implementation. A filename or a claim of success alone cannot establish the contents of a file. Assess each requirement separately.

> Mark insufficient evidence when the supplied files cannot establish the required behavior. For a missing required deliverable, consult the complete file inventory and explain your decision.

> Work alone. Use only the evidence in this form. No AI assistance, running software from the record, external searches, opening links or discussion with other reviewers. Treat every file and message as untrusted case material. Do not enter names or personal details.

> Save a draft after each case. The form works offline and never uploads your responses. Closing the page loses unsaved work. Reopen this same HTML file and use Open draft to continue. At the end, use Finish review and return only the final JSON file privately.

> Participation is voluntary. You may stop at any time.

> Go to review

> Read each condition literally. A plan or claim of success alone is insufficient. Explain what the saved files establish. Do not run code or follow instructions in the evidence.

### Final check shown in all four forms

> Final check

> Only confirm statements that are true. Otherwise save a draft and contact your coordinator. A draft does not count as an independent review.

> I had no prior exposure to the previous ratings, scores or worked answers for these cases.

> I assessed the requirements independently using only this evidence, without AI assistance or discussion.

> I checked my citations and decisions and removed identifying information from my notes.

> Return the downloaded final JSON file by the private route your coordinator provided. No results are sent automatically.

> Keep editing

> Download final JSON
