# Study C prompt reconstruction

This directory preserves the eight localized system and user instruction
templates in `study_c_templates.json`. The file contains the exact UTF-8
template strings used for the original Study C and its paired follow-up. Its
SHA-256 digest is recorded in `prompts.json`. The language keys are Arabic,
Chinese, English, Hindi, Japanese, Spanish, Swahili and Turkish.

## Reconstruct the messages

The original study uses each case's `partial` code from `inputs.json`. The
paired follow-up uses the original case selected by the one-based `library`
field and the `code` value from each `pass` and `fail` arm in
`paired_inputs.json`. For each language and requirement, replace the two
placeholders in the corresponding user template. The evidence string is
formed as follows.

```python
evidence = case["query"] + "\n\nFile: app.py\n" + code
user = template["user"].replace("[[EVIDENCE]]", evidence).replace(
    "[[REQUIREMENT]]", requirement
)
messages = [
    {"role": "system", "content": template["system"]},
    {"role": "user", "content": user},
]
```

The two user placeholders each occur once. Text is inserted without trimming,
translation, normalization or added labels. Tests, reference code, target
labels, pair identities and defect descriptions are not included in the
messages. The exact number of planned criterion slots is the message-pair
count multiplied by the four judges.

| Protocol | Programs or variants | Distinct system and user message pairs | Planned criterion slots |
| --- | ---: | ---: | ---: |
| Original Study C | 24 | 1,272 | 5,088 |
| Paired follow-up | 30 | 1,536 | 6,144 |

## Offline verification

From the extracted repository root, run

```sh
python -B paper/acl/analysis/controlled/prompts.py --check
```

The script reads only sibling files in the extracted tree. It makes no network
calls and does not execute supplied source. It verifies the template-file
digest, rebuilds every system and user message, checks that no message pairs
are duplicated, and compares both study fingerprints with the frozen values
in `prompts.json`. To write the same report at a new path, use
`--output NEW_PATH`. The destination must not already exist.

For each message pair, the verifier serializes the ordered system and user
messages as canonical JSON with sorted object keys, Unicode preserved and
compact separators. It hashes that JSON with SHA-256. It then sorts the
individual message-pair hashes, serializes the list with the same canonical
JSON settings and hashes the list. This checks the exact prompt content while
keeping the report compact. It does not verify provider execution or model
behavior.

## Collection metadata

Both protocols sent requests through the OpenRouter Chat Completions API.
The route IDs and returned `model` IDs were the same.

| Judge name | Model route and returned ID |
| --- | --- |
| GPT-4o (2024-08-06) | `openai/gpt-4o-2024-08-06` |
| GPT-5.4 | `openai/gpt-5.4` |
| Claude Sonnet 4.6 | `anthropic/claude-sonnet-4.6` |
| Gemini 3 Flash Preview | `google/gemini-3-flash-preview` |

Both protocols used temperature 0, top-p 0.9, a 2,048-token output limit,
`stream=false` and `n=1`. No tools were specified. The request body included
the same model routes and decoding settings in both protocols. The paired
follow-up also set `provider.data_collection` to `deny`. The original
protocol did not set that parameter. The provider response metadata showed
OpenAI, Claude Platform on AWS, Google and Google AI Studio. These provider
fields do not establish a fixed backend snapshot.

A verdict was retained only when the response finished with `stop`, had
nonempty text and contained one verdict type, `<SATISFIED>` or
`<UNSATISFIED>`. A response containing both types or neither was invalid. The
first response passing these checks was retained. Each slot allowed up to three attempts
in total, including the first request. A slot that remained invalid or unavailable after
its attempts was retained as null, not converted to a negative verdict.

The original study made 5,136 attempts for 5,088 planned slots and retained
5,071 verdicts, leaving 17 unresolved slots. The paired follow-up made 6,191
attempts for 6,144 planned slots and retained 6,128 verdicts, leaving 16
unresolved slots. The paired protocol recorded 62 invalid responses and one
transport error among attempts. These counts describe the saved collection
records and are summarized in `prompts.json`.

See [the paired-study protocol](PAIRED.md) for design and analysis details.
See [the diagnostic analysis](DIAGNOSTICS.md) for the frozen-rule sensitivity
checks.
