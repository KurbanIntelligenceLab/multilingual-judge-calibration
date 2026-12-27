"""Verify the exact Study C message templates without provider calls."""

import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
TEMPLATE_SHA256 = "2428f8cd13e17d74327cea31c96b83f3764e8d21ccb9b441e2cefdac00b2b318"
FROZEN_DIGESTS = {
    "original": "3f2685945ea6b5e0fc7b9fea3f8c8e0318982cc6cf948752eff0617adb9d8a2e",
    "paired": "3219a58fa4fd86198883fd50cae9b1e65b6c263c2e943bea3bb17382ac043201",
}
MODEL_ROUTES = {
    "GPT-4o (2024-08-06)": {
        "route": "openai/gpt-4o-2024-08-06",
        "observed_model_id": "openai/gpt-4o-2024-08-06",
    },
    "GPT-5.4": {
        "route": "openai/gpt-5.4",
        "observed_model_id": "openai/gpt-5.4",
    },
    "Claude Sonnet 4.6": {
        "route": "anthropic/claude-sonnet-4.6",
        "observed_model_id": "anthropic/claude-sonnet-4.6",
    },
    "Gemini 3 Flash Preview": {
        "route": "google/gemini-3-flash-preview",
        "observed_model_id": "google/gemini-3-flash-preview",
    },
}


def read(path):
    return json.loads(path.read_bytes())


def sha(value):
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def leaves(value):
    if isinstance(value, list):
        for item in value:
            yield from leaves(item)
    else:
        yield value


def prompt_digest(rows, languages, templates):
    message_hashes = []
    for case, code in rows:
        evidence = case["query"] + "\n\nFile: app.py\n" + code
        for language in languages:
            template = templates[language]
            user_template = template["user"]
            assert user_template.count("[[EVIDENCE]]") == 1
            assert user_template.count("[[REQUIREMENT]]") == 1
            for requirement in case["requirements"]:
                user = user_template.replace("[[EVIDENCE]]", evidence).replace(
                    "[[REQUIREMENT]]", requirement
                )
                messages = [
                    {"role": "system", "content": template["system"]},
                    {"role": "user", "content": user},
                ]
                message_hashes.append(sha(messages))
    assert len(message_hashes) == len(set(message_hashes))
    return len(message_hashes), sha(sorted(message_hashes))


def checked_votes(cases, paired=False):
    values = []
    for case in cases:
        if paired:
            for arm in ("pass", "fail"):
                values.extend(leaves(case[arm]["votes"]))
        else:
            values.extend(leaves(case["votes"]))
    assert all(value is None or type(value) is bool for value in values)
    return len(values), sum(value is None for value in values)


def build_report():
    base = read(HERE / "inputs.json")["cases"]
    paired = read(HERE / "paired_inputs.json")["cases"]
    axes = read(HERE.parent / "prospective" / "counts.json")
    templates_path = HERE / "study_c_templates.json"
    template_bytes = templates_path.read_bytes()
    assert hashlib.sha256(template_bytes).hexdigest() == TEMPLATE_SHA256
    templates = json.loads(template_bytes)
    languages, judges = axes["languages"], axes["judges"]
    assert len(languages) == len(templates) == 8
    assert set(languages) == set(templates)
    assert len(judges) == 4 and set(judges) == set(MODEL_ROUTES)
    assert len(base) == 24 and len(paired) == 15

    original_rows = [(case, case["partial"]) for case in base]
    paired_rows = [
        (base[case["library"] - 1], case[arm]["code"])
        for case in paired
        for arm in ("pass", "fail")
    ]
    assert len(paired_rows) == 30

    original_pairs, original_digest = prompt_digest(
        original_rows, languages, templates
    )
    paired_pairs, paired_digest = prompt_digest(paired_rows, languages, templates)
    original_slots, original_missing = checked_votes(base)
    paired_slots, paired_missing = checked_votes(paired, paired=True)
    assert original_slots == original_pairs * len(judges) == 5088
    assert paired_slots == paired_pairs * len(judges) == 6144
    assert original_missing == 17 and paired_missing == 16
    assert original_digest == FROZEN_DIGESTS["original"]
    assert paired_digest == FROZEN_DIGESTS["paired"]

    studies = {
        "original": {
            "programs": len(original_rows),
            "distinct_system_user_pairs": original_pairs,
            "planned_criterion_slots": original_slots,
            "accepted_verdicts": original_slots - original_missing,
            "unresolved_slots": original_missing,
            "prompt_fingerprint_sha256": original_digest,
            "total_attempts_recorded": 5136,
        },
        "paired": {
            "programs": len(paired_rows),
            "distinct_system_user_pairs": paired_pairs,
            "planned_criterion_slots": paired_slots,
            "accepted_verdicts": paired_slots - paired_missing,
            "unresolved_slots": paired_missing,
            "prompt_fingerprint_sha256": paired_digest,
            "total_attempts_recorded": 6191,
        },
    }
    return {
        "format": "study-c-prompt-verification-v1",
        "verification": {
            "method": (
                "For each complete system and user message pair, serialize as "
                "canonical UTF-8 JSON and hash with SHA-256. Hash the sorted "
                "list of those message hashes with the same canonical JSON rule."
            ),
            "template_file_sha256": TEMPLATE_SHA256,
            "frozen_prompt_fingerprints": FROZEN_DIGESTS,
            "studies": studies,
        },
        "collection": {
            "gateway": "OpenRouter Chat Completions API",
            "model_routes": [
                {"name": name, **MODEL_ROUTES[name]} for name in judges
            ],
            "common_request_settings": {
                "temperature": 0.0,
                "top_p": 0.9,
                "max_tokens": 2048,
                "stream": False,
                "n": 1,
                "tools": "not specified",
                "max_attempts_per_criterion": 3,
            },
            "parser": {
                "accepted_finish_reason": "stop",
                "accepted_content": "nonempty text containing one verdict type",
                "verdict_types": ["<SATISFIED>", "<UNSATISFIED>"],
                "retry_rule": (
                    "A response was invalid if empty, not stopped, or if it "
                    "contained both verdict types or neither. The same request "
                    "could be attempted up to three times. Unresolved slots "
                    "remain null."
                ),
            },
            "protocol_differences": {
                "original": {
                    "provider_data_collection_parameter": "not set",
                    "attempts_recorded": 5136,
                },
                "paired": {
                    "provider_data_collection_parameter": "deny",
                    "attempts_recorded": 6191,
                },
            },
        },
    }


def main():
    parser = argparse.ArgumentParser()
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--check", action="store_true")
    target.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = build_report()
    if args.check:
        assert report == read(HERE / "prompts.json")
        print("Verified exact prompt fingerprints for 5,088 and 6,144 criterion slots.")
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write("\n")
        print(f"Wrote prompt verification report to {args.output}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    main()
