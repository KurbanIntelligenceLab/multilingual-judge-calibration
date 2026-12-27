"""Export anonymized aligned M-RewardBench scores from local archived inputs."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROUTES = {
    "openrouter/anthropic/claude-sonnet-4.6": "Sonnet 4.6",
    "deepseek/deepseek-v3.2": "DeepSeek V3.2",
    "openrouter/google/gemini-3-flash-preview": "Gemini 3 Flash",
    "openrouter/openai/gpt-4o-2024-08-06": "GPT-4o",
    "openrouter/openai/gpt-5.4": "GPT-5.4",
}
LANGUAGES = ("eng_Latn", "arb_Arab", "tur_Latn", "zho_Hans",
             "hin_Deva", "jpn_Jpan", "spa_Latn")


def read_json_rows(path):
    data = path.read_text(encoding="utf-8").strip()
    return json.loads(data) if data.startswith("[") else [
        json.loads(line) for line in data.splitlines() if line.strip()
    ]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def score(value):
    if value is None or str(value).strip() in ("", "NaN", "nan"):
        return None
    number = float(value)
    if not number.is_integer() or not 1 <= number <= 5:
        raise ValueError(f"Invalid score {value!r}")
    return int(number)


def parse_recorded_response(value):
    """Mirror the collector parser and classify its fallback path."""
    text = (value or "").strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            n = int(json.loads(match.group(0)).get("score"))
            if 1 <= n <= 5:
                return n, "json"
        except (ValueError, TypeError, AttributeError):
            pass
    for pattern, kind in ((r"\[RESULT\]\s*([1-5])", "result"),
                          (r"\b([1-5])\b", "digit")):
        match = re.search(pattern, text)
        if match:
            return int(match.group(1)), kind
    return None, "unparsed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--routes-dir", type=Path, required=True,
                        help="Directory containing five route folders with run_pair_margins.csv")
    parser.add_argument("--dataset-dir", type=Path, required=True,
                        help="Local dataset snapshot with language/raw.json files")
    parser.add_argument("--prior-panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    dataset = {lang: read_json_rows(args.dataset_dir / lang / "raw.json")
               for lang in LANGUAGES}
    english = dataset["eng_Latn"][:2000]
    if len(english) != 2000:
        raise ValueError("Expected 2,000 English rows")
    key = lambda r: (r["subset"], str(r["id"]))
    ids = [key(r) for r in english]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate English composite IDs")
    for lang in LANGUAGES:
        rows = dataset[lang][:2000]
        if len(rows) != 2000 or [key(r) for r in rows] != ids:
            raise ValueError(f"Dataset order or ID mismatch in {lang}")
        if any((r["chosen_model"], r["rejected_model"]) !=
               (e["chosen_model"], e["rejected_model"])
               for r, e in zip(rows, english)):
            raise ValueError(f"Candidate model mismatch in {lang}")
    groups = {}
    group_ids = [groups.setdefault(r["prompt"], len(groups)) for r in english]
    group_alignment = {}
    for lang in LANGUAGES:
        localized = dataset[lang][:2000]
        forward, reverse = defaultdict(set), defaultdict(set)
        for g, r in zip(group_ids, localized):
            forward[g].add(r["prompt"])
            reverse[r["prompt"]].add(g)
        group_alignment[lang] = {
            "english_groups_split": sum(len(v) > 1 for v in forward.values()),
            "localized_groups_merge": sum(len(v) > 1 for v in reverse.values()),
            "identical_chosen_rejected": sum(r["chosen"] == r["rejected"] for r in localized),
        }
    panel = {}
    files = sorted(args.routes_dir.glob("*/run_pair_margins.csv"))
    if len(files) != len(ROUTES):
        raise ValueError("Expected one file per route")
    for path in files:
        rows = read_csv(path)
        models = {r["evaluator_model"] for r in rows}
        if len(models) != 1 or not models.issubset(ROUTES):
            raise ValueError("Unknown or mixed evaluator route")
        model = models.pop()
        if any(k[2] == model for k in panel):
            raise ValueError("Duplicate evaluator route")
        for r in rows:
            lang = r["language"]
            composite = (r["subset"], r["item_numeric_id"])
            if r["item_id"] != "::".join(composite) or lang not in LANGUAGES:
                raise ValueError("Inconsistent composite ID or language")
            k = (*composite, model, lang)
            if k in panel:
                raise ValueError("Duplicate archived cell")
            a, b = score(r["chosen_score"]), score(r["rejected_score"])
            expected = None if a is None or b is None else a - b
            actual = None if r["margin"] in ("", "NaN", "nan") else float(r["margin"])
            if expected != actual:
                raise ValueError("Margin does not equal chosen minus rejected")
            panel[k] = (a, b, r["chosen_model"], r["rejected_model"])
    expected_keys = {(*i, model, lang) for i in ids for model in ROUTES for lang in LANGUAGES}
    if set(panel) != expected_keys:
        raise ValueError("Archived panel keys differ from expected IDs")
    for i, (subset, idx) in enumerate(ids):
        e = english[i]
        for model in ROUTES:
            for lang in LANGUAGES:
                if panel[(subset, idx, model, lang)][2:] != (e["chosen_model"], e["rejected_model"]):
                    raise ValueError("Archived candidate model mismatch")
    prior = read_csv(args.prior_panel)
    prior_seen = set()
    for r in prior:
        k = (r["subset"], r["item_numeric_id"], r["evaluator_model"], r["language"])
        if k in prior_seen or k not in panel or r["item_id"] != "::".join(k[:2]):
            raise ValueError("Invalid prior panel key")
        prior_seen.add(k)
        old = (score(r["chosen_score"]), score(r["rejected_score"]),
               r["chosen_model"], r["rejected_model"])
        if old != panel[k]:
            raise ValueError("Prior panel score or candidate mismatch")
    prior_keys = {(*i, model, lang) for i in ids[:1500] for model in ROUTES for lang in LANGUAGES}
    if prior_seen != prior_keys:
        raise ValueError("Prior panel does not cover exactly the first 1,500 items")
    raw_counts = Counter()
    fallback_items = set()
    raw_seen = set()
    adjacent_roles = Counter()
    for path in files:
        previous = None
        with path.with_name("run_raw_scores.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                r = json.loads(line)
                k = (r["subset"], str(r["item_numeric_id"]), r["evaluator_model"], r["language"])
                role = r["response_role"]
                if k not in panel or role not in ("chosen", "rejected") or (*k, role) in raw_seen:
                    raise ValueError("Invalid or duplicate raw key")
                if previous is not None and previous[0] == k:
                    adjacent_roles[(previous[1], role)] += 1
                previous = (k, role)
                raw_seen.add((*k, role))
                if r["item_id"] != "::".join(k[:2]):
                    raise ValueError("Raw ID mismatch")
                idx = 0 if role == "chosen" else 1
                if score(r["score"]) != panel[k][idx] or r["candidate_model"] != panel[k][idx + 2]:
                    raise ValueError("Raw score or candidate mismatch")
                parsed, parser = parse_recorded_response(r["llm_response"])
                if parsed != score(r["score"]):
                    raise ValueError("Recorded response parser mismatch")
                raw_counts[parser] += 1
                if parser == "digit":
                    fallback_items.add(ids.index(k[:2]))
                if r.get("error"):
                    raw_counts["recorded_error"] += 1
    if len(raw_seen) != 2 * len(panel):
        raise ValueError("Raw role coverage mismatch")
    repeated = defaultdict(list)
    repeated_items = defaultdict(set)
    missing = Counter()
    identical = Counter()
    identical_items = set()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("item_id", "prompt_group", "subset", "language", "judge", "chosen", "rejected"))
        for i, (subset, idx) in enumerate(ids):
            for lang in LANGUAGES:
                d = dataset[lang][i]
                for model, label in ROUTES.items():
                    a, b, _, _ = panel[(subset, idx, model, lang)]
                    if d["chosen"] == d["rejected"]:
                        identical_items.add(i)
                        identical["pairs"] += 1
                        if a is not None and b is not None and a != b:
                            identical["different_observed_scores"] += 1
                    writer.writerow((i, group_ids[i], subset, lang, label,
                                     "NaN" if a is None else a, "NaN" if b is None else b))
                    for role, s in (("chosen", a), ("rejected", b)):
                        if s is None:
                            missing[(label, role)] += 1
                        rk = (lang, model, subset, d["prompt"], d[role])
                        repeated[rk].append(s)
                        repeated_items[rk].add(i)
    repeats = [v for v in repeated.values() if len(v) > 1]
    valid_repeats = [[s for s in v if s is not None] for v in repeats]
    report = {
        "items": len(ids), "distinct_english_prompts": len(groups),
        "languages": len(LANGUAGES), "judges": len(ROUTES),
        "rows": len(panel), "prior_exact_matching_rows": len(prior_seen),
        "dataset_composite_ids_and_candidate_models_aligned": True,
        "prompt_group_alignment": group_alignment,
        "raw_role_rows_verified": len(raw_seen),
        "raw_parser_paths": dict(sorted(raw_counts.items())),
        "fallback_item_ids": sorted(fallback_items),
        "adjacent_roles_within_pair": {
            f"{a} then {b}": n for (a, b), n in sorted(adjacent_roles.items())
        },
        "identical_candidate_text": dict(sorted(identical.items())),
        "identical_candidate_item_ids": sorted(identical_items),
        "missing_scores_by_judge_role": {f"{m} {r}": n for (m, r), n in sorted(missing.items())},
        "repeated_exact_prompt_response_groups": len(repeats),
        "repeated_groups_spanning_multiple_items": sum(
            len(v) > 1 for v in repeated_items.values()),
        "repeated_groups_with_multiple_observed_scores": sum(
            len(set(v)) > 1 for v in valid_repeats),
        "note": "Repeated groups share language, judge, subset, exact prompt and exact response. Text is used only in memory.",
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
