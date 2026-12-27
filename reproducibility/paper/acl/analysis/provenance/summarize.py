"""Recompute aggregate provenance counts from sanitized diagnostics."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    workspaces = read("workspaces.csv")
    translations = read("translations.csv")
    trees = read("all_workspaces.csv")
    source = {(r["task"],r["framework"]): r["workspace_digest"] for r in workspaces}
    packs = ("gpt-4o","gpt-5.4","claude-sonnet-4.6","deepseek-v3.2","gemini-3-flash-preview","qwen3.5-9b")
    expected = {(j, lang, f, t) for t, f in source for j in packs for lang in
                ("English","Arabic","Turkish","Chinese","Hindi","Japanese","Spanish","Swahili")}
    assert len(trees) == 7920 == len(expected)
    assert {(r["judge"],r["language"],r["framework"],r["task"]) for r in trees} == expected
    traces = [r for r in trees if r["trace_digest"]]
    assert len({r["trace_digest"] for r in traces}) == 1
    assert {(r["task"],r["framework"]) for r in traces} == {("39","OpenHands")}
    localized = [r for r in trees if r["language"] != "English"]
    assert all(r["workspace_digest"] == source[r["task"],r["framework"]] for r in trees)
    by_task = defaultdict(list)
    for row in workspaces:
        by_task[row["task"]].append(row)
    assert len(by_task) == 55 and len(workspaces) == 165
    assert all(len(rows) == 3 for rows in by_task.values())
    assert len(translations) == 385
    report = {
        "tasks": len(by_task),
        "judge_language_workspace_records":len(trees),
        "trace_copies_by_language":dict(Counter(r["language"] for r in traces)),
        "localized_comparisons": len(localized),
        "matching_localized_workspaces": sum(
            r["workspace_digest"] == source[r["task"],r["framework"]] for r in localized),
        "workspace_records": len(workspaces),
        "tasks_with_identical_workspaces_across_labels": sum(
            len({r["workspace_digest"] for r in rows}) == 1 for rows in by_task.values()
        ),
        "tasks_with_semantic_scaffold_marker": sum(
            any(r["scaffold_marker"] == "1" for r in rows) for rows in by_task.values()
        ),
        "saved_trajectory_records": sum(int(r["trajectory_present"]) for r in workspaces),
        "saved_trajectory_steps": sum(int(r["trajectory_steps"]) for r in workspaces),
        "recorded_trajectory_models": sorted({m for r in workspaces for m in r["trajectory_models"].split("|") if m}),
        "tasks_with_matching_gold_criterion_ids_for_all_labels": sum(
            all(r["ids_equal"] == "1" for r in rows) for rows in by_task.values()
        ),
        "criterion_id_mismatch_tasks": sorted(
            int(t) for t, rows in by_task.items() if any(r["ids_equal"] != "1" for r in rows)
        ),
        "translation_pairs": len(translations),
        "backtick_mismatch_pairs": sum(r["same_backticks"] == "0" for r in translations),
        "backtick_mismatch_tasks": sorted(
            {int(r["task"]) for r in translations if r["same_backticks"] == "0"}
        ),
        "backtick_mismatch_by_language": dict(Counter(
            r["language"] for r in translations if r["same_backticks"] == "0"
        )),
        "requirement_count_mismatch_pairs": sum(r["same_count"] == "0" for r in translations),
    }
    print(json.dumps(report, indent=2))
    (ROOT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
