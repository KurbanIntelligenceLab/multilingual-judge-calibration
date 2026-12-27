"""Extract non-text provenance diagnostics from a local benchmark tree.

Usage: python extract.py --benchmark-root PATH --gold PATH --output DIR
The benchmark root contains the six original judge directories. Gold is the
task/agent/criterion ID CSV. No code, prompts or trajectories are exported.
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

FRAMEWORKS = ("MetaGPT", "GPT-Pilot", "OpenHands")
LANGUAGES = ("Arabic", "Turkish", "Chinese", "Hindi", "Japanese", "Spanish", "Swahili")
MARKER = b"Minimal semantic implementation for benchmark judging."


def tree_digest(directory):
    entries = []
    scaffold = False
    for file in sorted(p for p in directory.rglob("*") if p.is_file()):
        content = file.read_bytes()
        if file.suffix.lower() == ".py" and MARKER in content:
            scaffold = True
        entries.append((file.relative_to(directory).as_posix(), hashlib.sha256(content).hexdigest()))
    if not entries:
        raise ValueError("Empty workspace")
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest(), scaffold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.gold.open(encoding="utf-8", newline="") as stream:
        gold = {}
        for row in csv.DictReader(stream):
            gold.setdefault((row["agent"], row["task"]), set()).add(int(row["rid"]))
    base = args.benchmark_root / "gpt-4o"
    instances = base / "English" / "MetaGPT" / "devai" / "instances"
    rows = []
    translations = []
    for file in sorted(instances.glob("*.json")):
        task = file.stem
        task_id = int(task[:2])
        source = json.loads(file.read_text(encoding="utf-8"))
        ids = {r["requirement_id"] for r in source["requirements"]}
        def tokens(obj):
            text = "\n".join([obj.get("query", "")] + [r.get("criteria", "") for r in obj["requirements"]])
            return Counter(re.findall(r"`[^`]+`", text))
        for framework in FRAMEWORKS:
            directory = base / "English" / framework / "workspaces" / framework / task
            digest, scaffold = tree_digest(directory)
            trajectory = base / "English" / framework / "trajectories" / framework / (task + ".json")
            gold_ids = gold.get((framework, task), set())
            models = set()
            steps = 0
            if trajectory.is_file():
                trace = json.loads(trajectory.read_text(encoding="utf-8"))
                steps = len(trace)
                models = {step.get("step_usage", {}).get("model") for step in trace}
            rows.append(dict(task=task_id, framework=framework, workspace_digest=digest,
                             scaffold_marker=int(scaffold), trajectory_present=int(trajectory.is_file()),
                             trajectory_steps=steps,
                             trajectory_models="|".join(sorted(str(m) for m in models if m)),
                             criterion_ids=len(ids), gold_ids=len(gold_ids),
                             ids_equal=int(ids == gold_ids)))
        for language in LANGUAGES:
            translated = base / language / "MetaGPT" / "devai" / "instances" / file.name
            target = json.loads(translated.read_text(encoding="utf-8"))
            translations.append(dict(task=task_id, language=language,
                                     same_count=int(len(source["requirements"]) == len(target["requirements"])),
                                     same_backticks=int(tokens(source) == tokens(target))))
    def write(name, records):
        with (args.output / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    packs = ("gpt-4o","gpt-5.4","claude-sonnet-4.6","deepseek-v3.2","gemini-3-flash-preview","qwen3.5-9b")
    trees = []
    for judge in packs:
        for lang in ("English",)+LANGUAGES:
            for framework in FRAMEWORKS:
                folder = args.benchmark_root / judge / lang / framework
                for file in sorted(instances.glob("*.json")):
                    task = file.stem
                    workspace = folder / "workspaces" / framework / task
                    trace = folder / "trajectories" / framework / file.name
                    trees.append(dict(judge=judge, language=lang, framework=framework,
                                      task=int(task[:2]), workspace_digest=tree_digest(workspace)[0],
                                      trace_digest=hashlib.sha256(trace.read_bytes()).hexdigest() if trace.is_file() else ""))
    write("all_workspaces.csv", trees)
    write("workspaces.csv", rows)
    write("translations.csv", translations)


if __name__ == "__main__":
    main()
