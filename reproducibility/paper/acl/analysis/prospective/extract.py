"""Prepare anonymous inputs from an explicitly supplied local research run.

No network access. Raw receipts, source identifiers and traces are never copied.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from conservative import load_cube

LANGUAGES = ["Arabic", "Chinese", "English", "Hindi", "Japanese", "Spanish", "Swahili", "Turkish"]
JUDGES = ["Claude Sonnet 4.6", "GPT-4o (2024-08-06)", "GPT-5.4", "Gemini 3 Flash Preview"]
ARCHIVE_NAMES = ["Sonnet", "GPT-4o", "GPT-5.4", "Gemini"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--replication", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(__debug__, "Run with assertions enabled")
    with (args.run / "schedule.csv").open(encoding="utf-8", newline="") as stream:
        schedule = list(csv.DictReader(stream))
    check(len(schedule) == 448, "Incomplete schedule")
    projects = sorted({r["task"] for r in schedule})
    snapshots = sorted({r["case"] for r in schedule})
    check(len(projects) == 7 and len(snapshots) == 14, "Unexpected project count")
    project_code = {t: f"P{i:02d}" for i, t in enumerate(projects, 1)}
    snapshot_code = {}
    for task in projects:
        pair = sorted({r["case"] for r in schedule if r["task"] == task})
        check(len(pair) == 2, "Expected two linked checkpoints")
        for i, case in enumerate(pair, 1):
            snapshot_code[case] = f"{project_code[task]}.{i}"
    records = []
    seen = set()
    for row in schedule:
        order = int(row["order"])
        receipt = json.loads((args.run / "receipts" / f"{order:03d}.json").read_bytes())
        check(receipt["status"] == "ok" and receipt["order"] == order
              and receipt["case"] == row["case"]
              and receipt["judge"] == row["judge"]
              and receipt["instruction_language"] == row["instruction_language"]
              and receipt["packet_sha256"] == row["packet_sha256"], "Receipt mismatch")
        flags = receipt["satisfied_by_requirement"]
        total = receipt["total"]
        check(total == int(row["criteria"]) and set(flags) == {str(i) for i in range(total)}
              and all(type(v) is bool for v in flags.values())
              and sum(flags.values()) == receipt["satisfied"], "Invalid requirement counts")
        key = (snapshot_code[row["case"]], row["instruction_language"], row["judge"])
        check(key not in seen, "Duplicate decision")
        seen.add(key)
        records.append([*key, int(sum(flags.values())), total])
    check(seen == {(c, l, j) for c in snapshot_code.values() for l in LANGUAGES for j in JUDGES},
          "Missing cells")

    archive, tasks, languages, judges = load_cube(args.archive)
    controls = pd.read_csv(args.controls, dtype={"task": str})
    replication = pd.read_csv(args.replication, dtype={"task": str})
    excluded = set(controls.task) | set(replication.task.str[:2]) | set(projects) | {"04", "52"}
    train = [i for i, task in enumerate(tasks) if task[:2] not in excluded]
    check(archive.shape == (55, 8, 6) and len(train) == 25, "Unexpected archive split")
    check(languages == LANGUAGES and not set(projects) & set(tasks[i][:2] for i in train),
          "Overlapping projects")
    check(all(j in judges for j in ARCHIVE_NAMES), "Missing archive judges")
    # Retain all six columns for centering, and select four only after fitting.
    nine = controls[controls.panel == "nine"].copy()
    check(nine.task.nunique() == 9 and set(nine.judge) == set(JUDGES), "Unexpected control split")
    check(not set(nine.task) & set(projects), "Overlapping matched calibration")
    check(not nine.duplicated(["task", "language", "judge"]).any(), "Duplicate control")
    nine["score"] = 100 * nine.satisfied / nine.total
    grid = nine.pivot(index="task", columns=["language", "judge"], values="score").reindex(
        columns=pd.MultiIndex.from_product([LANGUAGES, JUDGES]))
    check(grid.shape == (9, 32) and np.isfinite(grid.to_numpy()).all(), "Incomplete control")
    data = {
        "format": "prospective-counts-v1",
        "languages": LANGUAGES,
        "judges": JUDGES,
        "archive_judges": judges,
        "archive_columns": [judges.index(j) for j in ARCHIVE_NAMES],
        "archive25": archive[train].tolist(),
        "matched9": grid.to_numpy(float).reshape(9, 8, 4).tolist(),
        "decisions": sorted(records),
    }
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        stream.write("\n")
    print("Wrote anonymous inputs for 25 and 9 calibration projects and 448 decisions.")


if __name__ == "__main__":
    main()
