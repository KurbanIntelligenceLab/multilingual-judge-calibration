"""Extract post hoc diagnostics without copying receipts or source identifiers."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from conservative import load_cube


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--frameworks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    doc = json.loads((HERE / "counts.json").read_bytes())
    with (args.run / "schedule.csv").open(encoding="utf-8", newline="") as stream:
        schedule = list(csv.DictReader(stream))
    projects = sorted({row["task"] for row in schedule})
    check(len(projects) == 7 and len(schedule) == 448, "Unexpected schedule")
    snapshots = []
    for project in projects:
        pair = sorted({row["case"] for row in schedule if row["task"] == project})
        check(len(pair) == 2, "Expected two checkpoints per project")
        snapshots.extend(pair)
    langs, judges = doc["languages"], doc["judges"]
    counts = {(c, l, j): (s, n) for c, l, j, s, n in doc["decisions"]}
    public_cases = sorted({c for c, _, _, _, _ in doc["decisions"]})
    vectors = np.full((14, 8, 4), -1, dtype=int)
    for row in schedule:
        order = int(row["order"])
        receipt = json.loads((args.run / "receipts" / f"{order:03d}.json").read_bytes())
        check(receipt["status"] == "ok" and receipt["case"] == row["case"]
              and receipt["judge"] == row["judge"]
              and receipt["instruction_language"] == row["instruction_language"]
              and receipt["packet_sha256"] == row["packet_sha256"], "Receipt mismatch")
        i = snapshots.index(row["case"])
        l = langs.index(row["instruction_language"])
        j = judges.index(row["judge"])
        satisfied, total = counts[public_cases[i], langs[l], judges[j]]
        flags = receipt["satisfied_by_requirement"]
        check(total == receipt["total"] == int(row["criteria"])
              and set(flags) == {str(k) for k in range(total)}
              and all(type(flag) is bool for flag in flags.values())
              and sum(flags.values()) == receipt["satisfied"] == satisfied
              and vectors[i, l, j] == -1, "Invalid criterion verdicts")
        vectors[i, l, j] = sum(int(flags[str(k)]) << k for k in range(total))
    check((vectors >= 0).all(), "Incomplete verdicts")

    archive, tasks, languages, archive_judges = load_cube(args.archive)
    check(archive.shape == (55, 8, 6) and languages == langs
          and archive_judges == doc["archive_judges"], "Archive axes differ")
    indices = [next(i for i, task in enumerate(tasks) if task[:2] == p) for p in projects]
    matched = {"pooled": archive[indices].tolist()}
    for name in ("MetaGPT", "GPT-Pilot", "OpenHands"):
        values, names, ls, js = load_cube(args.frameworks, framework=name)
        check(names == tasks and ls == langs and js == archive_judges, "Framework axes differ")
        matched[name] = values[indices].tolist()
    result = {"format": "post-hoc-diagnostics-v1", "verdict_bits": vectors.tolist(),
              "archive55": archive.tolist(), "matched_archive": matched}
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    print("Wrote 448 anonymous verdict vectors and seven matched archive task panels.")


if __name__ == "__main__":
    main()
