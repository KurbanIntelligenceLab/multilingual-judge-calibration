"""Export Study C from local artifacts. No logs or identifiers are exported."""
import argparse
import ast
import json
import hashlib
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    jobs = read(root / "protocol.json")["config"]["jobs"]
    fixtures = read(root / "fixtures/manifest.json")["cases"]
    cases = [row["case_id"] for row in fixtures]
    lang = read(Path(__file__).resolve().parent.parent / "prospective/counts.json")
    languages, judges = lang["languages"], lang["judges"]
    assert len(cases) == 24 and len(jobs) == 768
    missing = {(row["job"], row["rid"]) for file in (root / "missing").glob("*.json")
               for row in [read(file)]}
    votes = {}
    for i, (case, language, judge) in enumerate(jobs, 1):
        receipt = read(root / f"receipts/{i:03}.json")
        assert (case, language, judge) == (receipt["case"], receipt["language"], receipt["judge"])
        key = (case, languages.index(language), judges.index(judge))
        assert key not in votes
        row = []
        for rid, record in enumerate(receipt["records"]):
            assert record["rid"] == rid and (type(record["vote"]) is bool or
                (record["vote"] is None and (i, rid) in missing))
            row.append(None if (i, rid) in missing else record["vote"])
        votes[key] = row
    assert len(missing) == 17
    by_case = {row["case_id"]: row for row in fixtures}
    # Use only public content for ordering. No identifier mapping is exported.
    cases.sort(key=lambda case: hashlib.sha256(
        (root / "fixtures" / by_case[case]["spec_path"]).read_bytes()).digest())
    exported = []
    for case in cases:
        row = by_case[case]
        folder = root / "fixtures"
        spec = read(folder / row["spec_path"])
        checks = read(folder / row["test_report_path"])["test_examples"]
        partial = (folder / row["workspace_path"] / "app.py").read_text("utf-8")
        reference = (folder / "reference" / row["project_id"] / "app.py").read_text("utf-8")
        funcs = [node.name for node in ast.parse(reference).body if isinstance(node, ast.FunctionDef)]
        assert len(funcs) == len(checks) == len(spec["requirements"])
        panel = [[votes[case, l, j] for j in range(4)] for l in range(8)]
        assert all(len(v) == len(checks) for group in panel for v in group)
        exported.append(dict(query=spec["query"], requirements=spec["requirements"],
                             partial=partial, reference=reference, functions=funcs,
                             tests=checks, votes=panel))
    result = dict(format="controlled-v1", cases=exported)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
