"""Exploratory within-study calibration with held-out projects or libraries.

Run from any directory with Python, NumPy and pandas installed. The inputs are the
packaged Study B counts and Study C criterion verdicts. No model calls are made.
"""
from itertools import islice, product
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from conservative import Fit, dc, EPS, GATE
from prospective.reproduce import prepare, archive_policies

METHODS = ("raw", "cbc", "two_se")


def conflicts(passes):
    """Count disagreeing language pairs within each case and judge."""
    n = passes.sum(axis=-2)
    return int((n * (8 - n)).sum())


def study_b(scores, cases, projects, archive, cols):
    raw = scores > GATE + EPS
    frozen = archive_policies(Fit(archive), scores, cols)
    local = {k: np.empty_like(raw) for k in METHODS}
    for project in projects:
        held = np.array([c.split(".")[0] == project for c in cases])
        # Equal weight per project, with the two checkpoints averaged first.
        train = []
        for other in projects:
            if other == project:
                continue
            mask = np.array([c.split(".")[0] == other for c in cases])
            assert mask.sum() == 2
            train.append(scores[mask].mean(axis=0))
        predictions = Fit(np.array(train)).policies(scores[held])
        for k in METHODS:
            local[k][held] = predictions[k]
    assert np.array_equal(local["raw"], raw)
    result = {name: {k: (conflicts(p[k]), int((p[k] != raw).sum()))
                      for k in METHODS}
              for name, p in (("frozen", frozen), ("held-project", local))}
    assert result["frozen"] == {"raw": (146, 0), "cbc": (314, 46), "two_se": (240, 22)}
    assert result["held-project"]["cbc"][0] == 133
    assert result["held-project"]["two_se"] == (146, 0)
    print("B, seven held-out projects (conflicts, switches)", result)
    for project in projects:
        held = np.array([c.split(".")[0] == project for c in cases])
        print(project, {k: conflicts(local[k][held]) for k in METHODS})


def leave_one_library(x):
    # x has shape (completion, library, language, judge). Compute the mean
    # and standard error from the other 23 libraries for every held-out cell.
    z = dc(x)
    n = x.shape[1] - 1
    mean = (z.sum(axis=1, keepdims=True) - z) / n
    variance = ((z * z).sum(axis=1, keepdims=True) - z * z - n * mean**2) / (n * (n - 1))
    se = np.sqrt(np.maximum(variance, 0))
    y = x - mean
    raw = x > GATE + EPS
    cbc = y > GATE + EPS
    conservative = np.where(raw, y >= GATE - 2 * se - EPS,
                            (x < GATE - EPS) & (y > GATE + 2 * se + EPS))
    return raw, cbc, conservative


def study_c(cases, archive, cols):
    low = np.zeros((24, 8, 4))
    missing = []
    for i, case in enumerate(cases):
        for l, group in enumerate(case["votes"]):
            for j, votes in enumerate(group):
                assert len(votes) == len(case["requirements"])
                low[i, l, j] = 100 * sum(v is True for v in votes) / len(votes)
                m = sum(v is None for v in votes)
                if m:
                    missing.append((i, l, j, m))
    assert len(cases) == 24 and sum(m for _, _, _, m in missing) == 17
    # Within a cell only the satisfied count matters. Enumerating counts
    # covers every distinct score panel, including all cross-library fits.
    completions = product(*(range(m + 1) for _, _, _, m in missing))
    minimum = np.full((2, 3, 2), np.iinfo(np.int64).max, dtype=np.int64)
    maximum = np.zeros((2, 3, 2), dtype=np.int64)
    count = 0
    fit = Fit(archive)
    while batch := list(islice(completions, 256)):
        x = np.repeat(low[None], len(batch), axis=0)
        choices = np.array(batch)
        for col, (i, l, j, _) in enumerate(missing):
            x[:, i, l, j] += choices[:, col] * 100 / len(cases[i]["requirements"])
        raw, cbc, conservative = leave_one_library(x)
        full = np.zeros((*x.shape[:-1], 6))
        full[..., cols] = x
        policies_full = fit.policies(full)
        frozen = [policies_full[k][..., cols] for k in METHODS]
        for t, policies in enumerate((frozen, (raw, cbc, conservative))):
            for j, pred in enumerate(policies):
                n = pred.sum(axis=2)
                stats = np.stack(((n * (8 - n)).sum(axis=(1, 2)),
                                  (pred != raw).sum(axis=(1, 2, 3))), axis=-1)
                minimum[t, j] = np.minimum(minimum[t, j], stats.min(axis=0))
                maximum[t, j] = np.maximum(maximum[t, j], stats.max(axis=0))
        count += len(batch)
    assert count == 55296
    assert tuple(minimum[0, :, 0]) == (76, 477, 253)
    assert tuple(maximum[0, :, 0]) == (76, 489, 253)
    assert tuple(minimum[1, :, 0]) == (76, 117, 76)
    assert tuple(maximum[1, :, 0]) == (76, 138, 76)
    assert minimum[1, 2, 1] == maximum[1, 2, 1] == 0
    print("C, 24 held-out libraries,", count, "distinct score panels")
    for t, name in enumerate(("frozen", "held-library")):
        print(name, {k: {"conflicts": (int(minimum[t, j, 0]), int(maximum[t, j, 0])),
                         "switches": (int(minimum[t, j, 1]), int(maximum[t, j, 1]))}
                     for j, k in enumerate(METHODS)})


def main():
    doc = json.loads((HERE.parent / "prospective/counts.json").read_bytes())
    scores, cases, projects, archive, _, cols = prepare(doc)
    study_b(scores, cases, projects, archive, cols)
    controlled = json.loads((HERE / "inputs.json").read_bytes())
    assert controlled["format"] == "controlled-v1"
    study_c(controlled["cases"], archive, cols)


if __name__ == "__main__":
    main()
