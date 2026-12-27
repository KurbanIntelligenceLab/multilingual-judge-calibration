"""Recompute the instruction-only checks from anonymous requirement counts.

A case is one workspace and trace. The two pilot checkpoints per task are
distinct cases, never distinct calibration tasks. References enter only after
forming decisions. The earlier two-language calls are a separate experiment.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from conservative import EPS, GATE, Fit, dc, passes

HERE = Path(__file__).resolve().parent
CONTROLS = HERE / "controls"
REPORT = HERE / "openhands.json"


def panel(rows, languages, judges):
    assert not rows.duplicated(["case", "language", "judge"]).any()
    assert rows.groupby("case").total.nunique().eq(1).all()
    assert rows.groupby("case").task.nunique().eq(1).all()
    assert rows.total.gt(0).all() and rows.satisfied.between(0, rows.total).all()
    cols = pd.MultiIndex.from_product([languages, judges])
    grid = (
        rows.assign(score=100 * rows.satisfied / rows.total)
        .pivot(index="case", columns=["language", "judge"], values="score")
        .sort_index()
        .reindex(columns=cols)
    )
    assert not grid.isna().any().any() and grid.size == len(rows)
    cases = list(grid.index)
    tasks = rows.groupby("case").task.first().loc[cases].to_numpy()
    return grid.to_numpy().reshape(len(cases), len(languages), len(judges)), cases, tasks


def paired_counts(d):
    i, j = np.triu_indices(d.shape[1], 1)
    return d[:, i, :] != d[:, j, :]


def summarize(scores, predictions, refs=None):
    original = predictions["raw"]
    base = paired_counts(original)
    out = {}
    for name, d in predictions.items():
        pairs = paired_counts(d)
        change = d != original
        values = {
            "decisions": d.size,
            "passes": int(d.sum()),
            "switches": int(change.sum()),
            "fail_to_pass": int((~original & d).sum()),
            "pass_to_fail": int((original & ~d).sum()),
            "promoted_ties": int((change & (abs(scores - GATE) <= EPS)).sum()),
            "pairs": pairs.size,
            "disagreements": int(pairs.sum()),
            "resolved": int((base & ~pairs).sum()),
            "introduced": int((~base & pairs).sum()),
        }
        if refs is not None:
            values["matches_assisted_sheet"] = int((d == refs[:, None, None]).sum())
        out[name] = values
    return out


def main():
    df = pd.read_csv(CONTROLS / "eight_language_scores.csv", dtype={"task": str})
    assert set(df.panel) == {"nine", "pilot"}
    languages, judges = sorted(df.language.unique()), sorted(df.judge.unique())
    x, cases, tasks = panel(df[df.panel == "nine"], languages, judges)
    y, checkpoints, parents = panel(df[df.panel == "pilot"], languages, judges)
    assert x.shape == (9, 8, 4) and len(set(tasks)) == 9
    assert y.shape == (6, 8, 4) and np.all(np.unique(parents, return_counts=True)[1] == 2)
    assert not set(parents) & set(tasks)
    prior = [Fit.train(x[tasks != t]).policies(s) for t, s in zip(tasks, x, strict=True)]
    held_out = {k: np.stack([p[k] for p in prior]) for k in prior[0]}
    frozen = Fit.train(x)
    pilot = frozen.policies(y)
    # Directly refit nine times and identify any ordinary changes undone by one omission.
    deleted = np.stack([dc(x[tasks != t].mean(0)) for t in tasks])
    assert np.all(np.abs(deleted - frozen.beta) <= frozen.se + EPS)
    alternatives = passes(y[:, None, :, :] - deleted[None, :, :, :])
    changes = []
    for c, l, j in np.argwhere(pilot["raw"] != pilot["cbc"]):
        undone = alternatives[c, :, l, j] == pilot["raw"][c, l, j]
        changes.append(
            dict(
                case=checkpoints[c],
                task=parents[c],
                language=languages[l],
                judge=judges[j],
                raw_score=float(y[c, l, j]),
                cbc_score=float(y[c, l, j] - frozen.beta[l, j]),
                conservative_pass=bool(pilot["two_se"][c, l, j]),
                omissions_restoring_raw=tasks[undone].tolist(),
            )
        )

    ref = pd.read_csv(CONTROLS / "references.csv").set_index("case")
    assert ref.index.is_unique and set(ref.index) == set(cases)
    ref = ref.loc[cases]
    assert np.array_equal(
        ref.total.to_numpy(), df[df.panel == "nine"].groupby("case").total.first().loc[cases]
    )
    gates = passes((100 * ref.satisfied / ref.total).to_numpy())
    # Earlier English/Spanish calls. The fit averages all three repeats within
    # each case. Evaluation retains the individual calls for the 216 decisions.
    old = pd.read_csv(CONTROLS / "scores.csv")
    assert len(old) == 216 and set(old["case"]) == set(cases)
    first = set(old.loc[old.cohort == "prior", "case"])
    assert len(first) == 5 and len(set(old.loc[old.cohort == "fresh", "case"]) - first) == 4
    shots = []
    for _, block in old.groupby("repeat"):
        z, order, _ = panel(
            block.assign(task=block["case"]), ["English", "Spanish"], sorted(old.judge.unique())
        )
        assert order == cases
        shots.append(z)
    calls = np.stack(shots)
    assert calls.shape == (3, 9, 2, 4)
    policies = []
    for i, c in enumerate(cases):
        ix = [k for k, case in enumerate(cases) if case in first and case != c]
        assert len(ix) == (4 if c in first else 5)
        policies.append(Fit.train(calls[:, ix].mean(0)).policies(calls[:, i]))
    by_case = {k: np.stack([p[k] for p in policies], axis=1) for k in policies[0]}
    report = dict(
        rule="Strict score > 25. two_se retains raw ties and requires a crossing by more than 2u.",
        languages=languages,
        judges=judges,
        earlier_bilingual_switches={
            k: int((p != by_case["raw"]).sum()) for k, p in by_case.items()
        },
        nine_other_eight_fit=summarize(x, held_out, gates),
        pilot_frozen_nine_fit=summarize(y, pilot),
        pilot_parent_tasks=len(set(parents)),
        pilot_checkpoints=len(checkpoints),
        below_20_to_25=int(((y >= 20) & (y < 25)).sum()),
        exact_25=int((y == 25).sum()),
        above_25_to_30=int(((y > 25) & (y <= 30)).sum()),
        pilot_cbc_changes=changes,
    )
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Recomputed the separate 216, 288 and 192 decision checks.")


if __name__ == "__main__":
    main()
