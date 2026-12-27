"""Evaluate transfer of frozen language by evaluator interactions."""
from pathlib import Path
from itertools import combinations
import json
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[2] / "analysis"
N_BOOT = 10000
SEED = 20261121


def center(x):
    return x - x.mean(axis=-1, keepdims=True) - x.mean(axis=-2, keepdims=True) + x.mean(axis=(-2, -1), keepdims=True)


def interval(x):
    return [float(v) for v in np.quantile(x, [0.025, 0.975])]


def main():
    runs = pd.read_csv(DATA / "archive/results/replication_scores.csv").query("status == 'ok'")
    tasks = sorted(runs.task.unique())
    langs = sorted(runs.language.unique())
    judges = sorted(runs.evaluator.unique())
    assert len(tasks) == 10 and len(langs) == 8 and len(judges) == 6
    original = pd.read_csv(DATA / "run_level_scores.csv").rename(columns={"backbone": "evaluator"})

    def cube(frame, ids, evaluators):
        a = frame.pivot(index="task", columns=["language", "evaluator"], values="score")
        a = a.reindex(index=ids, columns=pd.MultiIndex.from_product([langs, evaluators]))
        result = a.to_numpy(dtype=float).reshape(len(ids), len(langs), len(evaluators))
        if not np.isfinite(result).all():
            raise ValueError("Incomplete score panel")
        return result

    meta = original.query("framework == 'MetaGPT'")
    train = meta[~meta.task.isin(tasks)]
    train_ids = sorted(train.task.unique())
    assert len(train_ids) == 45 and not set(train_ids).intersection(tasks)
    all_train = original[~original.task.isin(tasks)].groupby(
        ["task", "language", "evaluator"], as_index=False).score.mean()
    original_test = cube(meta[meta.task.isin(tasks)], tasks, judges)
    repeats = [cube(runs[runs["repeat"].eq(r)], tasks, judges) for r in range(3)]
    test_panels = {"original_metagpt": original_test,
                   **{f"repeat_{r+1}": repeats[r] for r in range(3)},
                   "mean_repeats": np.mean(repeats, axis=0)}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(tasks), size=(N_BOOT, len(tasks)))
    results = {}
    for label, training, used_judges in [
        ("metagpt45", train, judges),
        ("all_arms45", all_train, judges),
        ("metagpt45_without_gpt4o", train, [j for j in judges if j != "GPT-4o"]),
        ("all_arms45_without_gpt4o", all_train, [j for j in judges if j != "GPT-4o"]),
    ]:
        b = center(cube(training, train_ids, used_judges).mean(axis=0))
        b2 = float(np.sum(b*b))
        if b2 <= 0:
            raise ValueError("Zero fitted interaction")
        subset = [judges.index(j) for j in used_judges]
        n_cells = b.size
        result = {"n_fit_tasks": len(train_ids), "n_cells": n_cells,
                  "fit_rms": float(np.sqrt(b2/n_cells)), "test": {}}
        for name, test in test_panels.items():
            test = test[:, :, subset]
            q = center(test.mean(axis=0))
            qb = center(test[draws].mean(axis=1))
            coef = float(np.sum(q*b)/b2)
            coefs = np.sum(qb*b, axis=(-2,-1))/b2
            reduction = float(np.sum(q*q - (q-b)**2)/n_cells)
            reductions = np.sum(qb*qb - (qb-b)**2, axis=(-2,-1))/n_cells

            def disagreement(scores):
                passes = scores > 25 + 1e-9
                pairs = list(combinations(range(len(langs)), 2))
                return float(np.mean([np.mean(passes[:, i, :] != passes[:, j, :]) for i,j in pairs]))

            result["test"][name] = {
                "test_rms": float(np.sqrt(np.mean(q*q))),
                "residual_rms": float(np.sqrt(np.mean((q-b)**2))),
                "projection_coefficient": coef,
                "coefficient_ci95": interval(coefs),
                "mse_reduction": reduction,
                "mse_reduction_ci95": interval(reductions),
                "raw_pair_disagreement": disagreement(test),
                "corrected_pair_disagreement": disagreement(test-b),
            }
        results[label] = result
    report = {
        "protocol": {
            "bootstrap_replicates": N_BOOT, "seed": SEED,
            "test_tasks": tasks, "training_tasks": train_ids,
            "languages": langs, "evaluators": judges,
            "interval": "Paired task percentile bootstrap, conditional on frozen training offsets",
            "disagreement": "Mean fraction of unequal strict >25 pass decisions across tasks, evaluators and unordered language pairs. Pooled repeats average scores before thresholding.",
            "mse_reduction": "Mean squared interaction before minus after subtracting the training interaction, in squared score points.",
            "projection_coefficient": "Inner product of test interaction and training interaction divided by squared norm of training interaction.",
            "limitations": "Ten selected test tasks. Intervals exclude uncertainty in fitting offsets and future calls. Original MetaGPT test and repeats share tasks; estimates across repeats are dependent. Removing GPT-4o refits centering on five judges."
        },
        "results": results
    }
    (OUT / "interaction_transfer.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print(json.dumps({k:v["test"]["mean_repeats"] for k,v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
