"""Held-out prompt diagnostic of language by judge offsets and source agreement.

Run with Python, NumPy and pandas. The default input is relative to the
directory paper/acl/sensitivity/. Use --input and --output elsewhere.
No preference labels are used to fit offsets and no network calls are made.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


EPS = 1e-9
HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parent / "analysis" / "preference" / "pairs.csv"


def dc(x):
    return x - x.mean(-1, keepdims=True) - x.mean(-2, keepdims=True) + x.mean(
        (-2, -1), keepdims=True
    )


def load(path):
    f = pd.read_csv(path)
    required = {"item_id", "prompt_group", "language", "judge", "chosen", "rejected"}
    if not required <= set(f.columns):
        raise ValueError("Missing required columns")
    if f.duplicated(["item_id", "language", "judge"]).any():
        raise ValueError("Duplicate item, language and judge")
    if not (f.groupby("item_id").prompt_group.nunique(dropna=False) == 1).all():
        raise ValueError("An item spans more than one prompt group")
    meta = f.groupby("item_id").prompt_group.first().sort_index()
    languages = sorted(f.language.unique())
    judges = sorted(f.judge.unique())
    columns = pd.MultiIndex.from_product([["chosen", "rejected"], languages, judges])
    grid = f.pivot(index="item_id", columns=["language", "judge"],
                   values=["chosen", "rejected"]).reindex(index=meta.index, columns=columns)
    x = grid.to_numpy(float).reshape(len(meta), 2, len(languages), len(judges))
    complete = np.isfinite(x).all((1, 2, 3))
    x = x[complete]
    groups = meta.to_numpy()[complete]
    if x.shape != (1822, 2, 7, 5):
        raise ValueError(f"Expected 1822 complete items, 7 languages and 5 judges, got {x.shape}")
    if np.any((x < 1) | (x > 5)):
        raise ValueError("Scores outside the expected 1 to 5 scale")
    return x, groups, languages, judges


def summarize(mask, correctness):
    n = int(mask.sum())
    return {"comparisons": n,
            "agreement_pct": float(100 * correctness[mask].mean()) if n else None,
            "ties": int(((correctness == .5) & mask).sum())}


def association(beta, correctness):
    y = dc(correctness)
    xx, yy, xy = (float(np.mean(v)) for v in (beta * beta, y * y, beta * y))
    return {
        "slope_pp_per_score_point": 100 * xy / xx,
        "pearson_correlation": xy / np.sqrt(xx * yy),
        "offset_rms_score_points": np.sqrt(xx),
        "centered_correctness_rms": np.sqrt(yy),
    }


def conditional_bootstrap(beta, correctness, groups, draws=5000):
    # Resample whole prompt groups, retaining all their items, languages and
    # judges. Fits are frozen, so the ranges omit uncertainty from refitting.
    _, group = np.unique(groups, return_inverse=True)
    n_groups = int(group.max() + 1)
    y = dc(correctness)
    neg = beta < -EPS
    item_stats = np.column_stack([
        np.ones(len(beta)),
        np.sum(beta * beta, axis=(1, 2)),
        np.sum(y * y, axis=(1, 2)),
        np.sum(beta * y, axis=(1, 2)),
        np.sum(neg, axis=(1, 2)),
        np.sum(neg * correctness, axis=(1, 2)),
        np.sum(~neg, axis=(1, 2)),
        np.sum((~neg) * correctness, axis=(1, 2)),
    ])
    grouped = np.zeros((n_groups, item_stats.shape[1]))
    np.add.at(grouped, group, item_stats)
    rng = np.random.default_rng(20261224)
    samples = []
    for _ in range(draws // 250):
        selected = rng.integers(0, n_groups, size=(250, n_groups))
        sums = grouped[selected].sum(1)
        _, xx, yy, xy, nneg, cneg, nnon, cnon = sums.T
        samples.append(np.column_stack([
            100 * xy / xx, xy / np.sqrt(xx * yy),
            100 * (cneg / nneg - cnon / nnon),
        ]))
    values = np.concatenate(samples)
    return {
        "draws": draws, "seed": 20261224,
        "slope_pp_per_score_point_95": np.quantile(values[:, 0], [.025, .975]).tolist(),
        "pearson_correlation_95": np.quantile(values[:, 1], [.025, .975]).tolist(),
        "negative_minus_nonnegative_pp_95": np.quantile(values[:, 2], [.025, .975]).tolist(),
    }


def analyze(x, groups, languages, judges):
    # The mean of both candidates is unchanged if their roles are swapped.
    # Group subtraction excludes *all* rows with the held-out English prompt.
    unordered_mean = x.mean(1)
    _, group = np.unique(groups, return_inverse=True)
    n_groups = int(group.max() + 1)
    counts = np.bincount(group, minlength=n_groups)
    sums = np.zeros((n_groups, *x.shape[2:]), dtype=float)
    np.add.at(sums, group, unordered_mean)
    train_mean = (sums.sum(0) - sums[group]) / (len(x) - counts[group, None, None])
    beta = dc(train_mean)
    np.testing.assert_allclose(beta.sum(-1), 0, atol=1e-10)
    np.testing.assert_allclose(beta.sum(-2), 0, atol=1e-10)
    margin = x[:, 0] - x[:, 1]
    correctness = (margin > EPS).astype(float) + .5 * (np.abs(margin) <= EPS)

    # The outcome is double centered within each held-out item. With the
    # balanced panel this removes language and judge means exactly. Grouping
    # remains relevant because repeated prompts share the same training fit.
    negative = beta < -EPS
    nonnegative = ~negative
    zero = np.abs(beta) <= EPS
    # Compare the lowest quarter of each held-out fit with the other cells.
    # A quantile threshold includes exact ties. This secondary split was
    # chosen for description, not as a test of a prespecified cutoff.
    low = beta <= np.quantile(beta, .25, axis=(1, 2), keepdims=True) + EPS
    by_cell = []
    for l, language in enumerate(languages):
        for j, judge in enumerate(judges):
            b = beta[:, l, j]
            c = correctness[:, l, j]
            by_cell.append({
                "language": language, "judge": judge,
                "mean_training_offset": float(b.mean()),
                "all_agreement_pct": float(100 * c.mean()),
                "negative": summarize(b < -EPS, c),
                "nonnegative": summarize(b >= -EPS, c),
            })
    # The small number of languages and judges motivates a descriptive
    # leave-one-level-out check, re-centering both variables each time.
    exclusions = []
    for axis, names in ((1, languages), (2, judges)):
        for index, name in enumerate(names):
            b = dc(np.delete(beta, index, axis=axis))
            c = np.delete(correctness, index, axis=axis)
            exclusions.append({"omitted": name, "dimension": "language" if axis == 1 else "judge",
                               **association(b, c)})
    return {
        "items": len(x), "prompt_groups": n_groups, "languages": languages, "judges": judges,
        "comparisons": int(correctness.size),
        "overall": summarize(np.ones_like(negative, dtype=bool), correctness),
        "negative_offset": summarize(negative, correctness),
        "nonnegative_offset": summarize(nonnegative, correctness),
        "lowest_quartile_including_ties": summarize(low, correctness),
        "remaining_cells": summarize(~low, correctness),
        "near_zero_offset_count": int(zero.sum()),
        "negative_minus_nonnegative_pp": float(100 * (correctness[negative].mean() - correctness[nonnegative].mean())),
        "double_centered_association": association(beta, correctness),
        "conditional_prompt_bootstrap": conditional_bootstrap(beta, correctness, groups),
        "leave_one_level_out": exclusions,
        "by_language_judge": by_cell,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=HERE / "offset_agreement.json")
    args = parser.parse_args()
    x, groups, languages, judges = load(args.input)
    result = analyze(x, groups, languages, judges)
    result["input_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    result["protocol"] = {
        "scale": "Stored pointwise scores on the 1 to 5 scale",
        "offset": "Double center the training mean of both candidate scores across languages and judges, leaving out every item with the held-out English prompt group.",
        "sign_groups": "Negative below -1e-9, otherwise nonnegative. The secondary lowest quartile uses the 25th percentile of all 35 fitted offsets for each held-out prompt, including ties.",
        "uncertainty": "Percentile bootstrap over 801 whole prompt groups with held-out predictions fixed. Overlapping training fits are not resampled.",
        "outcome": "Within-language chosen above rejected scores 1, a tie within 1e-9 scores 0.5, otherwise 0.",
        "association": "Unweighted least squares slope through the origin for item-level double-centered correctness on the leave-one-prompt-group-out offset. The slope is expressed in percentage points per score point.",
        "weighting": "Each complete item, language and judge has equal weight. Prompt groups may contain multiple items.",
        "limits": "Descriptive association only. Prompt groups share overlapping training sets. Language and judge cells are not independent. Source preferences, translation quality, fixed candidate order and score collection effects may affect agreement. No human correctness or causal effect is established.",
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output.name}")


if __name__ == "__main__":
    main()
