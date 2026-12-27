"""Check pointwise margins, panel invariance and held-out ranking consistency."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = ROOT / "analysis" / "archive" / "data" / "mrewardbench"
EPS = 1e-9


def center(matrix):
    return matrix - matrix.mean(axis=1, keepdims=True) - matrix.mean(axis=0, keepdims=True) + matrix.mean()


def tau(matrix):
    values = [kendalltau(matrix[a], matrix[b]).statistic
              for a, b in combinations(range(len(matrix)), 2)]
    return float(np.nanmean(values))


def summarize(values):
    return {"mean": float(np.mean(values)), "percentile_95": np.percentile(values, [2.5, 97.5]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "summary.json")
    args = parser.parse_args()
    frame = pd.read_csv(args.data / "pilot_complete_panel.csv")
    sample = pd.read_csv(args.data / "human_anchor_sample_original.csv")
    keys = ["item_id", "language", "evaluator_model"]
    assert not frame.duplicated(keys).any()
    valid = frame.dropna(subset=["chosen_score", "rejected_score", "margin"])
    assert np.allclose(valid.chosen_score - valid.rejected_score, valid.margin, atol=EPS, rtol=0)
    # A common offset on both pointwise scores cancels from their difference.
    beta = pd.read_csv(args.data / "beta_hat.csv", index_col=0)
    offsets = np.array([beta.loc[l, b] for l, b in zip(valid.language, valid.evaluator_model)])
    shifted = (valid.chosen_score.to_numpy() - offsets) - (valid.rejected_score.to_numpy() - offsets)
    assert np.allclose(shifted, valid.margin, atol=EPS, rtol=0)
    sign = lambda x: np.where(np.abs(x) <= EPS, 0, np.sign(x))
    assert np.array_equal(sign(shifted), sign(valid.margin.to_numpy()))
    scored = frame.assign(corrected=frame.margin - np.array(
        [beta.loc[l, b] for l, b in zip(frame.language, frame.evaluator_model)]))
    grouped = scored.groupby(["item_id", "language"]).agg(
        raw=("margin", "mean"), corrected=("corrected", "mean"), n=("margin", "count")).reset_index()
    complete = grouped[grouped.n == 5].copy()
    assert np.max(np.abs(complete.raw - complete.corrected)) < EPS
    joined = sample[["item_id", "language"]].merge(grouped, on=["item_id", "language"], validate="one_to_one")
    historical = sample.merge(grouped[["item_id", "language", "raw", "corrected"]],
                              on=["item_id", "language"], validate="one_to_one")
    assert np.allclose(historical.raw_margin, historical.raw, atol=EPS, rtol=0)
    assert np.allclose(historical.cbc_margin, historical.corrected, atol=EPS, rtol=0)
    changed = historical[historical.raw_correct != historical.cbc_correct]
    assert len(changed)==55 and (changed.raw_margin==0).all()
    assert (changed.cbc_margin>0).all() and changed.cbc_margin.max()<EPS
    def agreement(df):
        return {"n": len(df), "raw_strict": float((df.raw > EPS).mean()),
                "cbc_strict": float((df.corrected > EPS).mean()),
                "raw_ties": int((df.raw.abs() <= EPS).sum()),
                "cbc_ties": int((df.corrected.abs() <= EPS).sum()),
                "decisions_changed": int((sign(df.raw.to_numpy()) != sign(df.corrected.to_numpy())).sum())}

    # Resample item IDs as clusters, retaining languages and judges together.
    items = sorted(frame.item_id.unique())
    languages = list(beta.index)
    judges = list(beta.columns)
    index = pd.MultiIndex.from_product([items, languages, judges], names=keys)
    scores = frame.set_index(keys).margin.reindex(index).to_numpy().reshape(len(items), len(languages), len(judges))
    observed = np.isfinite(scores)
    sums = np.nan_to_num(scores)
    rng = np.random.default_rng(7)
    rows = []
    for _ in range(1000):
        weights = np.bincount(rng.choice(len(items), size=len(items), replace=True), minlength=len(items))
        omitted = weights == 0
        train_n = np.einsum("i,ijk->jk", weights, observed)
        test_n = observed[omitted].sum(axis=0)
        if (train_n == 0).any() or (test_n == 0).any():
            continue
        train = np.einsum("i,ijk->jk", weights, sums) / train_n
        test = sums[omitted].sum(axis=0) / test_n
        raw = tau(test)
        corrected = tau(test - center(train))
        rows.append((raw, corrected, corrected - raw))
    complete_ids = frame.groupby("item_id").margin.count().eq(35).sum()
    report = {
        "items": len(items), "languages": len(languages), "judges": len(judges),
        "item_language_judge_slots": len(frame), "observed_margins": len(valid),
        "missing_margins": len(frame) - len(valid),
        "item_languages_complete_five": len(complete), "items_complete_35": int(complete_ids),
        "same_offset_on_both_scores_sign_changes": 0,
        "individual_strict_preference_count": int((valid.margin > EPS).sum()),
        "individual_tie_count": int((valid.margin.abs() <= EPS).sum()),
        "full_complete_panel": agreement(complete),
        "all_available_panel": agreement(grouped),
        "original_700_sample": agreement(joined),
        "original_700_incomplete": int((joined.n < 5).sum()),
        "original_700_saved_raw_agreement": float(historical.raw_correct.mean()),
        "original_700_saved_cbc_agreement": float(historical.cbc_correct.mean()),
        "original_700_saved_apparent_flips": int((historical.raw_correct != historical.cbc_correct).sum()),
        "max_complete_panel_mean_difference": float((complete.raw - complete.corrected).abs().max()),
        "oob": {"seed": 7, "replicates": len(rows), "raw_tau": summarize(np.array(rows)[:, 0]),
                "cbc_tau": summarize(np.array(rows)[:, 1]), "gain": summarize(np.array(rows)[:, 2])},
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
