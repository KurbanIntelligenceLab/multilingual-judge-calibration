"""Descriptive M-RewardBench sensitivity checks using saved local scores.

No model calls. Fits remain leave-one-English-prompt-group-out. Reported
subgroup values are descriptive, with overlapping prompt groups.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
ANALYSIS = REPO / "acl" / "analysis"
sys.path.insert(0, str(ANALYSIS))
import cross_language as cl

OUT = Path(__file__).resolve().parent
PREF = ANALYSIS / "preference"


def summarize(raw, corrected):
    valid = np.isfinite(raw) & np.isfinite(corrected)
    raw, corrected = raw[valid], corrected[valid]
    ties = np.abs(raw) <= cl.EPS
    nonties = ~ties
    def agreement(v):
        return float(np.where(np.abs(v) <= cl.EPS, .5, (v > cl.EPS).astype(float)).mean())
    return {
        "comparisons": int(raw.size),
        "raw_ties": int(ties.sum()),
        "raw_agreement_percent": 100 * agreement(raw),
        "cbc_agreement_percent": 100 * agreement(corrected),
        "change_percentage_points": 100 * (agreement(corrected) - agreement(raw)),
        "raw_non_tie_agreement_percent": 100 * agreement(raw[nonties]) if nonties.any() else None,
        "cbc_non_tie_agreement_percent": 100 * agreement(corrected[nonties]) if nonties.any() else None,
        "raw_tie_agreement_percent": 100 * agreement(raw[ties]) if ties.any() else None,
        "cbc_on_raw_ties_agreement_percent": 100 * agreement(corrected[ties]) if ties.any() else None,
    }


def margins(x, langs):
    a, b = np.where(~np.eye(len(langs), dtype=bool))
    return x[:, 0, a, :] - x[:, 1, b, :]


def main():
    x, meta, langs, judges = cl.read()
    complete = np.isfinite(x).all(axis=(1, 2, 3))
    # Match the paper's complete-panel estimand: fit prompt-held-out offsets
    # on this same complete set, with each held-out prompt kept intact.
    x = x[complete]
    meta = meta.iloc[np.flatnonzero(complete)]
    groups = meta.prompt_group.to_numpy()
    complete = np.ones(len(x), dtype=bool)
    methods_all = cl.methods(x, groups)
    raw_all = margins(methods_all["raw"], langs)
    cbc_all = margins(methods_all["cbc"], langs)
    result = {
        "source": "paper/acl/analysis/preference/pairs.csv",
        "prompt_grouping": "Same leave-one-English-prompt-group-out score offsets as cross_language.py. Subgroups below filter test items after fitting on all other prompts.",
        "uncertainty": "Descriptive subgroup checks only. Existing paper intervals resample prompt groups for the full panel.",
        "complete_items": int(complete.sum()),
        "overall": summarize(raw_all[complete], cbc_all[complete]),
        "by_subset": {},
        "leave_one_judge_out_refit": {},
        "clean_parse_and_candidate_texts": None,
    }
    for subset in sorted(meta.subset.unique()):
        keep = complete & (meta.subset.to_numpy() == subset)
        result["by_subset"][subset] = summarize(raw_all[keep], cbc_all[keep])
    for omit, name in enumerate(judges):
        selected = np.array([j for j in range(len(judges)) if j != omit])
        z = cl.methods(x[:, :, :, selected], groups)
        rm, cm = margins(z["raw"], langs), margins(z["cbc"], langs)
        result["leave_one_judge_out_refit"][name] = summarize(rm[complete], cm[complete])
    export = json.loads((PREF / "export_report.json").read_text(encoding="utf-8"))
    excluded = set(export["fallback_item_ids"]) | set(export["identical_candidate_item_ids"])
    clean = complete & ~meta.index.isin(excluded)
    result["clean_parse_and_candidate_texts"] = {
        "items": int(clean.sum()), "excluded_complete_items": int(complete.sum() - clean.sum()),
        **summarize(raw_all[clean], cbc_all[clean])}
    path = OUT / "results.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
