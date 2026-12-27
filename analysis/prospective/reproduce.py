"""Reproduce prospective gate results from anonymous counts without network access."""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from conservative import EPS, GATE, Fit, disagreement, passes

SEED = 20261224
N_BOOT = 10_000


def check(ok, message):
    if not ok:
        raise ValueError(message)


def prepare(doc):
    check(doc["format"] == "prospective-counts-v1", "Unknown input format")
    langs, judges = doc["languages"], doc["judges"]
    check(len(langs) == len(set(langs)) == 8 and len(judges) == len(set(judges)) == 4,
          "Invalid language or judge axes")
    rows = doc["decisions"]
    cases = sorted({r[0] for r in rows})
    projects = sorted({c.split(".")[0] for c in cases})
    check(len(cases) == 14 and len(projects) == 7 and all(
        sum(c.startswith(p + ".") for c in cases) == 2 for p in projects), "Invalid project blocks")
    scores = np.full((14, 8, 4), np.nan)
    totals = {}
    for case, language, judge, satisfied, total in rows:
        check(type(satisfied) is int and type(total) is int and 0 <= satisfied <= total
              and total > 0, "Invalid counts")
        i, l, j = cases.index(case), langs.index(language), judges.index(judge)
        check(np.isnan(scores[i, l, j]), "Duplicate cell")
        check(totals.setdefault(case, total) == total, "Inconsistent denominator")
        scores[i, l, j] = 100 * satisfied / total
    check(np.isfinite(scores).all() and len(rows) == 448, "Incomplete test panel")
    archive, matched = np.array(doc["archive25"]), np.array(doc["matched9"])
    cols = doc["archive_columns"]
    check(archive.shape == (25, 8, 6) and matched.shape == (9, 8, 4)
          and len(cols) == len(set(cols)) == 4
          and [doc["archive_judges"][j] for j in cols] == ["Sonnet", "GPT-4o", "GPT-5.4", "Gemini"],
          "Invalid calibration axes")
    return scores, cases, projects, archive, matched, cols


def archive_policies(fit, scores, cols):
    # Fit on six judges, then select four. Fitting just the selected columns
    # would change the interaction estimates.
    full = np.zeros((len(scores), 8, 6))
    full[:, :, cols] = scores
    return {k: v[:, :, cols] for k, v in fit.policies(full).items()}


def summary(scores, decisions, cases, projects):
    raw = decisions["raw"]
    base = disagreement(raw)
    result = {}
    for name, pred in decisions.items():
        pairs = disagreement(pred)
        change = raw != pred
        pass_delta = pred.astype(int).sum(axis=(1, 2)) - raw.astype(int).sum(axis=(1, 2))
        by_project = {}
        for p in projects:
            ix = [i for i, c in enumerate(cases) if c.startswith(p + ".")]
            by_project[p] = {
                "switches": int(change[ix].sum()),
                "raw_disagreements": int(base[ix].sum()),
                "disagreements": int(pairs[ix].sum()),
                "pairs": int(pairs[ix].size),
            }
        # Same project resampling scheme as the private analysis, keeping
        # both checkpoints and every language and judge together.
        block = [by_project[p]["raw_disagreements"] - by_project[p]["disagreements"] for p in projects]
        denom = [by_project[p]["pairs"] for p in projects]
        rng = random.Random(SEED)
        draws = []
        for _ in range(N_BOOT):
            ix = [rng.randrange(len(projects)) for _ in projects]
            draws.append(100 * sum(block[i] for i in ix) / sum(denom[i] for i in ix))
        loo = {p: 100 * (sum(block) - block[i]) / (sum(denom) - denom[i])
               for i, p in enumerate(projects)}
        result[name] = {
            "by_checkpoint": {
                c: {"passes": int(pred[i].sum()), "switches": int(change[i].sum()),
                    "disagreements": int(pairs[i].sum()), "pairs": int(pairs[i].size)}
                for i, c in enumerate(cases)
            },
            "decisions": int(raw.size), "passes": int(pred.sum()), "switches": int(change.sum()),
            "fail_to_pass": int((~raw & pred).sum()), "pass_to_fail": int((raw & ~pred).sum()),
            "raw_tie_switches": int((change & (abs(scores - GATE) <= EPS)).sum()),
            "max_absolute_accuracy_change_pp": round(float(100 * abs(pass_delta).sum() / raw.size), 9),
            "snapshot_pass_count_changes": {c: int(d) for c, d in zip(cases, pass_delta)},
            "pairs": int(base.size), "raw_disagreements": int(base.sum()),
            "disagreements": int(pairs.sum()), "resolved_pairs": int((base & ~pairs).sum()),
            "introduced_pairs": int((~base & pairs).sum()),
            "reduction_pp": round(float(100 * (base.mean() - pairs.mean())), 9),
            "bootstrap_95_reduction_pp": [round(float(x), 9) for x in np.quantile(draws, [.025, .975])],
            "leave_one_project_out_reduction_pp": {k: round(v, 9) for k, v in loo.items()},
            "by_project": by_project,
        }
    return result


def deletion_checks(scores, archive, cols, full, cases, languages, judges):
    raw, cbc, conservative = (full[k] for k in ("raw", "cbc", "two_se"))
    fit = Fit(archive)
    beta, se = fit.beta[:, cols], fit.se[:, cols]
    deleted = [Fit(np.delete(archive, i, axis=0)) for i in range(len(archive))]
    crossing = np.stack([archive_policies(f, scores, cols)["cbc"] for f in deleted])
    refitted = np.stack([archive_policies(f, scores, cols)["two_se"] for f in deleted])
    # The guarantee uses the original SE for its bound on the offset drift.
    one_se = np.stack([
        np.where(raw, scores - f.beta[:, cols] < GATE - se - EPS,
                 scores - f.beta[:, cols] > GATE + se + EPS)
        for f in deleted
    ])
    changes = raw != conservative
    new_se = np.stack([
        np.where(raw, scores - f.beta[:, cols] < GATE - f.se[:, cols] - EPS,
                 scores - f.beta[:, cols] > GATE + f.se[:, cols] + EPS)
        for f in deleted
    ])
    check(np.all(new_se[:, changes]), "Recomputed one-SE guarantee failed")
    check(np.all((crossing != raw)[:, changes]) and np.all(one_se[:, changes]),
          "Fixed-score crossing guarantee failed")
    details = []
    for i, l, j in np.argwhere(raw != cbc):
        details.append({
            "snapshot": cases[i], "language": languages[l], "judge": judges[j],
            "direction": "demote" if raw[i, l, j] else "promote",
            "conservative": bool(changes[i, l, j]),
            "fixed_crossings": int((crossing[:, i, l, j] != raw[i, l, j]).sum()),
            "full_refits": int((refitted[:, i, l, j] != raw[i, l, j]).sum()),
        })
    return {
        "ordinary_changes": int((raw != cbc).sum()),
        "ordinary_survive_all_crossings": int(((raw != cbc) & (crossing != raw).all(axis=0)).sum()),
        "conservative_changes": int(changes.sum()),
        "conservative_survive_all_crossings": int((changes & (crossing != raw).all(axis=0)).sum()),
        "conservative_survive_all_one_original_se": int((changes & one_se.all(axis=0)).sum()),
        "conservative_survive_all_one_recomputed_se": int((changes & new_se.all(axis=0)).sum()),
        "conservative_survive_all_full_refits": int((changes & (refitted != raw).all(axis=0)).sum()),
        "conservative_lost_refit_instances": int(((refitted == raw) & changes).sum()),
        "switch_details": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "counts.json")
    parser.add_argument("--output", type=Path, default=HERE / "summary.json")
    parser.add_argument("--check", action="store_true", help="Compare with output without writing")
    args = parser.parse_args()
    check(__debug__, "Run with assertions enabled")
    doc = json.loads(args.input.read_text(encoding="utf-8"))
    s, cases, projects, archive, matched, cols = prepare(doc)
    primary = archive_policies(Fit(archive), s, cols)
    control = Fit(matched).policies(s)
    methods = {"raw": primary["raw"], "cbc": primary["cbc"], "conservative": primary["two_se"],
               "matched9_cbc": control["cbc"], "matched9_conservative": control["two_se"]}
    report = {"format": "prospective-summary-v1", "bootstrap_seed": SEED,
              "bootstrap_draws": N_BOOT, "bootstrap_unit": "project",
              "methods": summary(s, methods, cases, projects),
              "archive25_deletions": deletion_checks(s, archive, cols, primary, cases, doc["languages"], doc["judges"])}
    payload = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if args.check:
        check(args.output.read_bytes() == payload, "Summary differs from recomputation")
    else:
        with args.output.open("xb") as stream:
            stream.write(payload)
    print("Verified 448 decisions, 1,568 language pairs, and 25 calibration deletions.")


if __name__ == "__main__":
    main()
