"""Score scales, simultaneous intervals and entirely missing judge-language cells.

Run in the source checkout or merged software and data directory. All inputs are
frozen. This script only writes panel_checks.json next to itself.
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import logit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'analysis'))
from robustness import load, center, rms, EPS, N_BOOT, SEED
from decisions import simultaneous


def reversals(x, judges):
    m = x.mean(axis=0)
    a, b = np.triu_indices(len(judges), 1)
    g = m[:, a] - m[:, b]
    keep = (g.min(axis=0) < -EPS) & (g.max(axis=0) > EPS)
    return [[judges[i], judges[j]] for i, j in zip(a[keep], b[keep])]


def standardized(x, axes):
    sd = x.std(axis=axes, keepdims=True)
    # All judges tied on one task and language have no relative contrast.
    return (x - x.mean(axis=axes, keepdims=True)) / np.where(sd > EPS, sd, 1.0)


def main():
    y, tasks, langs, judges, _ = load()
    m, interaction = y.mean(0), center(y.mean(0))
    # These checks precede fitting any correction. Nonlinear transformations
    # precede task averaging, so the set of reversing pairs could change.
    scales = {
        'raw': y,
        'pooled_z_per_language': standardized(y, (0, 2)),
        'z_per_task_and_language': standardized(y, (2,)),
        'arcsine_square_root': np.arcsin(np.sqrt(y / 100)),
        'logit_clipped_1e-4': logit(np.clip(y / 100, 1e-4, 1 - 1e-4))
    }
    pairs = {name: reversals(x, judges) for name, x in scales.items()}
    assert pairs['raw'] == pairs['pooled_z_per_language']
    assert len(pairs['raw']) == 7
    raw_band = simultaneous(y)
    # Keep the same bootstrap unit, random seed and max-deviation statistic as
    # the simultaneous estimate in robustness.py. Use full precision throughout.
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(tasks), size=(N_BOOT, len(tasks)))
    simulated = center(y)[draws].mean(1)
    radius = float(np.quantile(np.abs(simulated - interaction).max((1, 2)), .95))
    reference = json.loads((HERE.parent / 'analysis' / 'robustness.json').read_text('utf8'))
    assert np.isclose(radius, reference['simultaneous_band']['radius_95'], rtol=0, atol=1e-10)
    intervals, cells, errors = [], [], []
    # Mask one whole row-column intersection. The additive predictor estimates
    # its mean from the other row entries, the other column entries and the
    # complementary submatrix. Nothing from the missing cell enters its fit.
    for i, language in enumerate(langs):
        for j, judge in enumerate(judges):
            b = float(interaction[i, j])
            ref = reference['simultaneous_band']['point_estimates'][language][judge]
            assert np.isclose(b, ref, rtol=0, atol=1e-10)
            intervals.append(dict(language=language, judge=judge, estimate=b,
                                  lower=b-radius, upper=b+radius, excludes_zero=abs(b)>radius))
            others_l = np.arange(len(langs)) != i
            others_j = np.arange(len(judges)) != j
            observed = m.copy()
            observed[i, j] = np.nan
            pred = (observed[i, others_j].mean() + observed[others_l, j].mean()
                    - observed[np.ix_(others_l, others_j)].mean())
            err = m[i, j] - pred
            errors.append(err)
            cells.append(dict(language=language, judge=judge, prediction=float(pred),
                              observed=float(m[i, j]), error=float(err)))
    # Algebraic check. This stress test describes failures of an additive
    # prediction. It is not independent evidence for or against accuracy.
    factor = m.size / ((len(langs) - 1) * (len(judges) - 1))
    np.testing.assert_allclose(errors, factor * interaction.ravel(), atol=1e-10, rtol=0)
    out = dict(
        design=dict(tasks=len(tasks), languages=langs, judges=judges,
                    scale_check='Apply each transformation before averaging tasks and before CBC. Test both strict signs using tolerance 1e-9. Pair counts are descriptive.',
                    interval='95th percentile of maximum absolute error across 48 interactions. Resample whole tasks with replacement, conditional on recorded calls.',
                    bootstrap_replicates=N_BOOT, seed=SEED,
                    completely_missing='Mask all 55 scores for each language and judge in turn. Predict the omitted cell mean by row mean plus column mean minus the mean outside both. Compare with the actual recorded cell mean. The folds overlap.',
                    interpretation='Only the additive prediction is tested. An unrestricted interaction cannot be recovered for a wholly missing cell without extra assumptions.'),
        reversing_pairs=pairs, raw_simultaneous_gap_band=raw_band,
        interactions=dict(radius=radius, excluding_zero=sum(r['excludes_zero'] for r in intervals),
                          including_zero=sum(not r['excludes_zero'] for r in intervals), intervals=intervals),
        missing_cell=dict(rmse_points=rms(np.asarray(errors)), max_abs_error_points=float(np.max(np.abs(errors))),
                          mean_abs_error_points=float(np.mean(np.abs(errors))), cells=cells))
    (HERE / 'panel_checks.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n', encoding='utf8')
    print({k:len(v) for k,v in pairs.items()}, 'intervals including zero', out['interactions']['including_zero'],
          'missing cell RMSE', out['missing_cell']['rmse_points'])


if __name__ == '__main__':
    main()
