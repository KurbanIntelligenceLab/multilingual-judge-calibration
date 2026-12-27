"""Replay all reported offline analyses and check the bundled numeric reports."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
JOBS = [
    ('provenance/summarize.py', 'provenance/summary.json'),
    ('provenance/repeats.py', 'provenance/repeat_summary.json'),
    ('controls/cohorts.py', 'controls/cohorts.txt'),
    ('controls/analyze.py', 'controls/results.txt'),
    ('controls/reversals.py', 'controls/reversals.txt'),
    ('decisions.py', 'decisions.json'),
    ('conservative.py', 'conservative.json'),
    ('openhands.py', 'openhands.json'),
    ('prospective/reproduce.py', 'prospective/summary.json'),
    ('prospective/diagnose.py', 'prospective/diagnostic_results.json'),
    ('controlled/check.py', 'controlled/results.json'),
    ('controlled/paired.py', 'controlled/paired_results.json'),
    ('controlled/prompts.py', 'controlled/prompts.json'),
    ('controlled/diagnostics.py', 'controlled/diagnostics.json'),
    ('controlled/transfer_checks.py', 'controlled/transfer_checks.json'),
    ('robustness.py', 'robustness.json'),
    ('update.py', 'update.json'),
    ('cross_language.py', 'cross_language.json'),
    ('transfer/analyze_interaction_transfer.py', 'transfer/interaction_transfer.json'),
    ('transfer/analyze_baselines.py', 'transfer/baseline_summary.json'),
    ('transfer/analyze_transfer.py', 'transfer/summary.json'),
    ('preference/audit.py', 'preference/summary.json'),
    ('figures.py', None),
]


def compare(a,b,key):
    if isinstance(a,dict):
        assert a.keys() == b.keys(), key
        for k in a:
            compare(a[k],b[k],key+'/'+str(k))
    elif isinstance(a,list):
        assert len(a)==len(b), key
        for i,(left,right) in enumerate(zip(a,b)):
            compare(left,right,key+'/'+str(i))
    elif isinstance(a,(float,int)):
        assert math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9), (key,a,b)
    else:
        assert a==b, (key,a,b)


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    # An isolated copy prevents a replay from changing its own reference data.
    import shutil
    with TemporaryDirectory() as directory:
        temp = Path(directory) / 'analysis'
        shutil.copytree(ROOT,temp,ignore=shutil.ignore_patterns('__pycache__'))
        data = ROOT.parent / 'data'
        original = temp.parent / 'data'
        for name in ('task_level_scores.csv','run_level_scores.csv','calibration_bootstrap_replicates.csv',
                     'archive/results/replication_scores.csv','archive/results/parse_failure_cells.csv',
                     'archive/data/human_gold.csv','archive/data/mrewardbench/pilot_complete_panel.csv',
                     'archive/data/mrewardbench/human_anchor_sample_original.csv','archive/data/mrewardbench/beta_hat.csv'):
            (original/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(data/name,original/name)
        for file in (data/'archive/results').glob('replication_metadata*.jsonl'):
            shutil.copyfile(file,original/'archive/results'/file.name)
        for job,report in JOBS:
            print('Running',job,flush=True)
            if report:
                (temp/report).unlink(missing_ok=True)
            if job=='transfer/analyze_transfer.py':
                (temp/'transfer/repeat_metrics.csv').unlink(missing_ok=True)
            run=subprocess.run([sys.executable,'-B',str(temp/job)] + (['--output',str(temp/report)] if job in ('prospective/diagnose.py','controlled/check.py','controlled/paired.py','controlled/prompts.py','controlled/diagnostics.py','controlled/transfer_checks.py') else []),cwd=temp,stdout=subprocess.PIPE,
                               encoding='utf-8',env={**os.environ,'PYTHONUTF8':'1'},check=True)
            if report and report.endswith('.txt'):
                assert (ROOT/report).read_text(encoding='utf8').strip()==run.stdout.strip(), report
            elif report:
                compare(json.loads((ROOT/report).read_text(encoding='utf8')),
                        json.loads((temp/report).read_text(encoding='utf8')),report)
            if job=='transfer/analyze_transfer.py':
                import numpy as np
                for loc in (ROOT,temp):
                    with (loc/'transfer/repeat_metrics.csv').open(encoding='utf8') as f:
                        rows=list(csv.reader(f))
                    if loc==ROOT:
                        original_rows=rows
                    else:
                        assert original_rows[0]==rows[0]
                        np.testing.assert_allclose(np.array(original_rows[1:],float),np.array(rows[1:],float),atol=1e-9)
        for name in ('overview.tex','archive.tex','transfer.tex'):
            file = temp.parent / 'paper' / 'figures' / name
            assert r'\begin{tikzpicture}' in file.read_text(encoding='ascii')
            destination = ROOT.parent / 'paper' / 'figures' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and file.read_bytes() != destination.read_bytes():
                raise ValueError(f'Regenerated figure differs from {destination}')
            if not destination.exists():
                shutil.copyfile(file, destination)
    checked=sum(report is not None for _,report in JOBS)
    print(f'PASS: {checked} offline analyses checked, three figures rebuilt.')


if __name__=='__main__':
    main()
