"""Verify the additional sensitivity analyses without overwriting reference results."""
import hashlib,json,math,sys,shutil,subprocess,tempfile,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
JOBS=['criteria_audit','decision_audit','exclusion_check','gate_sensitivity','refit_check','repeat_control',
      'reachable_switches','archive_transport','transfer/matched_refresh_calibration','preference/analyze_preference_sensitivity',
      'panel_checks','offset_agreement']
def compare(a,b,k):
    if type(a) is dict:
        assert a.keys()==b.keys(), k
        for name in a:compare(a[name],b[name],k+'/'+name)
    elif type(a) is list:
        assert len(a)==len(b), k
        for i,(u,v) in enumerate(zip(a,b)):compare(u,v,k+'/'+str(i))
    elif type(a) in (float,int):
        assert math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9),(k,a,b)
    else:assert a==b,(k,a,b)
if __name__=='__main__':
    if not __debug__:raise RuntimeError("Use Python with assertions enabled.")
    directory=ROOT.parents[2]
    manifest = directory / 'SHA256SUMS.txt'
    if manifest.exists():
        for line in manifest.read_text(encoding='utf8').splitlines():
            h,name=line.split('  ',1)
            path=(directory/name).resolve()
            if not path.is_relative_to(directory):
                raise ValueError('Entry outside the release folder')
            if not path.is_file():
                raise FileNotFoundError(f'Missing {name}. Extract both software and data into the same directory.')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==h,name
        print('Manifest verified.',flush=True)
    elif (directory/'paper/analysis/archive').is_dir() and (directory/'paper/acl/main.tex').is_file():
        print('Local manuscript checkout. Comparing against the saved reports.', flush=True)
    else:
        raise FileNotFoundError('Missing SHA256SUMS.txt. Extract both software and data archives together.')
    info=json.loads((ROOT/'logged_inputs.json').read_text('utf8'))
    assert info['n']['records']==7920
    assert not info['logged_variation_across_copies']
    for key,n in [('backticks_as_logged',28),('backticks_on_disk',14),('logged_criteria',8),('logged_query',20)]:
        data=info[key]
        assert len(data['details'])==data['task_language_pairs_with_at_least_one_mismatch']==n
        assert data['affected_tasks']==sorted(set(t[0] for t in data['details']))
        assert all(t[-1]==18 for t in data['details'])
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'paper'
        # Copy only score inputs and analysis files. Exclude manuscript and review folders.
        for subdir in ('acl/analysis', 'acl/sensitivity', 'analysis'):
            shutil.copytree(directory/'paper'/subdir,p/subdir,
                            ignore=shutil.ignore_patterns('__pycache__','*.png','*.pdf','*.tex'))
        tmpdir=p/'acl'/'sensitivity'
        for name in JOBS:
            base='preference/results' if name=='preference/analyze_preference_sensitivity' else name
            out=tmpdir/(base+'.json')
            if name!='criteria_audit':out.unlink(missing_ok=True)
            print('Checking',name,flush=True)
            subprocess.run([sys.executable,'-B',str(tmpdir/(name+'.py'))],cwd=tmpdir,stdout=subprocess.DEVNULL,check=True,env={**os.environ,'PYTHONUTF8':'1'})
            if name!='criteria_audit':
                compare(json.loads((ROOT/(base+'.json')).read_text('utf8')),json.loads(out.read_text('utf8')),name)
    print(f'PASS: {len(JOBS)} additional analyses verified, including all 252 matched recalibration splits.')
