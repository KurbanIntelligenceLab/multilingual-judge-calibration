"""Check all final rerun scores against verdict counts and available metadata.

With --runs, first extract counts from an original replication_runs directory.
Only the counts, identifiers and already sanitized logs enter the offline audit.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[2] / 'analysis/archive/results'
JUDGES = {'claude-sonnet-4.6':'Sonnet', 'gemini-3-flash-preview':'Gemini',
          'gpt-4o':'GPT-4o', 'gpt-5.4':'GPT-5.4', 'deepseek-v3.2':'DeepSeek',
          'qwen3.5-9b':'Qwen'}
KEY = ('task', 'language', 'evaluator', 'framework', 'repeat')


def key(record):
    return tuple(str(record[x]) for x in KEY)


def extract(directory):
    rows = []
    for path in sorted(directory.glob('repeat_*/*/*/MetaGPT/judgment/MetaGPT/agent_as_a_judge/gray_box/*.json')):
        rep, judge, lang = path.relative_to(directory).parts[:3]
        record = json.loads(path.read_text(encoding='utf8'))
        req, stats = record['requirements'], record['judge_stats']
        assert len(req) >= len(stats) > 0 and record['name'] == path.stem
        for i,(r, s) in enumerate(zip(req, stats)):
            assert int(r.get('requirement_id',i)) == int(s.get('requirement_index',i))
        rows.append([path.stem, lang, JUDGES[judge], 'MetaGPT', int(rep.split('_')[1]),
                     sum(bool(s.get('satisfied')) for s in stats), len(stats), len(req)])
    assert len(rows) == 1440
    with (OUT/'repeat_counts.csv').open('w', encoding='utf8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow([*KEY, 'satisfied', 'total', 'expected'])
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path)
    args=parser.parse_args()
    if args.runs:
        extract(args.runs)
    with (BASE/'replication_scores.csv').open(encoding='utf8') as f:
        records = list(csv.DictReader(f))
    with (OUT/'repeat_counts.csv').open(encoding='utf8') as f:
        counts = list(csv.DictReader(f))
    final = {key(row): row for row in records}
    assert len(final) == len(records) == len(counts) == 1440
    assert set(final) == {key(row) for row in counts}
    # Use the frozen selection. Re-sorting tied counts can change the IDs.
    selected = dict(zip('51 06 45 08 41 49 16 24 23 55'.split(), (3, 5, 6, 6, 7, 7, 7, 7, 7, 14)))
    ids = Counter(row['task'].split('_')[0] for row in counts)
    assert ids == Counter({task: 144 for task in selected})
    assert all(int(r['expected']) == selected[r['task'].split('_')[0]] for r in counts)
    assert sum(int(r['expected']) for r in counts) == 9936
    assert sum(int(r['total']) for r in counts) == 9935
    mismatches = Counter()
    for row in counts:
        expected = 100*int(row['satisfied'])/int(row['total'])
        if abs(expected - float(final[key(row)]['score'])) > 1e-9:
            mismatches[row['evaluator']] += 1
    logs = defaultdict(list)
    for file in sorted(BASE.glob('replication_metadata*.jsonl')):
        for line in file.read_text(encoding='utf8').splitlines():
            r = json.loads(line)
            assert r['temperature'] == 0.0 and r['top_p'] == 0.9
            assert not r['seed_sent_to_provider']
            logs[key(r)].append(r)
    assert set(logs) <= final.keys()
    matches = sum(any(abs(r['score'] - float(final[k]['score'])) <= 1e-9
                      and str(r['seed']) == final[k]['seed'] for r in rows)
                  for k, rows in logs.items())
    incomplete = [row for row in counts if row['total'] != row['expected']]
    assert len(incomplete) == 1 and incomplete[0]['expected'] == '3' and incomplete[0]['total'] == '2'
    result = dict(incomplete_records=incomplete, final_cells=len(final), verdict_counts_match=len(final)-sum(mismatches.values()),
                  count_mismatches_by_judge=dict(mismatches), metadata_rows=sum(map(len,logs.values())),
                  keys_with_metadata=len(logs), keys_with_matching_score_and_recorded_seed=matches,
                  keys_with_multiple_distinct_logged_scores=sum(
                      len({r['score'] for r in rows}) > 1 for rows in logs.values()))
    print(json.dumps(result,indent=2))
    (OUT/'repeat_summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    assert not mismatches


if __name__ == '__main__':
    main()
