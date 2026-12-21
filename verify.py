"""Offline checks. No GPU, third-party packages or network required."""
import ast
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent


def rows(name):
    with (root/name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def check(x, y, tolerance=0.00001):
    if not math.isclose(float(x), float(y), rel_tol=tolerance, abs_tol=tolerance):
        raise ValueError((x,y))


for path in root.rglob('*.json'):
    json.loads(path.read_text(encoding='utf-8'))
for path in root.rglob('*.py'):
    ast.parse(path.read_text(encoding='utf-8'))
for path in root.rglob('*.md'):
    for link in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
        if '://' not in link and not (path.parent/link.split('#')[0]).exists():
            raise FileNotFoundError(link)

requests = defaultdict(list)
for r in rows('deepseek/requests.csv'):
    requests[r['config_id'],r['group_id'],r['run_index']].append(r)
rates = defaultdict(list)
for r in rows('deepseek/rounds.csv'):
    key = r['config_id'],r['group_id']
    batch = requests.pop((*key,r['run_index']))
    check(len(batch),r['completed'])
    for src,dst in [('completion_tokens','total_output_tokens'),('prompt_tokens','total_input_tokens'),
                    ('cached_tokens','cached_tokens_sum')]:
        check(sum(int(x[src]) for x in batch), r[dst])
    rate = int(r['total_output_tokens'])/float(r['duration_s'])
    check(rate,r['output_throughput'])
    rates[key].append(rate)
check(len(requests),0)
for r in rows('deepseek/fixed.csv'):
    values = rates.pop((r['config_id'],r['group_id']))
    check(len(values),r['formal_runs'])
    check(mean(values),r['output_throughput'])
check(len(rates),0)

for name in ('B0','C53','C66'):
    results = rows(f'deepseek/{name}/batches.csv')
    check(len(results),8)
    for r in results:
        tokens = int(r.get('output_tokens', r.get('total_completion_tokens')))
        check(tokens,1024*int(r['branches']))
        check(tokens/float(r.get('batch_seconds',r.get('batch_duration_s'))),
              r.get('output_tok_s',r.get('output_tokens_per_s_actual')))
    if name != 'B0':
        for g in rows(f'deepseek/{name}/groups.csv'):
            check(mean(float(r['output_tokens_per_s_actual']) for r in results
                       if r['group']==g['group']),g['mean_tok_s'])
for name in ('qwen4/tp2','qwen4/routing','qwen4/hicache','qwen38/training','qwen38/a2'):
    for r in rows(name+'.csv'):
        if r.get('status') == 'jit_failed':
            continue
        tokens = int(r.get('tokens',r.get('output_tokens',r.get('api_tokens'))))
        check(tokens/float(r['seconds']),r.get('tps',r.get('out_tok_s',r.get('api_tps'))),0.00002)

formal = [r for r in rows('qwen4/hicache.csv') if int(r['round'])]
check(len(formal),24)
for g in rows('qwen4/comparison.csv'):
    case = g['case']
    for tag,col in [('B','B'),('V','v11'),('R','R')]:
        batch = [r for r in formal if r['tag']==tag and case in
                 ('all','P'+r['case'],'R'+r['round'])]
        rate = sum(int(r['tokens']) for r in batch)/sum(float(r['seconds']) for r in batch)
        check(rate,g[col])
    check(100*(float(g['v11'])/float(g['R'])-1),g['pct_V_to_R'])
print('OK. Checked local links, Python, JSON and measured throughput.')
