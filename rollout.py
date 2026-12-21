"""Synthetic native n=8 batches for an isolated SGLang instance."""
import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import aiohttp
import numpy as np


async def batch(session, url, cfg, route, family):
    async with session.post(url + '/flush_cache') as res:
        res.raise_for_status()
        if 'fail' in (await res.text()).lower():
            raise RuntimeError('cache flush failed')
    payloads = []
    for i in range(cfg['num_questions']):
        rng = np.random.default_rng([20261215, int(cfg['id'][1]), i])
        ids = rng.integers(100, 120000, cfg['input_tokens']).tolist()
        ids[0] = 1000 + i
        sampling = dict(n=8, max_new_tokens=cfg['output_tokens'], ignore_eos=True,
                        temperature=0.8 if family == 'deepseek' else 1.0, top_p=0.95)
        if family != 'deepseek':
            sampling['top_k'] = 20
        req = dict(input_ids=ids, sampling_params=sampling, stream=True)
        if route:
            req['routed_dp_rank'] = i % 8
        payloads.append(json.dumps(req).encode())

    async def parent(body):
        start = perf_counter()
        first, last, counts, cached = {}, {}, {}, {}
        async with session.post(url+'/generate', data=body,
                                headers={'Content-Type':'application/json'}) as res:
            res.raise_for_status()
            async for line in res.content:
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    break
                event = json.loads(data)
                meta = event['meta_info']
                key = event.get('index', meta.get('id'))
                if meta.get('completion_tokens', 0) > 0:
                    last[key] = perf_counter()-start
                    first.setdefault(key, last[key])
                    counts[key] = meta['completion_tokens']
                    cached[key] = meta.get('cached_tokens')
                    if meta.get('prompt_tokens') != cfg['input_tokens']:
                        raise ValueError('unexpected input length')
        if len(counts) != 8 or set(counts.values()) != {cfg['output_tokens']}:
            raise ValueError('missing or short branches')
        return [(first[k],last[k],counts[k],cached[k]) for k in counts]

    start = perf_counter()
    groups = await asyncio.gather(*(parent(p) for p in payloads))
    seconds = perf_counter()-start
    rows = sum(groups, [])
    tokens = sum(r[2] for r in rows)
    return dict(case=cfg['id'], submitted=len(rows), seconds=seconds, tokens=tokens,
                tps=tokens/seconds, ttft_s=mean(r[0] for r in rows),
                e2e_s=mean(r[1] for r in rows),
                tpot_ms=mean((e-t)*1000/(n-1) for t,e,n,_ in rows),
                hits=sum(r[3]>0 for r in rows) if all(r[3] is not None for r in rows) else None)


async def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('family', choices=['deepseek','qwen38','qwen4'])
    cli.add_argument('--fixed-rank', action='store_true')
    cli.add_argument('--port', type=int, default=30000)
    cli.add_argument('--case', choices=['P1','P2','P3','P4'])
    cli.add_argument('--rounds', type=int, default=2)
    cli.add_argument('--run', action='store_true')
    args = cli.parse_args()
    plan = json.loads(Path(__file__).with_name('deepseek').joinpath('plan.json').read_text())
    cases = [p for p in plan[3:] if not args.case or p['id']==args.case]
    rounds = range(1,args.rounds+1)
    if args.family == 'deepseek':
        jobs = [(0,p) for p in plan[:3]] + [(r,p) for r in rounds for p in cases]
    else:
        jobs = [(r,p) for p in cases for r in [0,*rounds]]
    if not args.run:
        print([(r,p['id']) for r,p in jobs])
        return
    url = f'http://127.0.0.1:{args.port}'
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5400),
                                     connector=aiohttp.TCPConnector(force_close=True)) as s:
        for r,p in jobs:
            metrics = await batch(s,url,p,args.fixed_rank,args.family)
            print(json.dumps(dict(round=r, **metrics)), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
