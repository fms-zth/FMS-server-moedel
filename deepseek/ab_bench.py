#!/usr/bin/env python3
"""Paired SGLang benchmark client for BW1101 A/B/C comparison.

Design goals:
  * deterministic token IDs per group/request (seed + explicit prefix_base),
    identical across configurations (A/B/C);
  * unique first token per request and per group -> no accidental radix-cache
    prefix sharing (unless kind == "cache" probe);
  * client-side streaming metrics + server meta_info fields;
  * flush_cache between warmup and formal, and between formal repeats;
  * bounded per-request / per-group timeouts; never hangs;
  * retains request hashes, per-request latencies/token arrivals, errors.

This file is deliberately standalone (aiohttp + numpy + orjson optional).
"""
import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone, timedelta

import aiohttp
import numpy as np

try:
    import orjson
    loads = orjson.loads
except Exception:  # pragma: no cover
    loads = json.loads

TZ = timezone(timedelta(hours=8))
VOCAB = 128000
TOKEN_LO = 100
TOKEN_HI = 127000
ALGO_DESC = (
    "input_ids[0] = 1000 + prefix_base + request_index (unique prefix per request/group); "
    "input_ids[1:] = numpy.random.Generator(PCG64(seed, request_index)) uniform integers in "
    f"[{TOKEN_LO},{TOKEN_HI}); sha256 over int32 little-endian token array."
)


def now_iso():
    return datetime.now(TZ).isoformat(timespec="milliseconds")


def make_input_ids(seed, prefix_base, req_idx, input_len):
    rng = np.random.Generator(np.random.PCG64([int(seed), int(req_idx)]))
    arr = rng.integers(TOKEN_LO, TOKEN_HI, size=max(0, input_len - 1), dtype=np.int32)
    first = np.array([1000 + (int(prefix_base) + int(req_idx)) % 126000], dtype=np.int32)
    ids = np.concatenate([first, arr])
    if len(ids) > input_len:
        ids = ids[:input_len]
    return ids


def hash_ids(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * p / 100.0
    lo = int(math.floor(k))
    hi = min(lo + 1, len(s) - 1)
    frac = k - lo
    return float(s[lo] * (1 - frac) + s[hi] * frac)


def summarize(vals):
    vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not vals:
        return {}
    return {
        "mean": sum(vals) / len(vals),
        "median": statistics.median(vals),
        "p90": pct(vals, 90),
        "p95": pct(vals, 95),
        "p99": pct(vals, 99),
        "min": min(vals),
        "max": max(vals),
    }


async def flush_cache(session, base_url, timeout):
    t0 = time.perf_counter()
    last_err = None
    for attempt in range(1, 5):
        try:
            async with session.post(f"{base_url}/flush_cache", timeout=aiohttp.ClientTimeout(total=timeout)) as r:
                txt = await r.text()
                return {"ok": r.status == 200, "status": r.status, "body": txt, "seconds": time.perf_counter() - t0, "attempts": attempt}
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            await asyncio.sleep(1.0)
    return {"ok": False, "status": None, "body": last_err, "seconds": time.perf_counter() - t0, "attempts": 4}


async def one_request(session, base_url, input_ids, output_len, timeout_s, group_start):
    sched_ts = time.perf_counter()
    st = time.perf_counter()
    payload = {
        "input_ids": input_ids.tolist(),
        "sampling_params": {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_new_tokens": int(output_len),
            "ignore_eos": True,
            "stream_interval": 1,
        },
        "stream": True,
        "return_logprob": False,
    }
    rec = {
        "success": False,
        "error": "",
        "client_queue_wait_s": None,
        "start_offset_s": st - group_start,
        "ttft_s": None,
        "e2e_s": None,
        "itl_s": [],
        "token_times_s": [],
        "completion_tokens": 0,
        "prompt_tokens": None,
        "cached_tokens": 0,
        "dp_rank": None,
        "finish_reason": None,
        "spec_accept_length": None,
        "spec_accept_rate": None,
        "spec_num_correct_drafts": None,
        "spec_num_proposed_drafts": None,
        "spec_verify_ct": None,
        "server_queue_time_s": None,
        "server_first_token_latency_s": None,
        "server_e2e_latency_s": None,
        "http_status": None,
        "chunks": 0,
        "text_chars": 0,
        "rid": None,
        "server_request_received_ts": None,
        "server_prefill_finished_ts": None,
        "server_request_finished_ts": None,
        "server_api_dispatch_finish_ts": None,
        "server_response_sent_ts": None,
    }
    try:
        async with session.post(
            f"{base_url}/generate", json=payload,
            timeout=aiohttp.ClientTimeout(total=timeout_s),
        ) as resp:
            rec["http_status"] = resp.status
            if resp.status != 200:
                rec["error"] = f"HTTP {resp.status}: " + (await resp.text())[:1000]
                rec["e2e_s"] = time.perf_counter() - st
                rec["client_queue_wait_s"] = st - sched_ts
                return rec
            last_comp = 0
            first_token_t = None
            last_t = None
            final_meta = {}
            async for raw in resp.content:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith(b"data:"):
                    line = line[5:].strip()
                if line == b"[DONE]":
                    break
                t = time.perf_counter()
                try:
                    data = loads(line)
                except Exception as e:
                    rec["error"] = f"json parse error: {e}"
                    continue
                rec["chunks"] += 1
                meta = data.get("meta_info") or {}
                if meta:
                    final_meta = meta
                    ct = meta.get("completion_tokens")
                    if isinstance(ct, int):
                        if first_token_t is None and ct > 0:
                            first_token_t = t
                            rec["ttft_s"] = t - st
                        if ct > last_comp:
                            # one or more tokens arrived in this chunk
                            if last_t is not None:
                                gap = t - last_t
                                n_new = ct - last_comp
                                rec["itl_s"].extend([gap / n_new] * n_new)
                            rec["token_times_s"].extend([t - group_start] * (ct - last_comp))
                            last_comp = ct
                            last_t = t
                    if "cached_tokens" in meta and meta.get("cached_tokens") is not None:
                        rec["cached_tokens"] = max(int(rec["cached_tokens"] or 0), int(meta.get("cached_tokens") or 0))
                    if meta.get("dp_rank") is not None:
                        rec["dp_rank"] = meta.get("dp_rank")
                    if meta.get("prompt_tokens") is not None:
                        rec["prompt_tokens"] = meta.get("prompt_tokens")
                    for k in ("spec_accept_length", "spec_accept_rate", "spec_num_correct_drafts",
                              "spec_num_proposed_drafts", "spec_verify_ct"):
                        if meta.get(k) is not None:
                            rec[k] = meta.get(k)
                    if meta.get("finish_reason") is not None:
                        rec["finish_reason"] = meta.get("finish_reason")
                txt = data.get("text") or ""
                if txt:
                    rec["text_chars"] = max(rec["text_chars"], len(txt))
            rec["e2e_s"] = time.perf_counter() - st
            rec["client_queue_wait_s"] = st - sched_ts
            if final_meta:
                rec["completion_tokens"] = int(final_meta.get("completion_tokens", last_comp) or last_comp)
                rec["prompt_tokens"] = final_meta.get("prompt_tokens", rec["prompt_tokens"])
                rec["cached_tokens"] = max(int(rec["cached_tokens"] or 0), int(final_meta.get("cached_tokens") or 0))
                if rec["dp_rank"] is None and final_meta.get("dp_rank") is not None:
                    rec["dp_rank"] = final_meta.get("dp_rank")
                rec["finish_reason"] = final_meta.get("finish_reason", rec["finish_reason"])
                rec["server_queue_time_s"] = final_meta.get("queue_time")
                rec["server_first_token_latency_s"] = final_meta.get("first_token_latency")
                rec["server_e2e_latency_s"] = final_meta.get("e2e_latency")
                rec["rid"] = final_meta.get("id")
                rec["server_request_received_ts"] = final_meta.get("request_received_ts")
                rec["server_prefill_finished_ts"] = final_meta.get("prefill_finished_time")
                rec["server_request_finished_ts"] = final_meta.get("request_finished_ts")
                rec["server_api_dispatch_finish_ts"] = final_meta.get("api_server_dispatch_finish_ts")
                rec["server_response_sent_ts"] = final_meta.get("response_sent_to_client_ts")
                for k in ("spec_accept_length", "spec_accept_rate", "spec_num_correct_drafts",
                          "spec_num_proposed_drafts", "spec_verify_ct"):
                    if final_meta.get(k) is not None:
                        rec[k] = final_meta.get(k)
            # determine success: HTTP 200 + some tokens + no error; finish_reason length or stop
            if not rec["error"] and last_comp > 0:
                rec["success"] = True
            elif not rec["error"]:
                rec["error"] = "no completion tokens received"
    except asyncio.TimeoutError:
        rec["error"] = f"timeout after {timeout_s}s"
        rec["e2e_s"] = time.perf_counter() - st
        rec["client_queue_wait_s"] = st - sched_ts
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["e2e_s"] = time.perf_counter() - st
        rec["client_queue_wait_s"] = st - sched_ts
    return rec


def add_derived(rec, output_target):
    e2e = rec.get("e2e_s")
    ttft = rec.get("ttft_s")
    comp = rec.get("completion_tokens") or 0
    itl = rec.get("itl_s") or []
    rec["output_len_target"] = output_target
    rec["e2e_ms"] = (e2e * 1000.0) if e2e is not None else None
    rec["ttft_ms"] = (ttft * 1000.0) if ttft is not None else None
    if ttft is not None and e2e is not None and comp > 1:
        rec["tpot_ms"] = (e2e - ttft) * 1000.0 / (comp - 1)
    else:
        rec["tpot_ms"] = None
    rec["itl_mean_ms"] = (sum(itl) / len(itl) * 1000.0) if itl else None
    rec["itl_p90_ms"] = (pct(itl, 90) * 1000.0) if itl else None
    rec["client_queue_wait_ms"] = rec.get("client_queue_wait_s") * 1000.0 if rec.get("client_queue_wait_s") is not None else None
    rec["server_queue_time_ms"] = rec.get("server_queue_time_s") * 1000.0 if rec.get("server_queue_time_s") is not None else None
    rec["server_first_token_latency_ms"] = rec.get("server_first_token_latency_s") * 1000.0 if rec.get("server_first_token_latency_s") is not None else None
    rec["server_e2e_latency_ms"] = rec.get("server_e2e_latency_s") * 1000.0 if rec.get("server_e2e_latency_s") is not None else None
    rec["output_shortfall"] = bool(comp != output_target)
    return rec


def group_summary(records, group_start, group_end, expected_prompts, output_target):
    duration = group_end - group_start
    succ = [r for r in records if r.get("success")]
    fail = [r for r in records if not r.get("success")]
    total_out = sum(int(r.get("completion_tokens") or 0) for r in succ)
    total_in = sum(int(r.get("prompt_tokens") or 0) for r in succ)
    # token event times into steady-state metrics
    events = []
    for r in succ:
        events.extend(r.get("token_times_s") or [])
    events.sort()
    steady = {}
    if duration > 0 and events:
        lo, hi = 0.25 * duration, 0.75 * duration
        mid = [t for t in events if lo <= t <= hi]
        steady = {
            "window_s": 0.5 * duration,
            "tokens_in_middle_50pct": len(mid),
            "output_throughput_middle_50pct": len(mid) / (0.5 * duration) if duration > 0 else None,
        }
        # peak 5s sliding window over token events
        if len(events) >= 2:
            best = 0
            j = 0
            for i in range(len(events)):
                while events[i] - events[j] > 5.0:
                    j += 1
                best = max(best, i - j + 1)
            steady["peak_5s_window_tokens"] = best
            steady["peak_5s_output_throughput"] = best / 5.0
    ttfts = [r["ttft_s"] for r in succ if r.get("ttft_s") is not None]
    e2es = [r["e2e_s"] for r in succ if r.get("e2e_s") is not None]
    tpots = [r.get("tpot_ms") for r in succ if r.get("tpot_ms") is not None]
    itls = [r.get("itl_mean_ms") for r in succ if r.get("itl_mean_ms") is not None]
    itl_p90 = [r.get("itl_p90_ms") for r in succ if r.get("itl_p90_ms") is not None]
    acc = [r.get("spec_accept_length") for r in succ if r.get("spec_accept_length") is not None]
    acc_rate = [r.get("spec_accept_rate") for r in succ if r.get("spec_accept_rate") is not None]
    return {
        "expected_prompts": expected_prompts,
        "completed": len(succ),
        "failed": len(fail),
        "errors_sample": [r.get("error") for r in fail[:5]],
        "duration_s": duration,
        "request_throughput": (len(succ) / duration) if duration > 0 else None,
        "input_throughput": (total_in / duration) if duration > 0 else None,
        "output_throughput": (total_out / duration) if duration > 0 else None,
        "total_throughput": ((total_in + total_out) / duration) if duration > 0 else None,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "output_target": output_target,
        "output_shortfall_requests": sum(1 for r in succ if r.get("completion_tokens") != output_target),
        "cached_tokens_sum": sum(int(r.get("cached_tokens") or 0) for r in succ),
        "ttft_ms": summarize([v * 1000.0 for v in ttfts]),
        "e2e_ms": summarize([v * 1000.0 for v in e2es]),
        "tpot_ms": summarize(tpots),
        "itl_mean_ms": summarize(itls),
        "itl_p90_ms": summarize(itl_p90),
        "spec_accept_length": summarize(acc),
        "spec_accept_rate": summarize(acc_rate),
        "steady": steady,
        "group_start": group_start,
        "group_end": group_end,
    }


async def run_group(session, args, base_url, group, out_dir, config_id):
    gid = group["id"]
    kind = group.get("kind", "bench")
    input_len = int(group["input_len"])
    output_len = int(group["output_len"])
    seed = int(group["seed"])
    prefix_base = int(group["prefix_base"])
    gdir = os.path.join(out_dir, gid)
    os.makedirs(gdir, exist_ok=True)

    if kind == "cache":
        ids = make_input_ids(seed, prefix_base, 0, input_len)
        repeats = int(group.get("repeats", 16))
        manifest = {
            "group": group, "config_id": config_id, "algo": ALGO_DESC,
            "input_len": input_len, "output_len": output_len,
            "num_unique_requests": 1, "hashes": [hash_ids(ids)],
        }
        with open(os.path.join(gdir, "manifest.json"), "w") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        fl = await flush_cache(session, base_url, args.flush_timeout)
        records = []
        wall_start = time.time()
        group_start = time.perf_counter()
        for i in range(repeats):
            rec = await one_request(session, base_url, ids, output_len, args.request_timeout, group_start)
            rec["group_id"] = gid
            rec["config_id"] = config_id
            rec["request_index"] = i
            rec["request_hash"] = manifest["hashes"][0]
            rec["run_kind"] = "cache_probe"
            records.append(add_derived(rec, output_len))
        group_end = time.perf_counter()
        wall_end = time.time()
        summary = group_summary(records, group_start, group_end, repeats, output_len)
        summary["wall_start_epoch"] = wall_start
        summary["wall_end_epoch"] = wall_end
        summary["wall_start_iso"] = datetime.fromtimestamp(wall_start, TZ).isoformat(timespec="milliseconds")
        summary["flush_cache"] = fl
        summary["kind"] = "cache"
        with open(os.path.join(gdir, "cache_probe.jsonl"), "w") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(gdir, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"[group {gid}] cache probe repeats={repeats} ok={summary['completed']} cached_sum={summary['cached_tokens_sum']} dp_ranks={sorted({r.get('dp_rank') for r in records if r.get('dp_rank') is not None})}", flush=True)
        return summary

    nprompts = int(group["num_prompts"])
    concurrency = int(group.get("concurrency", 1))
    warmup_waves = int(group.get("warmup_requests", 0))  # 0 means use min(nprompts, concurrency) once
    formal_runs = int(group.get("formal_runs", 1))
    request_timeout = float(group.get("request_timeout", args.request_timeout))
    group_timeout = float(group.get("group_timeout", args.group_timeout))

    # build all inputs once
    all_ids = [make_input_ids(seed, prefix_base, i, input_len) for i in range(nprompts)]
    hashes = [hash_ids(x) for x in all_ids]
    manifest = {
        "group": group, "config_id": config_id, "algo": ALGO_DESC,
        "input_len": input_len, "output_len": output_len,
        "num_prompts": nprompts, "concurrency": concurrency, "seed": seed,
        "prefix_base": prefix_base,
        "prefix_tokens": [int(x[0]) for x in all_ids],
        "hashes": hashes,
        "unique_hashes": len(set(hashes)),
    }
    with open(os.path.join(gdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    async def execute(req_ids, run_kind, run_idx_meta, timeout_s):
        group_start = time.perf_counter()
        sem = asyncio.Semaphore(concurrency)
        async def worker(idx, ids):
            async with sem:
                rec = await one_request(session, base_url, ids, output_len, request_timeout, group_start)
                rec["group_id"] = gid
                rec["config_id"] = config_id
                rec["request_index"] = idx
                rec["request_hash"] = hashes[idx]
                rec["run_kind"] = run_kind
                add_derived(rec, output_len)
                return rec
        tasks = [asyncio.create_task(worker(i, ids)) for i, ids in enumerate(req_ids)]
        try:
            records = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=False), timeout=timeout_s)
        except asyncio.TimeoutError:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            records = []
        group_end = time.perf_counter()
        return records, group_start, group_end

    # warmup
    warmup_records = []
    warmup_meta = None
    if warmup_waves != 0:
        nw = min(nprompts, concurrency) if warmup_waves < 0 else warmup_waves
        nw = max(1, min(nprompts, nw))
        fl0 = await flush_cache(session, base_url, args.flush_timeout)
        w_records, w_start, w_end = await execute(all_ids[:nw], "warmup", None, min(group_timeout, request_timeout * max(1, nw) + 60))
        for r in w_records:
            r["run_kind"] = "warmup"
        warmup_records = w_records
        with open(os.path.join(gdir, "warmup.jsonl"), "w") as f:
            for r in w_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        warmup_meta = {
            "requests": nw,
            "completed": sum(1 for r in w_records if r.get("success")),
            "duration_s": w_end - w_start,
            "flush_before": fl0,
        }
        print(f"[group {gid}] warmup n={nw} ok={warmup_meta['completed']} dur={warmup_meta['duration_s']:.1f}s", flush=True)

    summaries = []
    for run_idx in range(1, formal_runs + 1):
        fl = await flush_cache(session, base_url, args.flush_timeout)
        wall_start = time.time()
        records, g_start, g_end = await execute(all_ids, f"formal{run_idx}", None, group_timeout)
        wall_end = time.time()
        # fill expected length for timeout-cancelled missing requests
        expected = nprompts
        summary = group_summary(records, g_start, g_end, expected, output_len)
        summary["kind"] = "bench"
        summary["group_id"] = gid
        summary["config_id"] = config_id
        summary["run_index"] = run_idx
        summary["input_len"] = input_len
        summary["output_len"] = output_len
        summary["concurrency"] = concurrency
        summary["seed"] = seed
        summary["prefix_base"] = prefix_base
        summary["flush_cache"] = fl
        summary["warmup"] = warmup_meta
        summary["wall_start_epoch"] = wall_start
        summary["wall_end_epoch"] = wall_end
        summary["wall_start_iso"] = datetime.fromtimestamp(wall_start, TZ).isoformat(timespec="milliseconds")
        summary["wall_end_iso"] = datetime.fromtimestamp(wall_end, TZ).isoformat(timespec="milliseconds")
        for r in records:
            r["run_index"] = run_idx
        rj = os.path.join(gdir, f"run{run_idx}.jsonl")
        with open(rj, "w") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        sj = os.path.join(gdir, f"summary_run{run_idx}.json")
        with open(sj, "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        summaries.append(summary)
        print(f"[group {gid}] formal{run_idx} ok={summary['completed']}/{expected} dur={summary['duration_s']:.1f}s out_tok={summary['total_output_tokens']} out_tput={summary['output_throughput']:.2f} ttft_mean={summary['ttft_ms'].get('mean')} tpot_mean={summary['tpot_ms'].get('mean')} accept={summary['spec_accept_length'].get('mean')}", flush=True)

    # aggregate across formal runs if >1 (mean of summary numeric fields) + retain per-run
    if len(summaries) == 1:
        agg = summaries[0]
    else:
        agg = dict(summaries[-1])
        agg["runs"] = summaries
        keys = [
            "duration_s", "request_throughput", "input_throughput", "output_throughput",
            "total_throughput", "total_input_tokens", "total_output_tokens",
            "completed", "failed", "output_shortfall_requests", "cached_tokens_sum",
        ]
        for k in keys:
            vals = [s.get(k) for s in summaries if isinstance(s.get(k), (int, float))]
            if vals:
                agg[k] = sum(vals) / len(vals)
        for k in ("ttft_ms", "e2e_ms", "tpot_ms", "itl_mean_ms", "itl_p90_ms", "spec_accept_length", "spec_accept_rate"):
            agg[k] = {stat: (sum(s[k][stat] for s in summaries if s.get(k, {}).get(stat) is not None) /
                             max(1, sum(1 for s in summaries if s.get(k, {}).get(stat) is not None)))
                      for stat in ("mean", "median", "p90", "p95", "p99")}
        agg["_aggregate"] = {"runs": len(summaries), "method": "mean of per-run numeric summaries"}
    with open(os.path.join(gdir, "summary.json"), "w") as f:
        json.dump(agg, f, ensure_ascii=False, indent=2)
    return agg


async def async_main(args):
    base_url = args.base_url.rstrip("/")
    with open(args.groups_file) as f:
        groups = json.load(f)
    if isinstance(groups, dict):
        groups = groups.get("groups") or groups.get("plan") or []
    if args.only:
        want = set(x.strip() for x in args.only.split(",") if x.strip())
        groups = [g for g in groups if g["id"] in want]
        missing = want - {g["id"] for g in groups}
        if missing:
            print(f"ERROR: unknown group ids: {sorted(missing)}", file=sys.stderr)
            return 2
    os.makedirs(args.out_dir, exist_ok=True)
    if args.dry_run:
        for g in groups:
            print(json.dumps({k: g.get(k) for k in ("id", "kind", "input_len", "output_len", "num_prompts", "concurrency", "seed", "prefix_base", "formal_runs")}, ensure_ascii=False))
        return 0
    # snapshot server_info
    si = {}
    try:
        async with aiohttp.ClientSession() as s:
            async with s.get(f"{base_url}/server_info", timeout=aiohttp.ClientTimeout(total=20)) as r:
                si = await r.json()
    except Exception as e:
        print(f"WARN: failed to snapshot /server_info: {e}", file=sys.stderr)
    with open(os.path.join(args.out_dir, "server_info_snapshot.json"), "w") as f:
        json.dump(si, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, "groups_used.json"), "w") as f:
        json.dump(groups, f, ensure_ascii=False, indent=2)
    all_summaries = []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, force_close=True, ttl_dns_cache=300)) as session:
        for g in groups:
            try:
                summ = await run_group(session, args, base_url, g, args.out_dir, args.config_id)
            except Exception as e:
                import traceback
                traceback.print_exc()
                summ = {"group_id": g.get("id"), "error": f"{type(e).__name__}: {e}"}
                print(f"[group {g.get('id')}] FAILED: {summ['error']}", flush=True)
            all_summaries.append(summ)
            # incremental combined summary
            with open(os.path.join(args.out_dir, "all_summaries.json"), "w") as f:
                json.dump(all_summaries, f, ensure_ascii=False, indent=2)
    print(f"ALL DONE groups={len(all_summaries)} out_dir={args.out_dir}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--groups-file", required=True)
    ap.add_argument("--config-id", default="A")
    ap.add_argument("--only", default="")
    ap.add_argument("--request-timeout", type=float, default=600.0)
    ap.add_argument("--group-timeout", type=float, default=2400.0)
    ap.add_argument("--flush-timeout", type=float, default=120.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    return asyncio.run(async_main(args))


if __name__ == "__main__":
    sys.exit(main())
