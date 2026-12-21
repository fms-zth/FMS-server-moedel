"""Render the archived settings, or run them in a prepared local runtime."""
import argparse
import json
import os
from pathlib import Path
import shlex
import socket

ROOT = Path(__file__).resolve().parent
profiles = {p.parent.relative_to(ROOT).as_posix(): p for p in ROOT.glob('*/*/args.json')}
cli = argparse.ArgumentParser()
cli.add_argument('profile', choices=sorted(profiles))
cli.add_argument('--model', required=True, type=Path)
cli.add_argument('--port', type=int, default=30000)
cli.add_argument('--runtime', type=Path, help='prepared Python import root')
cli.add_argument('--run', action='store_true')
a = cli.parse_args()
profile = profiles[a.profile]
model = a.model.resolve()
args = json.loads(profile.read_text())
env = {}
if a.runtime:
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [str(a.runtime.resolve()), os.getenv('PYTHONPATH')]))
if a.profile.startswith('deepseek/'):
    entry = os.getenv('PD_SCRIPT', '/opt/pd/dsv4.1-pd.sh')
    cmd = ['bash', entry]
    if 'CONFIG' in args:
        if profile.with_name('env.json').exists():
            env.update(json.loads(profile.with_name('env.json').read_text()))
        args[args.index('CONFIG')] = str(ROOT/'deepseek/B/deepep.json')
        env.update(SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK='256',
                   SGLANG_USE_AITER='0', SGLANG_USE_FP8_W8A8_MOE='1',
                   SGLANG_USE_DEEPGEMM_MOE='1', SGLANG_RAGGED_VERIFY_MODE='static',
                   MOE_RUNNER_BACKEND='deep_gemm', ATTN_DP_SIZE='')
    if any(' ' in word for word in args):
        cli.error('PD wrapper requires paths without spaces')
    env.update(PD_MODE='null', PRESET='custom', PORT=str(a.port), MODEL_PATH=str(model),
               CONTEXT_LENGTH='1048576', DSPARK='1', DSPARK_DRAFT_TOKENS='6',
               MEGAMOE='0', EXTRA_ARGS=' '.join(args),
               CHUNKED_PREFILL_SIZE=args[args.index('--chunked-prefill-size')+1],
               MAX_RUNNING_REQUESTS=args[args.index('--max-running-requests')+1],
               CUDA_GRAPH_MAX_BS=args[args.index('--cuda-graph-max-bs-decode')+1])
else:
    args[args.index('MODEL')] = str(model)
    args[args.index('--port')+1] = str(a.port)
    cmd = args
    if a.profile.startswith('qwen4/'):
        env['GLOO_SOCKET_IFNAME'] = 'lo'
    if a.profile in ('qwen38/C54','qwen38/F64','qwen38/F67'):
        env.update(Q38_C54_OVERLAY='1', SGLANG_C54_MODE='request-page',
                   SGLANG_C54_AUDIT='1', SGLANG_C54_PAGE_TOKENS='64')
    if a.profile in ('qwen38/F64','qwen38/F67'):
        env.update(QOP_ENABLE='1', QOP_DIR=str(a.runtime.resolve() if a.runtime else 'RUNTIME'))
print(shlex.join(['env', *(k+'='+v for k,v in env.items()), *cmd]), flush=True)
if a.run:
    if not (model/'config.json').is_file():
        cli.error('missing model config.json')
    if a.profile not in ('deepseek/A','deepseek/C','qwen38/A1','qwen38/B2','qwen4/TP2'):
        if not a.runtime or not a.runtime.is_dir():
            cli.error('supply --runtime with the prepared overlay or shim')
    with socket.socket() as s:
        s.bind(('127.0.0.1',a.port))
    os.execvpe(cmd[0], cmd, {**os.environ, **env})
