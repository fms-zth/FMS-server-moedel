# FMS Qwen3.8 F67 v2 launcher
import argparse
import hashlib
import importlib.metadata as meta
import json
import os
from pathlib import Path
import shlex
import shutil

parser = argparse.ArgumentParser()
parser.add_argument("--check", action="store_true")
args = parser.parse_args()
for pkg, version in {"sglang":"1.0.0", "torch":"2.14.1+cu130", "transformers":"5.19.0",
                     "sglang-kernel":"0.4.11", "flashinfer-python":"0.7.4", "sgl-deep-gemm":"0.2.9"}.items():
    if meta.version(pkg) != version:
        raise SystemExit("Dependency mismatch " + pkg)
if not shutil.which("sglang"):
    raise SystemExit("Missing sglang")
for root in ("/model", "/runtime"):
    if not os.statvfs(root).f_flag & os.ST_RDONLY:
        raise SystemExit("Mount read-only " + root)
hashes = {"/model/config.json":"889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b",
          "/model/model.safetensors.index.json":"99e815241ef03325536b0aaa4441deea45174c17fae31e10f0bb456410c590de"}
for line in Path("/runtime/runtime.sha256").read_text().splitlines():
    digest, name = line.split()
    hashes["/runtime/" + name] = digest
for name, digest in hashes.items():
    path = Path(name)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 32*1024*1024 or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise SystemExit("File mismatch " + name)
model = Path("/model")
shards = set(json.loads((model/"model.safetensors.index.json").read_bytes())["weight_map"].values())
for name in shards:
    path = (model/name).resolve()
    if not path.is_relative_to(model) or not path.is_file() or not path.stat().st_size:
        raise SystemExit("Missing or invalid shard " + name)
if not shards:
    raise SystemExit("Empty index")
cmd = json.loads(Path("/runtime/args.json").read_text())
cmd[cmd.index("MODEL")] = "/model"
cmd[cmd.index("127.0.0.1")] = "0.0.0.0"
env = os.environ.copy()
overlay = "/runtime/runs/f67/overlay"
env.update(HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", Q38_C54_OVERLAY="1",
           QOP_ENABLE="1", QOP_DIR="/runtime/runs/f67", SGLANG_C54_MODE="request-page",
           SGLANG_C54_AUDIT="1", SGLANG_C54_PAGE_TOKENS="64",
           PYTHONPATH=os.pathsep.join(filter(None,[overlay,env.get("PYTHONPATH")])))
if args.check:
    print("Read-only metadata OK, shards:", len(shards))
    print(shlex.join(cmd))
else:
    os.execvpe(cmd[0], cmd, env)
