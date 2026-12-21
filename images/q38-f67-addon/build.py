"""Build from pinned git blobs plus reviewed files next to this script."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REV = "b6389845cdf5d5e4285ee3a0b8e15e92fb286643"
BLOBS = ("qwen38/C54/routing.patch qwen38/F64/operators.patch qwen38/F67/masked.patch "
         "qwen38/C54/import_hook.py qwen38/F67/import_hook.py qwen38/F67/args.json "
         "images/prepare38.py").split()
LOCAL = "LICENSE.sglang NOTICE serve.py runtime.sha256".split()


def payload(repo):
    data = {n:subprocess.check_output(["git","-C",str(repo),"show",REV+":"+n]) for n in BLOBS}
    data.update({n:(HERE/n).read_bytes() for n in LOCAL})
    return data


def manifest(data):
    return "".join(hashlib.sha256(data[n]).hexdigest()+"  "+n+"\n" for n in sorted(data)).encode()


def build():
    cli = argparse.ArgumentParser()
    cli.add_argument("repo", type=Path)
    cli.add_argument("tag")
    args = cli.parse_args()
    data = payload(args.repo)
    if manifest(data) != (HERE/"SHA256SUMS").read_bytes():
        raise SystemExit("Unexpected bundle contents")
    with tempfile.TemporaryDirectory() as tmp:
        ctx = Path(tmp)
        (ctx/"Dockerfile").write_bytes((HERE/"Dockerfile").read_bytes())
        data["SHA256SUMS"] = manifest(data)
        for name, blob in data.items():
            p = ctx/"bundle"/name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(blob)
        for p in ctx.rglob("*"):
            p.chmod(0o755 if p.is_dir() else 0o644)
            os.utime(p,(1797897600,1797897600))
        subprocess.run(["docker","buildx","build","--network=none","--platform=linux/amd64",
                        "--provenance=false","--sbom=false","--no-cache","--load",
                        "--build-arg","SOURCE_DATE_EPOCH=1797897600","-t",args.tag,tmp],check=True)


if __name__ == "__main__":
    build()
