"""Create a closed Docker context in memory. Build only on explicit request."""
import argparse
import io
from pathlib import Path
import re
import subprocess
import tarfile

FILES = ("Dockerfile", ".dockerignore", "serve.py", "ds-c54.json")


def context():
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as output:
        for name in FILES:
            source = Path(__file__).with_name(name)
            if source.is_symlink() or not source.is_file() or source.stat().st_size > 65536:
                raise ValueError(name)
            data = source.read_bytes()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            output.addfile(info, io.BytesIO(data))
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", help="authorized registry/repository@sha256:...")
    parser.add_argument("local_tag", choices=["ds-c54", "q38-f67", "q4"])
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9._:/-]+@sha256:[a-f0-9]{64}", args.base):
        parser.error("digest-pinned base required")
    data = context()
    print("Context:", *FILES, len(data), "bytes")
    if args.build:
        subprocess.run(["docker", "build", "--network=none", "--platform=linux/amd64",
                        "--build-arg", "BASE=" + args.base, "--tag", "fms-local:" + args.local_tag,
                        "-"], input=data, check=True)
