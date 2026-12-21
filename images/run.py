"""Host-side Docker launcher. Defaults to preflight with no GPU allocation."""
import argparse
import json
import subprocess
from pathlib import Path

Q4 = ["kernels/ops/attention/qsa_exact.py", "kernels/jit/csrc/elementwise/qsa_exact.cuh",
      "srt/layers/attention/qsa/kernel.py", "srt/layers/attention/qsa/qsa_indexer.py"]


def command(a):
    args = ["docker", "run", "--rm", "--init", "--pull=never"]
    if not a.start:
        args += ["--network=none"]

    def bind(src, dst):
        if src.is_symlink() or not src.exists() or any(c in str(src.resolve()) for c in ',\n"'):
            raise ValueError(f"invalid bind source: {src}")
        args.extend(["--mount", f"type=bind,src={src.resolve()},dst={dst},readonly"])

    bind(a.weights, "/model")
    if a.data:
        bind(a.data, "/data-ro")
    if a.profile == "ds-c54":
        bind(a.hyhal, "/opt/hyhal")
        bind(a.ext / "shim/deep_gemm.py", "/runtime/shim/deep_gemm.py")
        bind(a.ext / "deepep_IntraConfig.json", "/runtime/deepep_IntraConfig.json")
        for name in json.loads(Path(__file__).with_name("ds-c54.json").read_bytes()):
            bind(a.ext / "sglang" / name, "/usr/local/lib/python3.10/dist-packages/sglang/" + name)
        if a.start:
            args += ["--ipc=host", "--network=host"]
            for dev in ("kfd", "mkfd", "dri", "infiniband"):
                args.append("--device=/dev/" + dev)
    else:
        if a.profile == "q38-f67":
            bind(a.ext / "runs/f67/overlay", "/runtime/runs/f67/overlay")
            bind(a.ext / "methods/prefix/c54/overlay", "/runtime/methods/prefix/c54/overlay")
            bind(a.ext / "methods/prefix/c54/patched", "/runtime/methods/prefix/c54/patched")
        if a.profile == "q4-v11":
            for name in Q4:
                bind(a.ext / "sglang" / name, "/sgl-workspace/sglang/python/sglang/" + name)
        if a.start:
            port = {"q38-f67": 30000, "q4-b": 31786, "q4-v11": 31787}[a.profile]
            args += ["--gpus", "8", "--shm-size", "64g" if a.profile == "q38-f67" else "128g",
                     "-p", f"127.0.0.1:{port}:{port}"]
    args += [a.image, a.profile]
    if not a.start:
        args.append("--check")
    return args


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["ds-c54", "q38-f67", "q4-b", "q4-v11"])
    parser.add_argument("image")
    parser.add_argument("weights", type=Path)
    parser.add_argument("--ext", type=Path)
    parser.add_argument("--hyhal", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--start", action="store_true")
    a = parser.parse_args()
    if a.image.startswith("-") or (a.profile != "q4-b" and not a.ext) or (a.profile == "ds-c54" and not a.hyhal):
        parser.error("check image name, --ext and --hyhal")
    subprocess.run(command(a), check=True)
