"""F67 v2. Use only with a local Linux Docker daemon and trusted release files."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess as sp
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
BASE = "docker.io/lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97"
ADDON = "docker.io/fengmisong/fms-qwen38-flash-next@sha256:d1906385e808cad65f35f199aba35d0c9e52e568da990416dd56a40183037121"
PATCHES = ["C54/routing", "F64/operators", "F67/masked"]
CPU = ["--network=none","--runtime=runc","--cpus=0.5","--memory=1g","--read-only"]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sums(raw):
    return {n:d for d,n in (line.split() for line in raw.decode().splitlines())}


def docker(*args):
    return sp.check_output(["docker",*args])


def unpack(raw, names):
    files = {}
    dirs = {str(p) for n in names for p in PurePosixPath(n).parents}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        for m in tar:
            n = m.name.removeprefix("./")
            if m.isdir() and n in dirs | {""}:
                continue
            require(n in names and n not in files and m.isfile() and m.size < 4000000,
                    "Unexpected archive member " + n)
            files[n] = tar.extractfile(m).read()
    require(set(files) == set(names), "Incomplete archive")
    return files


def verify(files):
    manifest = (HERE/"SHA256SUMS").read_bytes()
    expected = {"bundle/"+k:v for k,v in sums(manifest).items()}
    expected["bundle/SHA256SUMS"] = sha(manifest)
    require(expected == {k:sha(v) for k,v in files.items()}, "Bundle digest mismatch")


def inspect_image(ref):
    return json.loads(docker("image","inspect",ref))[0]


def extract(ref, dest):
    info = inspect_image(ref)
    require(info["Architecture"]=="amd64" and info["Os"]=="linux" and
            len(info["RootFS"]["Layers"])==1 and info["Size"] < 1000000 and
            not any(info["Config"].get(x) for x in ("Entrypoint","Cmd","Volumes")),
            "Expected a single-layer data-only bundle")
    cid = docker("create","--pull=never","--runtime=runc","--network=none",info["Id"],"/unused").decode().strip()
    try:
        raw = docker("cp",cid+":/bundle","-")
    finally:
        docker("rm",cid)
    names = {"bundle/"+n for n in sums((HERE/"SHA256SUMS").read_bytes())}
    files = unpack(raw, names | {"bundle/SHA256SUMS"})
    verify(files)
    for n, data in files.items():
        path = dest/n
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(data)
    return dest/"bundle"


def assemble(tmp, bundle):
    tree, runtime = tmp/"tree", tmp/"runtime"
    patches = [bundle/"qwen38"/(n+".patch") for n in PATCHES]
    names = {line[6:] for p in patches for line in p.read_text().splitlines()
             if line.startswith("+++ b/") and "/t61" not in line}
    templates = {"kernels/jit/csrc/elementwise/fast_topk.cuh":"kernels/jit/csrc/elementwise/t61.cuh",
                 "kernels/ops/attention/fast_topk.py":"srt/layers/attention/qsa/t61jit.py"}
    names.update("sglang/"+n for n in templates)
    raw = docker("run","--rm","--pull=never",*CPU,"--entrypoint","tar",BASE,
                 "-C","/sgl-workspace/sglang/python","-cf","-",*sorted(names))
    for n, data in unpack(raw,names).items():
        (tree/n).parent.mkdir(parents=True,exist_ok=True)
        (tree/n).write_bytes(data)
    for src, dst in templates.items():
        shutil.copyfile(tree/"sglang"/src,tree/"sglang"/dst)
    for patch in patches:
        sp.run(["git","apply",str(patch)],cwd=tree,check=True)
    sp.run([sys.executable,"-I","-B",bundle/"images/prepare38.py",tree,runtime],check=True)
    checks = sums((bundle/"runtime.sha256").read_bytes())
    for p in runtime.rglob("*"):
        if not p.is_file():
            continue
        prefix = b"// " if p.suffix==".cuh" else b"# "
        data = (prefix+b"FMS F67 v2 modifications and runtime integration (b638984)\n"+
                prefix+b"This software contains source code provided by NVIDIA Corporation.\n"+p.read_bytes())
        require(checks.pop(str(p.relative_to(runtime)),None)==sha(data),"Wrong runtime " + p.name)
        p.write_bytes(data)
    require(not checks,"Missing runtime files")
    for name in ("runtime.sha256","serve.py","qwen38/F67/args.json"):
        shutil.copyfile(bundle/name,runtime/Path(name).name)
    return runtime


def model_directory(path):
    model = path.resolve(strict=True)
    require(model.is_dir() and model != Path("/") and
            not any(c in str(model) for c in ',\n\r"'), "Invalid model directory")
    return model


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("model",type=Path)
    cli.add_argument("--local-addon",help="Use a trusted local build with matching payload")
    cli.add_argument("--pull",action="store_true",help="Fetch pinned artifacts before assembly")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true",help="Offline CPU check and argument preview")
    mode.add_argument("--start",action="store_true",help="Check first, then start on eight GPUs")
    a = cli.parse_args()
    model = model_directory(a.model)
    require(not (a.pull and a.check),"--check is offline. Pull the pinned images separately.")
    ref = a.local_addon or ADDON
    require(not ref.startswith("-"), "Invalid image name")
    if a.pull:
        for image in ([BASE] if a.local_addon else [ADDON,BASE]):
            sp.run(["docker","pull","--platform=linux/amd64",image],check=True)
    base = inspect_image(BASE)
    require(base["Architecture"]=="amd64" and base["Os"]=="linux","Wrong base platform")
    with tempfile.TemporaryDirectory(prefix="f67-") as name:
        tmp = Path(name)
        runtime = assemble(tmp,extract(ref,tmp))
        common = ["docker","run","--rm","--pull=never","--mount",f"type=bind,src={model},dst=/model,readonly",
                  "--mount",f"type=bind,src={runtime},dst=/runtime,readonly"]
        cmd = [BASE,"python3","-B","/runtime/serve.py"]
        cidfile = tmp / "service.cid"
        start = common + ["--cidfile", str(cidfile), "--gpus","8","--shm-size=64g","-p","127.0.0.1:30000:30000",*cmd]
        sp.run(common+CPU+cmd+["--check"],check=True)
        print("GPU preview (temporary paths):",shlex.join(start),flush=True)
        if a.start:
            # The ID file is private to this invocation. Never stop by port or image.
            print('Stop this instance: docker stop --time 120 "$(cat ' +
                  shlex.quote(str(cidfile)) + ')"', flush=True)
            sp.run(start,check=True)


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,tarfile.TarError,sp.CalledProcessError) as e:
        sys.exit("Deployment stopped: "+str(e))
