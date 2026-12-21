"""Audit a small scratch image without running it. Pass --release for published bytes."""
import argparse
import io
import json
import re
import tarfile
from deploy import ADDON, HERE, docker, inspect_image, require, sha, sums, unpack, verify


def audit(ref, release):
    info = inspect_image(ref)
    require(info["Size"] < 1000000 and len(info["RootFS"]["Layers"])==1,"Wrong image size or layer count")
    raw = docker("image","save",ref)
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        def blob(descriptor):
            digest = descriptor["digest"].split(":")[1]
            data = tar.extractfile("blobs/sha256/"+digest).read()
            require(sha(data)==digest and len(data)==descriptor["size"],"Blob checksum mismatch")
            return data
        entries = json.load(tar.extractfile("index.json"))["manifests"]
        require(len(entries)==1,"Expected a single manifest")
        if release:
            require(entries[0]["digest"]==ADDON.split("@")[1],"Wrong release digest")
        manifest = json.loads(blob(entries[0]))
        config = json.loads(blob(manifest["config"]))
        require(len(manifest["layers"])==1 and config["architecture"]=="amd64" and
                config["os"]=="linux" and not config["config"].get("Cmd") and
                not config["config"].get("Entrypoint"),"Not a scratch data image")
        layer = blob(manifest["layers"][0])
        names = {"bundle/"+n for n in sums((HERE/"SHA256SUMS").read_bytes())}
        files = unpack(layer,names|{"bundle/SHA256SUMS"})
        verify(files)
        for n, data in files.items():
            data.decode("utf8")
            require(not re.search(rb'/(home|mnt|data|root|sgl-workspace/sglang)/|AKIA[A-Z0-9]{16}|(?:hf_|ghp_|dckr_pat_)[A-Za-z0-9]{20,}|BEGIN .*PRIVATE KEY|[a-z0-9]+-[a-z]{2}-[0-9]+-debug|\x00',data),n)
            print(n,len(data))
        print(entries[0]["digest"],manifest["layers"][0],"payload bytes",sum(map(len,files.values())))
        for change in ("tampered", "missing", "extra"):
            bad = files.copy()
            if change=="tampered":
                bad["bundle/qwen38/F67/masked.patch"] += b"x"
            elif change=="missing":
                del bad["bundle/serve.py"]
            else:
                bad["bundle/unexpected"] = b"x"
            try:
                verify(bad)
            except ValueError:
                print("Rejected:",change)
            else:
                raise RuntimeError("Accepted "+change)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("image",nargs="?",default=ADDON)
    cli.add_argument("--release",action="store_true")
    a = cli.parse_args()
    audit(a.image,a.release)
