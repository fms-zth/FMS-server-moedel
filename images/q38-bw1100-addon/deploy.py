"""Deploy a verified data-only OCI layer with a digest-pinned vendor base."""
import argparse
import io
from pathlib import Path
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

from build import ARCHIVE, FILES, ROOT, TAG, build, sha

BASE = 'harbor.sourcefind.cn:5443/hcu/admin/base/sglang@sha256:a19a5f25ef700c8fc8f830402eb23dd698a21fc3de49b3652c78391ad177bdd7'
URL = f'https://github.com/fms-zth/FMS-server-moedel/releases/download/{TAG}/{ARCHIVE}'


def unpack(data, dest):
    expected, manifest, layer = build()
    if sha(data) != (ROOT/'SHA256SUMS').read_text().split()[0] or data != expected:
        raise ValueError('Archive SHA256 or source mismatch')
    with tarfile.open(fileobj=io.BytesIO(data)) as outer:
        raw = outer.extractfile('blobs/' + layer.replace(':', '/')).read()
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        for name in FILES:
            (dest/name).write_bytes(tar.extractfile('addon/' + name).read())
    print('Verified', manifest, flush=True)


def command(model, folder, start=False, full=False):
    cmd = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc',
           '--mount', f'type=bind,src={model},dst=/model,readonly',
           '--mount', f'type=bind,src={folder},dst=/addon,readonly',
           '--mount', 'type=bind,src=/opt/hyhal,dst=/opt/hyhal,readonly']
    if start:
        cmd += ['--network=host', '--shm-size=128g', '--ulimit=memlock=-1:-1',
                '--cap-add=SYS_NICE', '--cidfile', str(folder.parent/'cid'),
                '--device=/dev/kfd', '--device=/dev/mkfd', '--device=/dev/dri']
    else:
        cmd += ['--network=none']
    cmd += ['--entrypoint=python3', BASE, '-B', '/addon/serve.py']
    if full:
        cmd.append('--full')
    if start:
        cmd.append('--start')
    return cmd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path, nargs='?')
    parser.add_argument('--archive', type=Path, help='Use a local OCI archive')
    parser.add_argument('--pull', action='store_true', help='Fetch vendor base')
    parser.add_argument('--full', action='store_true', help='Hash every weight shard')
    mode = parser.add_mutually_exclusive_group(required=True)
    for action in ['verify', 'check', 'start']:
        mode.add_argument('--' + action, action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / 'addon'
        folder.mkdir()
        if args.archive:
            data = args.archive.read_bytes()
        else:
            with urlopen(URL, timeout=120) as response:
                data = response.read(2**20)
        unpack(data, folder)
        if args.verify:
            return
        if not args.model or not args.model.is_dir() or ',' in str(args.model.resolve()):
            parser.error('Expected a model directory without commas')
        if args.pull:
            subprocess.run(['docker', 'pull', BASE], check=True)
        if args.start:
            print(f'Stop this instance: docker stop --time 120 "$(cat {tmp}/cid)"', flush=True)
        subprocess.run(command(args.model.resolve(), folder, args.start, args.full), check=True)


if __name__ == '__main__':
    main()
