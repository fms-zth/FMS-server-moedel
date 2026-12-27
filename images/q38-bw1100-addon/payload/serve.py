"""Assemble in the disposable container. No writes to model or base package."""
import ctypes
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / (name + '.json')).read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def transform(name, original, spec):
    before, after, edits = spec
    require(hashlib.sha256(original).hexdigest() == before, 'Wrong base ' + name)
    if isinstance(edits, str):
        result = (HERE / edits).read_bytes()
    else:
        lines = original.decode().splitlines(True)
        for start, stop, addition in reversed(edits):
            lines[start:stop] = [addition]
        result = ''.join(lines).encode()
    require(hashlib.sha256(result).hexdigest() == after, 'Wrong result ' + name)
    if name.endswith('.py'):
        compile(result, name, 'exec')
    return result


def model_check(root, full=False):
    weights = read('weights')
    shards = set(json.loads((root / 'model.safetensors.index.json').read_bytes())['weight_map'].values())
    require(len(shards) == 131 and shards == {n for n in weights if n.endswith('.safetensors')}, 'Wrong shards')
    for name, digest in weights.items():
        path = root / name
        require(path.is_file() and path.stat().st_size > 0, name)
        if full or name not in shards:
            h = hashlib.sha256()
            with path.open('rb') as f:
                for part in iter(lambda: f.read(8388608), b''):
                    h.update(part)
            require(h.hexdigest() == digest, 'Wrong model file ' + name)


def main():
    model_check(Path('/model'), '--full' in sys.argv)
    cfg = read('launch')
    os.environ.update(cfg['env'])
    for key, version in {'sglang':'0.5.18', 'torch':'2.11.0', 'transformers':'5.12.1',
                         'triton':'3.6.0', 'aiter':'0.1.7', 'lightop':'0.6.0',
                         'xgrammar':'0.2.1', 'tokenizers':'0.22.2'}.items():
        require(md.version(key).split('+')[0] == version, key)
    root = Path(tempfile.mkdtemp())
    shutil.copytree(md.distribution('sglang').locate_file('sglang'), root / 'sglang',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name, spec in read('files').items():
        path = root / name
        path.write_bytes(transform(name, path.read_bytes() if path.exists() else b'', spec))
        if path.suffix == '.hip':
            lib = path.with_suffix('.so')
            subprocess.run(['hipcc', '-O3', '--offload-arch=gfx938', '-fPIC', '-shared',
                            str(path), '-o', str(lib)], check=True)
            getattr(ctypes.CDLL(str(lib)), 'launch' if path.stem == 'radix' else 'launch_align')
    os.chdir(root)
    os.environ['PYTHONPATH'] = str(root)
    subprocess.run(['python3', '-B', '-c', 'import importlib.util as u,os,sys; '
                    'sys.exit(u.find_spec("sglang").origin != os.getcwd()+"/sglang/__init__.py")'], check=True)
    print('Assembly OK', flush=True)
    if '--start' in sys.argv:
        os.execvp(cfg['args'][0], cfg['args'])


if __name__ == '__main__':
    main()
