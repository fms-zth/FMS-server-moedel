"""Exercise the release using a local model and two network-isolated CPU containers."""
import argparse
from pathlib import Path
import subprocess
import tempfile
from deploy import BASE, CPU, ADDON, extract, assemble, require, model_directory

PROBE = r"""
import glob, os, runpy, subprocess, sys
if glob.glob('/dev/nvidia*'):
    raise SystemExit("Unexpected GPU")
def intercept(exe,args,env):
    if exe!='sglang' or args[1]!='serve':
        raise ValueError("Unexpected command")
    subprocess.run([sys.executable,'-B','-c','''
import sys,pathlib,ast
from importlib._bootstrap import _find_spec
targets=set()
for path in pathlib.Path('/runtime').rglob('sitecustomize.py'):
    targets.update(n.value for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value.startswith('sglang.'))
if len(targets)!=12:
    raise ValueError("Wrong hook set")
for target in targets:
    spec=_find_spec(target,[])
    if not spec.origin.startswith('/runtime/'):
        raise ValueError("Wrong source")
    spec.loader.get_code(target)
print("Hook resolution and compilation OK",len(targets))
'''],check=True,env=env)
os.execvpe=intercept
runpy.run_path('/runtime/serve.py',run_name='__main__')
"""

cli = argparse.ArgumentParser()
cli.add_argument("model",type=Path)
args = cli.parse_args()
with tempfile.TemporaryDirectory() as d:
    tmp = Path(d)
    runtime = assemble(tmp,extract(ADDON,tmp))
    common = ["docker","run","--rm","--pull=never",*CPU,
              "--mount",f"type=bind,src={model_directory(args.model)},dst=/model,readonly",
              "--mount",f"type=bind,src={runtime},dst=/runtime,readonly","--entrypoint","python3",BASE,"-B"]
    subprocess.run(common+["-c",PROBE],check=True)
    (runtime/"runs/f67/overlay/kernel.py").write_text("corrupted")
    result = subprocess.run(common+["/runtime/serve.py","--check"],capture_output=True)
    require(result.returncode!=0 and b"File mismatch /runtime/runs/f67/overlay/kernel.py" in result.stderr,
            "Runtime corruption was not correctly detected")
    print("Corrupt temporary kernel rejected")
