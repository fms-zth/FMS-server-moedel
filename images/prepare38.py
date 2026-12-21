"""Pack just the reviewed F67 files from the patched Qwen3.8 Python tree."""
import argparse
from pathlib import Path
import shutil

cli = argparse.ArgumentParser()
cli.add_argument('python_root', type=Path)
cli.add_argument('ext', type=Path)
a = cli.parse_args()
src = a.python_root/'sglang'
assets = Path(__file__).resolve().parents[1]/'qwen38'
a.ext.mkdir(parents=True,exist_ok=False)
c54 = a.ext/'methods/prefix/c54'
f67 = a.ext/'runs/f67/overlay'
for d in (c54/'patched', c54/'overlay', f67):
    d.mkdir(parents=True)
for name in ('data_parallel_controller.py','io_struct.py','tokenizer_manager.py'):
    shutil.copyfile(src/'srt/managers'/name,c54/'patched'/name)
shutil.copyfile(assets/'C54/import_hook.py',c54/'overlay/sitecustomize.py')
shutil.copyfile(assets/'F67/import_hook.py',f67/'sitecustomize.py')
for name in [
    'srt/layers/attention/qsa/kernel.py',
    'srt/layers/attention/qsa/qsa_indexer.py',
    'kernels/jit/csrc/elementwise/t61.cuh',
    'srt/layers/moe/moe_runner/deep_gemm.py',
    'srt/layers/moe/token_dispatcher/deepep.py',
    'kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py',
    'kernels/ops/mamba/mamba_state_scatter_triton.py',
    'srt/layers/attention/qwen_sparse_attn_backend.py',
    'srt/layers/attention/qsa/sparse_attn.py',
]:
    shutil.copyfile(src/name, f67/Path(name).name)
jit = (src/'srt/layers/attention/qsa/t61jit.py').read_bytes()
(f67/'t61jit.py').write_bytes(jit.replace(b'elementwise/t61.cuh', b'/runtime/runs/f67/overlay/t61.cuh'))
