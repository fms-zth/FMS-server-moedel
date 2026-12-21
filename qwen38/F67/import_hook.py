import os,sys,importlib.util
from pathlib import Path
base=Path(__file__).resolve().parent
c54=base.parents[2]/'methods/prefix/c54/overlay/sitecustomize.py'
spec=importlib.util.spec_from_file_location('_c54hooks',c54)
spec.loader.exec_module(importlib.util.module_from_spec(spec))
class Private:
 @staticmethod
 def find_spec(fullname,path=None,target=None):
  if fullname in ['sglang.srt.layers.attention.qsa.kernel','sglang.srt.layers.attention.qsa.qsa_indexer','sglang.srt.layers.attention.qsa.t61jit','sglang.srt.layers.moe.token_dispatcher.deepep', 'sglang.srt.layers.moe.moe_runner.deep_gemm', 'sglang.srt.layers.attention.qwen_sparse_attn_backend', 'sglang.srt.layers.attention.qsa.sparse_attn', 'sglang.kernels.ops.mamba.mamba_state_scatter_triton', 'sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent']:
   source=base/(fullname.split('.')[-1]+'.py')
   print('QOP_IMPORT',fullname,source,file=sys.stderr,flush=True)
   return importlib.util.spec_from_file_location(fullname,source)
if os.getenv('QOP_ENABLE')=='1': sys.meta_path.insert(0,Private)
if "sglang.srt.layers.moe.moe_runner.deep_gemm" in ['sglang.srt.layers.moe.token_dispatcher.deepep', 'sglang.srt.layers.moe.moe_runner.deep_gemm', 'sglang.srt.layers.attention.qwen_sparse_attn_backend', 'sglang.srt.layers.attention.qsa.sparse_attn', 'sglang.kernels.ops.mamba.mamba_state_scatter_triton', 'sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent']: sys.path[:]=[x for x in sys.path if Path(x).resolve()!=base]
