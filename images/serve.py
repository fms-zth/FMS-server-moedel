"""Offline launch guard. Only run with trusted, reviewed runtime mounts."""
import argparse
import hashlib
import importlib.metadata as meta
import importlib.util
import json
import os
from pathlib import Path

MODELS = {
    "ds": ("0.5.18+dtk2604.torch2110.2610301644.g625914.dpskv4",
           "2.11.0+dtk2604.2609291046.ge12687", "5.12.1",
           "bf59661d6ac7dec425bc66d77ce5a96ffa444eb6073c246fd6942d9a993639f7",
           "d192419054e76f7b8085b988943f15f0823acbafb14783c765796f1acf788709"),
    "q38": ("1.0.0", "2.14.1+cu130", "5.19.0",
            "889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b",
            "99e815241ef03325536b0aaa4441deea45174c17fae31e10f0bb456410c590de"),
    "q4": ("0.5.23.dev54+ged6f19e", "2.14.1+cu130", "5.19.0",
           "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
           "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"),
}
MODEL = Path("/model")
EXT = Path("/runtime")


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def verify(path, digest):
    require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
            f"missing or changed: {path}")


def validate_weights(root, config_hash, index_hash):
    verify(root / "config.json", config_hash)
    index = root / "model.safetensors.index.json"
    verify(index, index_hash)
    shards = set(json.loads(index.read_bytes())["weight_map"].values())
    require(shards, "empty index")
    for name in shards:
        path = (root / name).resolve()
        require(path.is_relative_to(root.resolve()) and path.is_file() and path.stat().st_size,
                "missing, external or empty shard")


def launch(profile, base):
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    paths = []
    if profile == "ds-c54":
        pd = Path("/opt/pd/dsv4.1-pd.sh")
        verify(pd, "7831d1386c785015184d7c7f515bf9db460b951007ddba3bf58e6b449703ed22")
        verify(EXT / "shim/deep_gemm.py", "52e5132bcc7a6d7a9ae7d63e3bc371ea6c89b14c9ab3f2db2f2e550a1c354626")
        verify(EXT / "deepep_IntraConfig.json", "01083df4f181feae8e8da0d49dcd28b0944c10bca6fc1b7f273cb9e45ef85c25")
        for name, digest in json.loads(Path(__file__).with_name("ds-c54.json").read_bytes()).items():
            verify(base / name, digest)
        paths.append("/runtime/shim")
        env.update(MODEL_PATH="/model", PORT="30000", PD_MODE="null", PRESET="custom",
                   DSPARK="1", DSPARK_DRAFT_TOKENS="6", MEGAMOE="0", ATTN_DP_SIZE="",
                   CONTEXT_LENGTH="1048576", CHUNKED_PREFILL_SIZE="32768",
                   MAX_RUNNING_REQUESTS="256", CUDA_GRAPH_MAX_BS="32", RECORD_ROOT="/tmp/records",
                   MOE_RUNNER_BACKEND="deep_gemm", SGLANG_USE_AITER="0",
                   SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK="256",
                   SGLANG_USE_FP8_W8A8_MOE="1", SGLANG_USE_DEEPGEMM_MOE="1",
                   SGLANG_RAGGED_VERIFY_MODE="static", EXTRA_ARGS=(
                       "--attn-dp-size 8 --enable-dp-lm-head --ep-size 8 --moe-a2a-backend deepep "
                       "--moe-runner-backend deep_gemm --deepep-config /runtime/deepep_IntraConfig.json "
                       "--deepep-mode auto --speculative-moe-a2a-backend deepep "
                       "--speculative-moe-runner-backend deep_gemm --chunked-prefill-size 32768 "
                       "--max-running-requests 256 --cuda-graph-max-bs 32 --enable-single-batch-overlap "
                       "--enable-dp-attention-local-control-broadcast --random-seed 392607000 --host 127.0.0.1"))
        cmd = ["bash", str(pd)]
    else:
        common = """--model-path /model --host 0.0.0.0 --dtype bfloat16 --context-length 262144
        --chunked-prefill-size 8192 --speculative-algorithm NEXTN --speculative-num-steps 3
        --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --attn-dp-size 8
        --max-running-requests 128 --cuda-graph-max-bs-decode 16 --moe-a2a-backend deepep
        --moe-runner-backend deep_gemm --deepep-mode auto --speculative-moe-a2a-backend deepep
        --speculative-moe-runner-backend deep_gemm --disable-prefill-cuda-graph
        --enable-hierarchical-cache""".split()
        if profile == "q38-f67":
            f67 = EXT / "runs/f67/overlay"
            c54 = EXT / "methods/prefix/c54"
            verify(c54 / "overlay/sitecustomize.py", "e3e95c18338ba68139138805e4811982f60dc23f1da07c182de3dd0316e42b90")
            for file, digest in {
                "data_parallel_controller.py": "a7257a90126158544380040ba87257019bc58d8039cd2914e5688018afbc0a59",
                "io_struct.py": "8affa3750beecfc7d8701fecdd9e3fb43c2d7688638c4c8912e52e10074abc3a",
                "tokenizer_manager.py": "7c6b67e44a10a1fadd171b22f5740a0f83cabf4bf871692158ba3b51b45fda2d",
            }.items():
                verify(c54 / "patched" / file, digest)
            for file, digest in {
                "kernel.py": "80c9d2aca4a4c46a4364dbfcb9018a2354f7cb7e945e3845bb9b8443e9e79f24",
                "qsa_indexer.py": "c7fd82ae57cf9ca5673f2953f93b616823a228e59d6035a483b046d0661400d4",
                "t61.cuh": "43e4682971c3ab2ca5d37af70eab97a36c12cda7c9402572eaca86ef4225c092",
                "sitecustomize.py": "6ab6f81da938e26c40f75996ced5409e8c424ecd19a5a57be5556d4d6159522a",
                "deep_gemm.py": "a1250651952eeff4237fe0a1ae58c4ecbba6569f50757e032bb2062fd74db16e",
                "deepep.py": "dfcc1ba281ae1209fcadf9ba866d25d596c8ec5d0ce7e384e42da0564ee7cd6d",
                "fused_sigmoid_gating_recurrent.py": "8ff78386236b6227a9c015155c32b2ddfdae40d9aa4d86a35524186b3c461b4a",
                "mamba_state_scatter_triton.py": "adaffa46c02dabf995a16d1caf884f4fae77421c5831cfc247dc711ed4fdc2fe",
                "qwen_sparse_attn_backend.py": "105c1abee8fd28e030db165bec9701d1dda33bcb3629a0b276e5badc3d473b0c",
                "sparse_attn.py": "ba3f1f35f0942f9e66ddc5c35e5408ffc4ee52d2178f3132abd39c1e70423cc8",
            }.items():
                verify(f67 / file, digest)
            verify(f67 / "t61jit.py", "e243b6ff3822bd5a6414ed40386fbe82f73942f3cd5f831bd619f2dc12baa677")
            require((f67 / "t61.cuh").as_posix() in (f67 / "t61jit.py").read_text(), "relocate t61jit.py")
            paths.append(f67.as_posix())
            env.update(Q38_C54_OVERLAY="1", QOP_ENABLE="1", QOP_DIR=str(f67.parent),
                       SGLANG_C54_MODE="request-page", SGLANG_C54_AUDIT="1", SGLANG_C54_PAGE_TOKENS="64")
            cmd = ["sglang", "serve"] + common + """--served-model-name Qwen3.8-Flash-Next
            --port 30000 --tp 8 --ep 8 --kv-cache-dtype bfloat16 --qsa-indexer-dtype bfloat16
            --mem-fraction-static 0.82 --enable-multimodal --reasoning-parser auto
            --tool-call-parser auto --no-ple-offload-embedding --deepep-dispatcher-output-dtype bf16
            --max-mamba-cache-size 640 --hicache-size 52 --hicache-io-backend kernel
            --hicache-mem-layout page_first --hicache-write-policy write_back --random-seed 1001120938""".split()
        else:
            qsa = base / "srt/layers/attention/qsa"
            env.update(GLOO_SOCKET_IFNAME="lo")
            if profile == "q4-v11":
                verify(qsa / "kernel.py", "e4ea4985133253c91e3f008df6117f00f38381c320989400a3ff7fec84fcbcd6")
                verify(qsa / "qsa_indexer.py", "98b1004bda955f3f17b508250d5e349801129d86fd7acfc0cc06b21bf3434ea0")
                verify(base / "kernels/ops/attention/qsa_exact.py", "8ec06e478b6e2b258eb416a3595de5d280961a41af49493a4417595d9d46a2ae")
                verify(base / "kernels/jit/csrc/elementwise/qsa_exact.cuh", "978da19ef4344ccf823e0b026f2aba7333a6fdc6f5fbe98ee8b19a8ae35175e0")
            else:
                verify(qsa / "kernel.py", "b01ec6d172bf76022e9bd35c662e2551c434ad9f691304904b3e6912a3a295e9")
                verify(qsa / "qsa_indexer.py", "c6d546c12c32aa2e1fa0005834488a0d441fc709ae7d0b0c4c85fbe8be297f82")
            cmd = ["python3", "-u", "-m", "sglang.launch_server"] + common + [
                "--port", "31787" if profile == "q4-v11" else "31786"] + """
            --trust-remote-code --served-model-name Qwen4-35B-A3B --tp-size 8 --dp-size 1 --ep-size 8
            --load-balance-method total_tokens --kv-cache-dtype auto --qsa-indexer-dtype fp8_e4m3
            --attention-backend fa3 --linear-attn-prefill-backend flashinfer
            --linear-attn-decode-backend flashinfer --mem-fraction-static 0.70 --enable-metrics
            --enable-cache-report --hicache-size 62 --tool-call-parser qwen3_coder
            --reasoning-parser qwen3 --hicache-write-policy write_through""".split()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, paths + [env.get("PYTHONPATH")]))
    return cmd, env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["ds-c54", "q38-f67", "q4-b", "q4-v11"])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    key = args.profile.split("-")[0]
    sg, torch, transformers, config, index = MODELS[key]
    versions = {"sglang": sg, "torch": torch, "transformers": transformers}
    if key != "ds":
        versions.update({"sglang-kernel": "0.4.11", "flashinfer-python": "0.7.4" if key == "q38" else "0.7.1"})
    for pkg, expected in versions.items():
        require(meta.version(pkg) == expected, f"wrong version: {pkg}")
    validate_weights(MODEL, config, index)
    base = Path(importlib.util.find_spec("sglang").origin).parent
    cmd, env = launch(args.profile, base)
    if args.check:
        print("Static preflight passed. No GPU, JIT or server test performed.")
        return
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
