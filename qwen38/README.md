# Qwen3.8-Flash-Next · 8 × H20

[海光 BW1100 八卡独立镜像、实测与部署](../images/q38-bw1100-addon/README.md)（实测 BW1101，tile_tools v1）

[总览与启动流程](../README.md) · [固定权重、镜像与依赖](../images/README.md) · [原生采样逐批数据](training.csv) · [工具回放](a2.csv)

2026-12-17 至 19，节点一。上游 lmsysorg/sglang:v1.0.0-cu130，SGLang 1.0.0 源码 168f85b3a1d85935da845cef2dd7fdd777329db1，BF16、上下文 262144、NEXTN 3 步、草稿 4。F64 为 HiCache 上线对照，F67 v2 在 12 月 18 日隔离验收后于 19 日上线。12 月 21 日入口已经指向后续工具流版本。本页记录历史版本。

## 使用已发布的 F67 v2

[Docker Hub 标签](https://hub.docker.com/r/fengmisong/fms-qwen38-flash-next/tags?name=f67-v2-addon-b638984-d1906385e808) · [固定权重](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa) · [依赖、摘要与停止命令](../images/q38-f67-addon/README.md)

在仓库根目录执行 `python3 images/q38-f67-addon/deploy.py /absolute/path/to/model --pull --start`。替换模型目录，确保 8 张 H20 空闲。两个固定摘要已缓存时，`python3 images/q38-f67-addon/deploy.py /absolute/path/to/model --check` 只做预检。公开包只含文本增量，自动配合官方 SGLang 底座，权重只读挂载。无需再手工应用下方补丁。此包对应历史 F67 v2，未重新做 GPU 吞吐或精度测试。

## 可选的源码复现

从仓库根目录执行。`TREE38` 为与上述版本一致的、含 sglang/ 的独立完整 Python 源码副本。A1 与 B2 使用未修改的环境。B2 为 TP8、注意力 DP8、EP8，DeepEP auto、DeepGEMM，分块 8192、运行上限 128、每 Rank 解码图 16，静态显存比 0.82。A1 为 TP8 对照。

```sh
python3 launch.py qwen38/A1 --model /model
python3 launch.py qwen38/B2 --model /model
git -C "$TREE38" apply --check "$PWD/qwen38/C54/routing.patch"
git -C "$TREE38" apply "$PWD/qwen38/C54/routing.patch"
python3 launch.py qwen38/C54 --model /model --runtime "$TREE38"
git -C "$TREE38" apply --check "$PWD/qwen38/F64/operators.patch"
git -C "$TREE38" apply "$PWD/qwen38/F64/operators.patch"
python3 launch.py qwen38/F64 --model /model --runtime "$TREE38"
```

停在目标版本，保留完整 F64 副本。`TREE67` 为另一份 F64 副本。F67 先复制现有模板，补丁只改副本和 QSA 的两个入口，保留其他 top-k 路径。

```sh
cp "$TREE67/sglang/kernels/jit/csrc/elementwise/fast_topk.cuh" "$TREE67/sglang/kernels/jit/csrc/elementwise/t61.cuh"
cp "$TREE67/sglang/kernels/ops/attention/fast_topk.py" "$TREE67/sglang/srt/layers/attention/qsa/t61jit.py"
git -C "$TREE67" apply --check "$PWD/qwen38/F67/masked.patch"
git -C "$TREE67" apply "$PWD/qwen38/F67/masked.patch"
python3 launch.py qwen38/F67 --model /model --runtime "$TREE67"
/tmp/fms-client/bin/python rollout.py qwen38 --case P1
```

选择启动命令追加 `--run`，按总览检查，确认有独占权限后给压测命令加 `--run`。B2 配合 `--fixed-rank`，C54、F64、F67 保留服务端继承路由。直接源码模式用 PYTHONPATH，镜像挂载模式用 [prepare38.py](../images/prepare38.py) 将 15 份外置文件按导入钩子布局打包。F64/F67 增加 DeepEP 调度、BF16 MoE 对齐、线性注意力及状态写回、稀疏注意力处理，启用 HiCache 52/rank、kernel、page_first、write_back。主机缓存实分约 416 GB，须另留进程和系统空间。

## 12 月 17 日原生 n=8

|配置|正式轮|P1|P2|P3|P4|
|---|---:|---:|---:|---:|---:|
|[A1](A1/args.json)|1|562.46|—|—|—|
|[B2](B2/args.json) 客户端按题绑 Rank|1|953.48|1412.14|725.61|272.94|
|同实例关闭继承|1|1345.25|1431.79|725.72|277.01|
|仅继承预填充 Rank|1|1348.17|1415.20|725.36|277.14|
|[C54](C54/routing.patch) 继承并对齐 64 token 页|2|2568.55|3348.54|1783.70|1947.96|

表内输出 tok/s 按总输出除总秒数。21 批 1984 路、2031616 token，热身和 8K 探针另计，历史逐批清缓存状态未在汇总中保留。P4 提交 128 路，单纯继承峰值 64，页对齐达 128，但最低显存余量仅 161 和 217 MiB。另有 n=1 客户端前缀补测 128 路，1769.998 tok/s，不能并入原生 n=8。该表未验证长期稳定性和任务质量。

## 12 月 18 日 A2 与正确性

[逐批补充统计](a2-timing.csv)来自历史 A2 的请求起止事件、API 用量和运行队列采样，仅保留汇总。每批 8 题 × 8 路 × 4 轮独立流式 Messages，每批 256 请求，首轮共享 16384 token 后分叉，首轮缓存为零，尾轮总长约 32K。预制历史和 192 次等待计入墙钟，主机命中及撤回均为零。每条轨迹四次调用实际输入依次为 16439、21382、26325、31268 token，包含预制历史。按调用计平均输入为 6106496 / 256 = 23853.5 token，平均输出为 a2.csv 的 api_tokens / 256。单次 E2E 按同题、同路、同轮的结束和提交时间之差求均值，峰值按各采样时刻八个 Rank 的运行请求数求和后取最大值。无完整预热计数。每版两批交叉运行， API 输出长度可变，单批有提前终止。组/h = 8 × 3600 / 批秒数，API tok/s 按 API 计数，区别于服务端计数。

|版本|两批组/h|合并组/h|合并 API tok/s|TTFT P95 秒|
|---|---|---:|---:|---|
|[F64](F64/operators.patch)|120.21 / 124.54|122.33|1066.98|41.284 / 41.474|
|[F67 v2](F67/masked.patch)|122.76 / 123.17|122.96|1073.73|41.563 / 41.697|

相差约 +0.51%，两轮方向相反，不能视为稳定提速或自主工具闭环。F67 在可见域用四轮 GPU 直方图找阈值，以掩码和前缀计数按相对索引稳定处理同分，去掉 4096 候选表。构造误选从 36/160 降到 0/160，极端混批约 121–125 µs，对照约 48 µs。131400 token 合成输入抽样 48 行真实分数，两版均正确，未证实历史掉分。

完整回答口径 IFBench 宽松门槛 79.3%，F64 70/79、F67 72/84，RealWorldQA 门槛 86.5%，分别 83/93、86/95。计入截断后 F67 为 72/100 和 86/100。真实长文各 17/24，可控题 23/24 和 24/24，工具链均 8/8。上线只做小样，曾有 logits 并发写告警。核对各 Rank 的 T61_QSA、验证和草稿扩展、工具参数和短输出。异常时恢复独立 F64 副本及原缓存目录。
