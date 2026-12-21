# Qwen4-35B-A3B · 8 × H20

[总览与启动流程](../README.md) · [固定权重、镜像与依赖](../images/README.md) · [路由实验](routing.csv) · [HiCache 逐批](hicache.csv) · [候选复测](comparison.csv)

2026-12-18 至 19，节点二。SGLang 0.5.23.dev54+ged6f19e，Torch 2.14.1+cu130，FlashInfer 0.7.1。部署镜像 ID 为 `sha256:66e2ad4e4416b805e6f1e4a886d60065528d9a4915e9a917e56845413020466d`，无已确认可公开的匹配底座。BF16 权重、FP8 E4M3 索引器、FA3，NEXTN 3 步运行时解析为 EAGLE，草稿 4。请先审核本地模型代码。

## 建议沿用 B，将 v11 作为正确性候选

TP8、普通 DP1、注意力 DP8、EP8、DeepEP auto、DeepGEMM。上下文 262144，分块 8192 → 1024/rank，运行上限 128 → 16/rank。静态显存比 0.70。HiCache write_through、62/rank，主机实际约 495.73 GB。预留额外内存，注意曾出现 NVSHMEM IBGDA、NUMA 告警。单机验收无法推断跨节点结果。

从仓库根目录执行。`TREE4` 为含 sglang/ 的独立原版 Python 包副本。[B 补丁](B/paged.patch)含七参采样兼容、父预填充对齐和 QSA 页表直读。已具备 B 的环境跳过这一步。`TREE11` 是另一份 B 副本，使用独立 JIT 缓存。

```sh
git -C "$TREE4" apply --check "$PWD/qwen4/B/paged.patch"
git -C "$TREE4" apply "$PWD/qwen4/B/paged.patch"
python3 launch.py qwen4/B --model /model --runtime "$TREE4" --port 31786
git -C "$TREE11" apply --check "$PWD/qwen4/v11/selector.patch"
git -C "$TREE11" apply "$PWD/qwen4/v11/selector.patch"
python3 launch.py qwen4/v11 --model /model --runtime "$TREE11" --port 31787
python3 health.py --port 31786
/tmp/fms-client/bin/python rollout.py qwen4 --fixed-rank --port 31786
```

只选一套启动加 `--run`。就绪后检查对应端口，确认空闲，再给压测命令追加 `--run`。v11 改用 31787。回退时在干净进程恢复 B 包及其缓存，核对八个 Rank、流式输出、工具调用和短生成。历史 v11 与恢复 B 各通过 64/64 路短生成和 9/9 接口检查。

### 12 月 19 日正式交叉对照

每档热身 1 次（round=0，不计），正式两轮，每批清缓存，输入完全配对。按题号模 8 固定 Rank，原生 n=8，温度 1、top_p 0.95、top_k 20、忽略 EOS。P1–P4 见总览，64/128/64/128 路。总有效输出除以从首个父请求提交到最后 SSE 结束的总秒数。分支延迟见 comparison.csv，TTFT 单位秒、TPOT 单位毫秒，R1/R2 为轮次，R 列为恢复 B。

|输出 tok/s|首次 B|v11|恢复 B|v11 对恢复 B|
|---|---:|---:|---:|---:|
|P1|3429.21|3760.96|3773.47|−0.33%|
|P2|3649.16|4104.18|4158.52|−1.31%|
|P3|1982.98|2149.11|2192.47|−1.98%|
|P4|2189.83|2277.13|2247.48|+1.32%|
|合并|2658.06|2861.50|2868.15|−0.23%|

对首次 B 的 +7.65% 没有在同为新进程的复测中重现，两轮分别 +0.25%、−0.70%。[v11](v11/selector.patch) 修复掩码 Top-512 临界桶超过 4096 的溢出。TP2 长请求采集的 9520 行按原可见域回放，旧核 1095 行分数错误，v11 与 CPU FP32 稳定排序参考索引差异为零。验收要求同分取小索引、相对索引升序、尾部补位正确。恰好 65536 候选的 60 行中旧核错 7 行。不能推断 TP8 实际掉分比例。

GSM8K 数值判分 v11 与恢复 B 均 1270/1319，严格格式 1257 与 1258，均无截断。长题均 15/16。独立单题工具测试在 Rank 4 预热 16384 前缀，8 路各 4 轮，B 与 v11 分别 1817/19.427、1789/18.137 token/秒，两者均完成 24 次工具调用、答对 8/8。仅单批变长，不能作为稳定增益。

## 12 月 18 日早期对照

- [TP2 DP4](tp2.csv) 原版 P1 随机采样 JIT 失败，服务可能退出。临时 [FI071](FI071/compat.patch) 对应 FlashInfer 七参接口，仅单批 64 路、峰值 63，65536 token / 54.136 秒 = 1210.57 tok/s，TTFT 27.79 秒、TPOT 22.61 ms。短探针后清缓存，未做多轮验收。
- TP8 EP8 静态比 0.85、无 HiCache。P1 自动路由两轮 693.37/629.45，固定 Rank 后 1834.94/1816.41 输出 tok/s。[页对齐](align/alignment.patch)首轮 P1–P4 合计 393216 token / 122.097 秒 = 3220.52 tok/s，384 路均命中。各档完整预热、另做短随机探针并清缓存，P1 额外复测一次。P4 实际提交 128 路。
- 后续 0.70 对照中原版和分页版各四轮合并 3185.08、3204.53 tok/s，仅 +0.61%。最低显存余量从 9013 到 16841 MiB，未证实稳定加速。不要与启用 HiCache 的交叉复测混算。

早期实验使用独立干净副本 `EARLY`。仅在对应 FlashInfer 版本应用兼容补丁。auto、fixed 的差别在客户端，fixed 与 align 加 `--fixed-rank`。以下增量不可叠加到完整 B 上。

```sh
git -C "$EARLY" apply "$PWD/qwen4/FI071/compat.patch"
python3 launch.py qwen4/FI071 --model /model --runtime "$EARLY"
python3 launch.py qwen4/auto --model /model --runtime "$EARLY"
python3 launch.py qwen4/fixed --model /model --runtime "$EARLY"
git -C "$EARLY" apply "$PWD/qwen4/align/alignment.patch"
python3 launch.py qwen4/align --model /model --runtime "$EARLY"
```
