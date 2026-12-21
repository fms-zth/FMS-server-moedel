# DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8

[总览](../README.md) · [镜像与权重](../images/README.md) · [并发与延迟全表](matrix.md)

实机 8 × BW1101，DTK 26.04，厂商 SGLang 0.5.18。历史镜像标签日期 20261126，部署镜像 ID 为 `sha256:095393846e95289310180067d72befe2259bfde11c6b80f215c470863759225d`。需授权的本地推理底座、适配源码、配套 PD 脚本和 Channel W8A8 权重。官方分块 FP8/FP4 版无法替代。镜像目录的 ds-c54 是独立的外置文件校验方案，以下 A/B/C 与 C53/C66 成绩不能归在 ds-c54 名下。

## 12 月 15 日定长服务

|配置|并行|启动分块 → 单 Rank|解码图上限 / 最大运行请求|调度系数|SBO|
|---|---|---:|---:|---:|---|
|[A](A/args.json)|TP8 DP1，EP1|8192 → 8192|64 / 128|1.0|关|
|[B](B/args.json)|TP8 DP1，注意力 DP8，EP8 + DeepEP auto|32768 → 4096|32 / 256，单 Rank 32 请求|0.3|开|
|[C](C/args.json)|TP8 DP1，EP1|4096 → 4096|32 / 256|0.3|关|

均为单机混合服务，DSPARK 草稿 6，最大上下文 1048576，静态显存比 0.85，页 256，KV FP8 E4M3。B 的普通 dp_size=1，attn_dp_size=8，独立调度与缓存、轮询分发，DP LM head 和投机路径使用对应并行配置。C 对齐一部分非拓扑参数，纯 TP 开 SBO 曾在图捕获时因空流失败。C 无法隔离所有变量。

从仓库根目录预览。B 的 `--runtime` 指向含授权 deep_gemm.py 兼容层的目录，[DeepEP 参数](B/deepep.json)已随附。`PD_SCRIPT` 默认 `/opt/pd/dsv4.1-pd.sh`，应先确认接受 MODEL_PATH、EXTRA_ARGS 和指定端口，且无共享记录路径冲突。

```sh
python3 launch.py deepseek/A --model /model
python3 launch.py deepseek/B --model /model --runtime /runtime/shim
python3 launch.py deepseek/C --model /model
/tmp/fms-client/bin/python deepseek/ab_bench.py --config-id A --groups-file deepseek/groups.json --only dec512_o256_c1 --out-dir /tmp/fms-A --dry-run
```

选一条启动命令加 `--run`，按[健康检查流程](../README.md)确认后去掉客户端 `--dry-run`。`--config-id` 只是标记，不切换服务。用 `--only` 逗号分隔组名，省略会跑全部。历史 A、B 共各 32 组，C 少 cold_200k_o64_c8。并发扫描采用相同种子、唯一前缀、温度 0、忽略 EOS。每组先清缓存，同形预热 min(请求数, 并发)，预热后及每轮前清缓存。早期 A 六组连接断开，改用短连接重跑，公开结果为成功正式轮。

- 512 → 256 和 2048 → 256 在已测并发 ≤64 时选 A，128 时 B 分别为 1442.53、688.72 tok/s。20,000 → 512 在并发 ≤16 时选 A，32、64 时选 B，64 时 B 220.02 对 A 107.90。
- 200,000 → 64 单流 TTFT 为 A 49.49 秒、B 137.37 秒，8 并发整批则为 A 394.1 秒、B 166.7 秒。不要将这些交叉区间外推到未测并发。
- [负载定义](groups.json)对应[逐请求](requests.csv)、[逐轮](rounds.csv)和[分组均值](fixed.csv)。7,150 条请求按配置、组、轮、序号复算。普通组 1 或 2 轮，吞吐取各轮比率的算术平均。缓存探针单独连续重复 16 次同一 512-token 请求，无预热，A/C 第二次、B 第九次开始命中。单输出 TPOT 留空。

### 12 月 11 日变长记录

旧 random-ids 热身 1 次、正式 1 次。标称 20k → 4096、8 请求、并发 1，TP8 与注意力 DP8 + EP8 分别 154.5 和 96.4 输出 tok/s，TTFT 均值 1706/6049 ms、TPOT 5.55/7.88 ms、E2E 15137/24258 ms。实际输入约 850–17300，均值约 9300，输出 131–3736。标称 200k → 4096、16 请求、并发 8 为 56.0/34.0 tok/s，TTFT 77946/88480 ms、TPOT 105.2/200.2 ms、E2E 244077/412186 ms。其实际长度分布和缓存未确认，单独保留。

## 12 月 15–17 日训练采样

[计划](plan.json)采用温度 0.8、top_p 0.95、n=8，先 W1–W3，再两轮 P1–P4，按批清缓存。每版 768 路、786432 输出。表内为两轮算术均值，单位输出 tok/s。

|逐批数据|P1|P2|P3|P4|GSM8K 正确 / 1319|截断|
|---|---:|---:|---:|---:|---:|---:|
|[B0](B0/batches.csv)|155.35|160.58|80.28|81.89|1282|1|
|[C53](C53/batches.csv)|1222.11|1522.27|858.67|1004.68|1283|4|
|[C66](C66/batches.csv)|1243.67|1543.07|856.60|1011.64|1279|2|

B0 用 B 的轮询拓扑，96/768 路命中。同题复用、调度与内核共同改变，不能将整表差值归给一个算子。[C53](C53/groups.csv) 保持同题路由，在同一前向复用压缩 KV，并推迟显存分档。C53 截断仍多于 B0，作为优化参照。[C66](C66/groups.csv) 继承实际预填充 Rank，只解包命中滑窗页，限定 128+512 形状用 FP8 分组缩放、32 位页内偏移和 64 位页基址。C66 八批耗时 687.422 秒，对 C53 的 693.046 秒合并吞吐高 0.82%，精度低于 B0 门槛，未上线。

以下命令需要自备已授权的 C40 完整适配副本，包含既有调度、路由、导入钩子和 shim。`DS_COPY` 指向含 overlay/src 的新副本，`DS_SITE` 指向其已配置对应 shim 的导入目录。C53 与 C66 用独立副本，后者在 C53 基础继续应用两份差异。静态显存比例 0.80，固定种子 392607000。缺少 C40 前置适配时使用 B0 对照，不要直接给原版套增量。

```sh
git -C "$DS_COPY" apply --check "$PWD/deepseek/C53/kv.patch"
git -C "$DS_COPY" apply "$PWD/deepseek/C53/kv.patch"
python3 launch.py deepseek/C53 --model /model --runtime "$DS_SITE"
# 将旧副本中含机器标识的注释规范化，与公开差异的前像一致
sed -i 's/^            # .*overlay: transparent prefix-affinity routing for n>1[.]$/            # BW1101 overlay: transparent prefix-affinity routing for n>1./' "$DS_COPY/overlay/src/sglang/srt/managers/tokenizer_manager.py"
git -C "$DS_COPY" apply --check "$PWD"/deepseek/C66/*.patch
git -C "$DS_COPY" apply "$PWD"/deepseek/C66/*.patch
python3 launch.py deepseek/C66 --model /model --runtime "$DS_SITE"
python3 launch.py deepseek/B0 --model /model --runtime /runtime/shim
/tmp/fms-client/bin/python rollout.py deepseek
```

先核对实际命中、分支完整性、撤回和截断，再在独立窗口跑完整 GSM8K。任一门槛未达，回退到不含实验钩子的 B0。
