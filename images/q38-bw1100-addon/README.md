# Qwen3.8-Flash-Next · 海光 BW1100 八卡部署

硬件记录为 **8 × BW1101**（gfx938，每卡 147440 MiB，驱动 6.4.0-V1.7.0c）。BW1100 用作检索名。其他卡型需单独验证。发布版为 **tile_tools v1**。下方吞吐来自 2026-12-24 的父版 tile，修复版只做过工具验收。

[总览](../../README.md) · [镜像目录](../README.md) · [H20 独立方案](../../qwen38/README.md) · [GitHub Release](https://github.com/fms-zth/FMS-server-moedel/releases/tag/q38-bw1100-tile-tools-v1) · [下载 OCI 增量镜像](https://github.com/fms-zth/FMS-server-moedel/releases/download/q38-bw1100-tile-tools-v1/q38-bw1100-tile-tools-v1.oci.tar)

## 启动

在独占的 Linux amd64 服务器安装 Python 3.10+、本机 Docker Engine 与 runc，确认双 NUMA 节点按卡序 00001111 排列，驱动提供 /dev/kfd、/dev/mkfd、/dev/dri 和 /opt/hyhal。预留 128 GiB 共享内存额度、模型和编译缓存空间。仅在可信隔离节点执行，容器使用 host 网络、SYS_NICE 和无限 memlock。确认 30000 端口与八卡空闲。

自行按许可准备 [Qwen 官方快照 812d96e](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa)，只用可信目录，启动含 --trust-remote-code。将路径换成含完整文件的目录，符号链接目标须在挂载内可访问。在仓库根目录执行：

~~~sh
python3 images/q38-bw1100-addon/deploy.py /absolute/path/to/model --pull --start
~~~

脚本从 GitHub 获取增量，逐字节对照本地源码构建结果并验证摘要。只读挂载增量与 /model，核验 10 个非分片文件（包括 chat_template.jinja、tokenizer、配置和索引）及全部 131 个分片存在且非空。首次可追加 --full 按[清单](payload/weights.json)逐片读盘验 SHA256。历史模型使用默认 Hugging Face 模板，内容格式 openai，默认开启思考。请勿替换成其他模板。

进程在临时容器内复制 SGLang，校验补丁前后摘要，在本地用 hipcc 为 gfx938 编译 radix.so、order.so 并查验导出符号。源码和权重保持外置，停止后容器可写层删除。底座已缓存时可省略 --pull。把 --start 换成 --check 可先在不透传设备、断网的容器内执行装配和编译。离线时另加 --archive /path/to/q38-bw1100-tile-tools-v1.oci.tar。

服务监听 127.0.0.1:30000。等待八组进程就绪，在同机另一终端核验健康、并行与图配置，并发送一次真实的非思考算术生成，校验答案和输出计数。

~~~sh
python3 health.py --port 30000
python3 images/q38-bw1100-addon/smoke.py
~~~

只用启动终端打印的 Stop this instance 命令按本次容器 ID 停止。恢复时重新启动此前验证过的独立版本，不修改底座或复用上次的临时目录。

## 固定运行环境

- 海光官方底座 harbor.sourcefind.cn:5443/hcu/admin/base/sglang:0.5.18-ubuntu22.04-dtk26041-py3.10。部署按 manifest 固定为 sha256:a19a5f25ef700c8fc8f830402eb23dd698a21fc3de49b3652c78391ad177bdd7。对应 config 为 sha256:5accde555f616e20a44bb382999815728a4398856dc4cd43c02aad5fbdeb0e7a。请自行遵循上游条款。
- Python 3.10.12、SGLang 0.5.18、Torch 2.11.0、Triton 3.6.0、AITER 0.1.7、LightOP 0.6.0、Transformers 5.12.1、tokenizers 0.22.2、xgrammar 0.2.1。沿用底座 DTK 构建及动态库路径，无需在线 pip 安装。
- [启动参数与环境变量](payload/launch.json)固定 TP8、注意力 DP8、EP8、PP1、BF16、FP8 E4M3 KV、上下文 262144、页 64、全局 chunk 16384（server_info 每组 2048）、静态显存比例 0.80、运行上限 64、PLE 驻卡、禁用自定义归约和 HiCache。EAGLE 原生 MTP 3 步、top-k 1、草稿 4。主模型与草稿均用 Triton MoE。attention_backend 默认显示 fa3，实际混合 GDN 与稀疏层 QSA，采样为 PyTorch。目标验证走 full 解码图 BS 1 到 8，预填充 eager，HIP 草稿跳过 decode 和 extend 图。
- [累计补丁](payload/files.json)含 18 个已有文件的零基行区间替换和 7 个新增源文件，覆盖空闲 DP 的 mRoPE、精确 Top512、GDN、QSA 打包和 KV、MoE 排序与分块、调度及工具解析。每项为原 SHA256、目标 SHA256、编辑列表或新增文件名。归属见 [NOTICE](payload/NOTICE)。镜像仅有一层文本，无权重、厂商二进制或推理入口。

## 实测与复算

2026-12-24，父版 tile。每批清缓存，4 题同时发起，每题 8 个独立 n=1 会话，峰值 32。初始 49152 token，每轮实出 1024，保留完整历史，每两轮间追加 29 token 反馈并等待 0 到 5 秒。共 5 轮，末轮输入 53364。固定路由用从零开始的题号 q、题内序号 i 选 DP = 2 × q + floor(i / 4)，后续保持。首轮新算 394752 token，轮询为 1572864。复测请使用隔离服务与自备等长样本，记录逐路实际输出、首末 token 时间和整批墙钟。原题、随机轨迹及响应不公开，无法逐 token 重放。

|路由|批数|实出 token|墙钟 s|整机 tok/s|首轮 TTFT s|后四轮单路 tok/s|
|---|---:|---:|---:|---:|---:|---:|
|固定，同题分两组|2|327680|350.152894|935.82|19.324|38.357|
|轮询|1|163840|201.574769|812.80|37.186|40.667|

[逐批](batches.csv)固定路由两次独立冷启动分别为 921.92 和 950.14 tok/s。合并取实出总量除以从首发到最后完成的墙钟之和，含调度和等待。[逐轮](turns.csv)中 ttft 为平均首字秒数，decode 为各路 1023 除以首末 token 间隔秒数后取均值，recomputed 为新算 token 数。相同样本量下分别平均首轮和后四轮。不同协议与 H20 数据不可直接横比。父版同实例另测 GSM8K 126/128，long48 47/48，未完成独立 HF 数值一致性验收。

**tile_tools** 保持相同启动脚本，只改 5 个接口与解析文件。修复流式多调用的参数尾部顺序，支持 OpenAI 的 parallel_tool_calls=false 和 Anthropic 的 tool_choice.disable_parallel_tool_use=true。历史分片顺序验收 1187/1187，真实模型 56/56 场景，Anthropic 61 次与 OpenAI 53 次共 114 次 HTTP 请求。未复测吞吐或上述两项精度。

## 镜像核验与重建

[SHA256SUMS](SHA256SUMS) 固定归档。OCI manifest 为 sha256:4db74737613b894351f19614685cfe66d94395a08ba41f415d50353be37d4a45。使用与 Release 同标签的仓库源码，在 Linux 执行：

~~~sh
cd images/q38-bw1100-addon
python3 -B test_offline.py
python3 -B deploy.py --verify
python3 -B build.py
sha256sum -c SHA256SUMS
python3 -B deploy.py --verify --archive q38-bw1100-tile-tools-v1.oci.tar
~~~

发布前已对照原安装文件在内存还原 25 个文件，与运行快照逐字节比对，并核对启动参数、环境、模型元数据和分片路径。本次未在新容器编译 HIP、启动八卡、发送生成请求或重新压测。历史验收不代表公开包已完成端到端验收。
