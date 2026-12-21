# 八卡 SGLang 部署与性能实测

## Qwen3.8-Flash-Next 一键部署

[Docker Hub · F67 v2 独立优化包](https://hub.docker.com/r/fengmisong/fms-qwen38-flash-next/tags?name=f67-v2-addon-b638984-d1906385e808) · [固定权重](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa) · [拉取摘要、预检与停止](images/q38-f67-addon/README.md)

准备 Linux amd64、Python 3.10+、Git、本机 Docker Engine、NVIDIA Container Toolkit 和独占的 8 张 H20。将路径换成完整本地权重目录，在仓库根目录运行。脚本按摘要从 Docker Hub 拉取公开优化包和 lmsysorg 的 SGLang 底座，装配后只读挂载权重和优化文件。优化包只有文本，不能单独推理。底座本地约 56 GB，另留模型和 JIT 缓存空间。HiCache 历史占用约 416 GB 主机内存，另需系统和进程余量。

```sh
python3 images/q38-f67-addon/deploy.py /absolute/path/to/model --pull --start
```

两个镜像已按摘要缓存时，可先运行 `python3 images/q38-f67-addon/deploy.py /absolute/path/to/model --check`，无需 GPU。启动后另开终端执行 `curl -fsS http://127.0.0.1:30000/health`。只用本次启动终端打印的 `Stop this instance` 命令停止对应容器。下表是历史部署实测，发布包仅完成 CPU 装配和预检。

## 按负载选配置

以下是 2026 年 12 月独立机器上的历史结果，时间按北京时间。吞吐统一写明口径，不能跨表排名。

|模型与复现入口|硬件|先试哪个配置|关键证据|
|---|---|---|---|
|[DeepSeek-V4.1-Flash-1017 Channel FP8 W8A8](deepseek/README.md)|8 × BW1101，约 144 GiB/卡|低并发 A，长输入批处理 B，训练采样保留 B0|[31 组定长扫描](deepseek/matrix.md)中，20,000 → 512、并发 32，A 105.31、B 201.56 输出 tok/s|
|[Qwen3.8-Flash-Next](qwen38/README.md)|8 × H20，节点一|原版 B2 对照，F67 v2 为历史上线版|[A2 固定回放](qwen38/a2.csv) F64 122.33、F67 122.96 组/h，未证实稳定提速|
|[Qwen4-35B-A3B](qwen4/README.md)|8 × H20，节点二|B 作为常驻对照，v11 修复掩码选块|[同配置交叉复测](qwen4/comparison.csv)恢复 B 2868.15、v11 2861.50 输出 tok/s，差 −0.23%|

## 手动复现与其他模型

1. 看[镜像、权重、依赖和许可来源](images/README.md)。两台 H20 每卡 97871 MiB，驱动 580.126.09。仅 Qwen3.8 有与现场匹配的公开上游镜像。已发布 F67 v2 独立优化包。其余完整推理镜像仅提供本地构建方案。DeepSeek 需另备转换权重，两款 Qwen 仅核对配置与分片索引。指纹见 [serve.py](images/serve.py)。
2. 选择一个模型页，准备独立 Linux 八卡环境。`launch.py` 用于已配好依赖的容器内，`images/run.py` 是另一条 Docker 挂载路径。先核对源码版本，在**独立完整副本**应用补丁，保留原版和独立 JIT 缓存。只有差异文件不足以充当 Python 包。用 `python3 -c 'import sglang; print(sglang.__file__)'` 核对导入位置。不要混装两个模型的同名补丁。
3. 从仓库根目录执行。以下命令只做离线检查或预览。服务端沿用相应运行时，压测客户端另用 Python 3.12 虚拟环境。

```sh
python3 verify.py
python3 launch.py qwen38/B2 --model /model
python3 -m venv /tmp/fms-client
/tmp/fms-client/bin/python -m pip install -r requirements.txt
/tmp/fms-client/bin/python rollout.py qwen4 --case P1 --fixed-rank
```

4. 仅在授权的空闲节点，确认模型文件可受信任、端口和显存可用后给选定启动命令追加 `--run`。默认绑定回环 30000，可用 `--port` 修改。另一终端执行 `python3 health.py --port 30000`，按模型页核对并行、分块、缓存、各 Rank 就绪和 JIT 日志。空字段表示该版本未返回此键。健康检查不能代替正确性测试。
5. 压测会清空缓存并发送大量请求，仅用于独占测试服务。`rollout.py` 追加 `--run` 才会执行。DeepSeek 定长客户端须显式用 `--dry-run` 预览。用全新输出目录，保留本地日志且不要上传原始记录。异常时停止提交，等在途请求清空，结束本次前台服务。另起干净进程，用未打补丁的副本或模型页指定的对照版、独立缓存重新启动并复验。

## 如何读数

- 定长服务扫描采用 n=1。训练采样是推理端同步生成，原生 n=8，每题一个父请求，P1/P2/P3/P4 分别为 8/16/8/16 题，共提交 64/128/64/128 路。P1、P2 每题输入 64512，P3、P4 输入 130048，每路输出 1024。批计时含预填充和生成，预热与清缓存排除。题数、提交路数和实际峰值分别看。多轮工具回放另计。
- 输出 tok/s 为有效生成 token 数除以批墙钟秒，输入 tok/s 按输入计，总 tok/s 按两者之和计。TTFT 从请求提交到首个输出，TPOT 通常为首末 token 时间差除以输出数减一，E2E 为单请求或分支端到端耗时。延迟单位和分位数见列名，整批秒数不能代替单路 E2E。缺列、空值和横线表示未测、不适用或缺少可公开数据。
- [复算程序](verify.py)核对逐请求计数、逐轮及汇总吞吐、JSON、Python 和本地链接。公开客户端用合成 token，覆盖负载形状。历史评测语料、回放工具轨迹、服务日志和权重未随附，无法保证逐 token 重现。先核对实际输入、输出、命中和错误数，再比较性能。
- 各补丁基于所列 SGLang 或适配分支，只包含本次改动和应用所需的上下文。涉及 DeepEP、FlashInfer、Triton 和厂商实现的依赖仍按各自条款获取。未对第三方资产另行授权。
