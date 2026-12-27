# 推理部署的镜像与启动说明

[海光 BW1100 八卡独立镜像、实测与部署](q38-bw1100-addon/README.md)（实测 BW1101，tile_tools v1）

[部署总览](../README.md) · [DeepSeek](../deepseek/README.md) · [Qwen3.8](../qwen38/README.md) · [Qwen4](../qwen4/README.md)

## 已发布的 Qwen3.8 独立优化包

[Docker Hub 标签](https://hub.docker.com/r/fengmisong/fms-qwen38-flash-next/tags?name=f67-v2-addon-b638984-d1906385e808) · [权重](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa) · [部署、检查与停止](q38-f67-addon/README.md)

仓库根目录执行 `python3 images/q38-f67-addon/deploy.py /absolute/path/to/model --pull --start`，替换模型路径。先做离线预检可在两个固定摘要均已缓存时将 `--pull --start` 换成 `--check`。脚本从上游获取固定 SGLang 底座，独立包不带权重、底座或推理入口。无需执行下方本地构建。独立包会在装配时加上修改和归属声明，使用自己的 runtime.sha256，不能与下方手动挂载模式的 15 文件摘要混用。

下方三条线的完整推理镜像只提供本地构建与离线测试方案，未公开推送。只有 Qwen3.8 核实了与历史部署一致的公开上游底座。其余底座、厂商适配和量化权重需自行取得授权。

## 镜像来源和外置权重

| 配置 | Linux amd64 运行环境 | 权重与条款 |
|---|---|---|
| `ds-c54`，8 × BW1101 | 自备 DTK 26.04 兼容推理底座，Python 3.10.12，SGLang 0.5.18、Torch 2.11.0 的厂商构建，Transformers 5.12.1，sglang-kernel 0.4.9 厂商版，Triton 3.6.0 厂商版 | 需要 DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8。未核实该转换版的公开链接或分发许可。[官方原始版本](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518)的[配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json)使用分块 FP8 和 FP4 专家，配置与索引均不匹配。原版 [MIT](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/LICENSE) 仅供溯源。 |
| `q38-f67`，8 × H20 | [lmsysorg/sglang:v1.0.0-cu130](https://hub.docker.com/r/lmsysorg/sglang/tags?name=v1.0.0-cu130)，Python 3.12.16，SGLang 1.0.0，FlashInfer 0.7.4，sgl-deep-gemm 0.2.9 | [Qwen3.8-Flash-Next 固定版本](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa)，[Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/LICENSE)。注意保留版权与许可声明、规模触发的展示要求，以及 MaaS 或 AI 工作助手业务商用单独授权和内部使用例外。 |
| `q4-b` / `q4-v11`，8 × H20 | 自备推理底座，Python 3.12.15，SGLang 0.5.23.dev54+ged6f19e，FlashInfer 0.7.1，sgl-deep-gemm 0.2.2。没有核实匹配的公开成品 | [Qwen4-35B-A3B 固定版本](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)，[Apache-2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE)，保留许可和适用的 NOTICE、变更声明。 |

两条 H20 线均见 CUDA Toolkit 13.0.3.0、Torch 2.14.1+cu130、Transformers 5.19.0、sglang-kernel 0.4.11、Triton 3.8.0、sgl-deep-ep 0.1.2.post1 和 sgl-fa3 0.1.0。需兼容驱动、NVIDIA Container Toolkit、DeepEP 通信及运行时 JIT 依赖。两款 Qwen 官方 API 均允许匿名访问。固定版本的 config.json、model.safetensors.index.json SHA-256 逐一匹配，未核对每个分片的字节。使用前请核实模型仓库中所有分片和自定义代码。Qwen4 沿用 `--trust-remote-code`，仅可使用审核过的本地文件。

[Hub 标签 API](https://hub.docker.com/v2/repositories/lmsysorg/sglang/tags/v1.0.0-cu130) 和 Docker CLI 均核对过 Qwen3.8 的 OCI 索引。下方 BASE38 固定索引，amd64 清单为 `sha256:e48aa4d5616bcd0c6e817a91625b0664148b389be8d542fc987021ac8a0a2475`，配置为 `sha256:e21b633654406e021e6c9af832ccd5a6b2b07ea083f2b1b1e11c3a59ccbf1b4d`。压缩层共 16,159,871,291 字节。公开可读不代表可以重新分发全部层。[SGLang 代码许可](https://github.com/sgl-project/sglang/blob/main/LICENSE)不能覆盖第三方二进制、驱动、厂商组件或自研补丁。

## 可选的完整镜像本地构建与检查

在本目录执行，宿主 Python ≥ 3.10。先检查可用磁盘、内存和 GPU 归属。以下命令不启动服务。

```sh
BASE38=docker.io/lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97
python3 -B -m unittest -v test_offline
python3 -B build.py "$BASE38" q38-f67
docker buildx imagetools inspect "$BASE38"
```

`build.py` 只将 Dockerfile、.dockerignore、serve.py 和 ds-c54.json 打包到内存。只有后两项进入新增层。避免在未审查目录直接执行 docker build。底座必须通过独立审查，禁止带有 ONBUILD 指令、凭据、工作目录副本、权重、请求、测试数据和缓存。该方式继承底座全部层，无法缩减现成开发镜像。公开上游镜像仅用于私下核对兼容性，发布需单独准备获准的干净推理底座。不要从训练镜像删文件后发布，不要提交或导出运行容器。

在隔离的验证机上按需选择一行执行。BASE_DS、BASE4 由使用者设置为授权推理底座的完整仓库名和 @sha256 摘要。确保本地 fms-local 对应标签空闲。

```sh
python3 -B build.py "$BASE38" q38-f67 --build
python3 -B build.py "$BASE_DS" ds-c54 --build
python3 -B build.py "$BASE4" q4 --build
```

### 外置优化文件

所有路径均相对于各自的 EXT 目录。不要将 EXT 放入构建目录。模型页提供自研补丁。完整底座、厂商代码及未授权资产需另备。`serve.py` 含权重和关键代码指纹。底座内 Python 包的实际路径要与 `run.py` 中的只读挂载目标一致。发现偏差先核实版本。

- DS 的 ds-c54 是独立配置，不能用 C53/C66 替换。可将 [DeepEP 配置](../deepseek/B/deepep.json) 复制为 EXT_DS 下的 deepep_IntraConfig.json。DS 需要 `sglang/` 下 [31 份差异文件](ds-c54.json)、`shim/deep_gemm.py`、`deepep_IntraConfig.json`、宿主 HyHAL 目录和底座内 `/opt/pd/dsv4.1-pd.sh`。逐文件挂载替代原有路径注入。底座须具备对应厂商运行时修复。单独套用前缀补丁不足以重建该环境。使用专用节点，检查设备权限、宿主 IPC 和共享内存。端口 30000 通过宿主网络仅绑定回环。
- 按 [F67 步骤](../qwen38/README.md) 应用三组补丁后，在本目录执行 `python3 prepare38.py "$TREE67" "$EXT38"`，目标目录必须尚不存在。此命令生成下列布局并自动改写 CUDA 路径。F67 v2 需要 `methods/prefix/c54/overlay/sitecustomize.py`、`methods/prefix/c54/patched/` 下 data_parallel_controller.py、io_struct.py、tokenizer_manager.py，以及 `runs/f67/overlay/` 下 serve.py 列出的 11 份文件。仅将 t61jit.py 的 CUDA 文件绝对路径改为 `/runtime/runs/f67/overlay/t61.cuh`，保留 LF，启动时校验改后摘要。不要带入其他文件。保留 request-page、64 token 页和 HiCache 52、write_back。已观察主机缓存分配约 416 GB，另需系统和工作进程余量。
- Qwen4 两个镜像配置的底座都必须已包含 [B 的分页与兼容改动](../qwen4/B/paged.patch)，运行器不会自动补齐。v11 另需 [selector.patch](../qwen4/v11/selector.patch)，SHA-256 为 `af2ea8b4767f208b025b2d66c710e47ee19f87cd11afd6f33ab8a962124ff82c`。将 PATCH 设为该文件绝对路径，在含 sglang/ 的独立 B 源码副本根目录执行 `patch --batch --fuzz=0 -p1 < "$PATCH"`，仅将 [Q4 列表](run.py) 中四个结果按 `sglang/` 相对路径放入 EXT4。两档都使用 TP8、DP1、注意力 DP8、EP8、HiCache 62 和 write_through。预留足够主机内存。两档分开测试。

### 部署

Linux 专用节点上将下列环境变量设为经过审核的绝对目录。默认仅做静态预检，不传 GPU，不联网，不拉取镜像。权重目录必须包含完整的普通文件，避免使用指向目录外的符号链接。DATA 可选，仅用于演示只读挂载已脱敏数据，服务不读取此目录，基准测试应由外部客户端执行。

```sh
python3 run.py ds-c54 fms-local:ds-c54 "$WEIGHTS_DS" --ext "$EXT_DS" --hyhal "$HYHAL"
python3 run.py q38-f67 fms-local:q38-f67 "$WEIGHTS38" --ext "$EXT38" --data "$DATA"
python3 run.py q4-b fms-local:q4 "$WEIGHTS4"
python3 run.py q4-v11 fms-local:q4 "$WEIGHTS4" --ext "$EXT4"
```

确认资源及权限后在选定命令末尾追加 `--start`。H20 两线使用专用 Docker 网络环境，容器监听所有接口，宿主只映射回环端口 30000、31786、31787。避免同网络不可信对等容器访问。缓存和 JIT 产物写到容器临时可写层，退出后删除。用 `curl -fsS "http://127.0.0.1:$PORT/health"` 检查健康，再做合成短请求和流式验证。逐个 rank 确认 F67 QOP_IMPORT、T61_QSA 及 C54 命中，确认 DS 的实际导入、前缀复用和客户端配合，核对 v11 的 qsa_exact JIT 加载和 B 对照。文件校验通过无法证明运行时优化已触发。未通过上述验收不得标记为复现成功。

## 发布前

1. 完成底座及每层授权、SBOM、敏感信息和缓存检查，独立验证推理和外置文件获取方式。对受限底座仅保留自备方案。
2. 用 [Docker Desktop 身份查询](https://docs.docker.com/reference/cli/docker/desktop/auth/status/) 在本机核对本人命名空间和[仓库写权限](https://docs.docker.com/docker-hub/repos/manage/access/)，不要保存或分享身份输出。查验凭据写入范围。只有确认目标为本人有权公开的仓库、目标标签确实不存在且有防覆盖措施，才可继续。网络错误或鉴权失败时停止。
3. 仅对通过验收的本地成品，设置 LOCAL 和全新完整标签 DEST 后依次运行 `docker tag "$LOCAL" "$DEST"`、`docker push "$DEST"`。在未登录的干净验证机执行 `docker buildx imagetools inspect "$DEST"`，将返回的摘要与 push 输出核对，再以 `docker pull "$REPO@$DIGEST"` 验证匿名拉取。记录实际链接及摘要后方可对外公布。
