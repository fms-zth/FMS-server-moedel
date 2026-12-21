# Qwen3.8-Flash-Next F67 v2 独立优化包

[Docker Hub 公开版本](https://hub.docker.com/r/fengmisong/fms-qwen38-flash-next/tags?name=f67-v2-addon-b638984-d1906385e808) `docker.io/fengmisong/fms-qwen38-flash-next:f67-v2-addon-b638984-d1906385e808`

这是一个只存放文本文件的单层 OCI 镜像，没有入口和推理环境，不能单独运行。用户直接从 lmsysorg 获取固定版本的 SGLang。脚本在本机从中读取补丁所需源码，按 C54、F64、F67 的顺序应用补丁，再只读挂载组装好的文件。无需下载 FMS 的完整推理镜像。模型始终外置。

[部署总览](../../README.md) · [历史实测与源码复现](../../qwen38/README.md) · [其他镜像方案](../README.md)

## 一条命令启动

从仓库根目录执行。请先把下列示例路径换成包含 config.json、model.safetensors.index.json 和全部权重分片的可信本地模型目录。使用 [Qwen3.8-Flash-Next 固定版本](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa)，另行遵守其许可。不要在繁忙服务器上执行启动命令。

```sh
python3 images/q38-f67-addon/deploy.py /absolute/path/to/model --pull --start
```

需要 Linux amd64、本机 Docker Engine（支持 runc、按摘要拉取和容器挂载）、Python 3.10+、Git、NVIDIA Container Toolkit 和八张可独占的 H20。底座本地约 56 GB，另预留模型与编译缓存空间。历史 HiCache 占用约 416 GB 主机内存，还需给系统和工作进程留足余量。请先阅读并接受上游适用条款。只在可信主机和隔离的容器网络环境中启动，端口 30000 映射至宿主 127.0.0.1，同网络容器仍可能访问服务。

脚本先拉取固定摘要并做 CPU 预检，通过后才在前台启动。参数包括 TP8、EP8、注意力 DP8、BF16、262144 上下文、NEXTN 三步、HiCache 52 和 write_back。模型和运行时目录均只读，容器可写层用于临时缓存，私有共享内存 64 GiB。退出后自动删除容器和临时目录。准备好后可在另一终端执行 `curl -fsS http://127.0.0.1:30000/health`。已缓存两个固定引用时可省去 `--pull`。

## 验证和停止

在独占节点上确认端口 30000 和八张 GPU 均空闲。不要停掉其他服务来释放端口。启动终端保持运行，另开终端从仓库根目录执行以下检查，确认端口对应本次容器，服务已就绪，TP、注意力 DP 和 EP 均为 8，上下文为 262144，HiCache 为 52。

```sh
curl -fsS http://127.0.0.1:30000/health
python3 health.py --port 30000
```

停止时请复制本次前台终端中 `Stop this instance` 后的完整命令。它通过 `--cidfile` 在专用临时目录中记录新容器的 ID，按这个 ID 执行 `docker stop --time 120`。不要按端口、镜像名或模糊匹配停止容器。进程退出后临时路径失效。Docker 端口冲突时启动会失败，不会替换已有容器。

## 先预览，离线验证

两份摘要已缓存时，可直接从仓库根目录运行以下命令。

```sh
python3 images/q38-f67-addon/deploy.py /absolute/path/to/model --check
```

发布核验在 H20 主机匿名按摘要取回优化包，使用固定底座完成 15 文件一致性、六项依赖、131 个分片路径与非空检查、启动预览、12 个模块的导入定位和源码编译，并验证损坏副本会被拒绝。未逐片验签，未执行八卡服务、CUDA JIT 或新吞吐测试。


首次联网准备可单独执行以下命令。底座已缓存相同摘要时不必重复拉取。

```sh
docker pull --platform linux/amd64 docker.io/fengmisong/fms-qwen38-flash-next@sha256:d1906385e808cad65f35f199aba35d0c9e52e568da990416dd56a40183037121
docker pull --platform linux/amd64 docker.io/lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97
```

下列命令从仓库根目录切换到发布工具目录，使用本地缓存且均不启动服务。后续源码复建也在该目录执行。当前目录内的脚本和 SHA256SUMS 必须来自同一可信版本。

```sh
cd images/q38-f67-addon
python3 verify.py --release
python3 deploy.py /absolute/path/to/model --check
python3 test_offline.py /absolute/path/to/model
```

- verify.py 检查 OCI 清单、配置和单层摘要，逐项比对文件白名单与外部 SHA256SUMS，并模拟篡改、缺失和多余文件。需启用支持 OCI 格式 docker image save 的容器镜像存储。
- --check 禁止与 --pull 组合。它用 docker create 和 docker cp 提取包，绝不启动包容器。用 runc、无网络、只读根目录、0.5 核和 1 GiB 内存读取底座代码与检查启动参数。校验装配后 15 份文件、六项依赖、模型配置和索引摘要，仅检查分片路径与文件大小，不校验权重内容。预览命令含随检查结束而失效的临时路径，正式启动请使用 --start。
- test_offline.py 额外检查两个导入钩子能定位并编译 12 个目标模块，故意改坏临时副本中的 kernel.py 并确认拒绝启动。没有执行 CUDA JIT、真实推理、吞吐或质量测试。
- 任何校验失败均非零退出。镜像不存在时先按上面的摘要拉取。若补丁、工具版本、文件或模型不匹配，请恢复固定版本并检查 Git 换行设置，不要跳过校验。若 Docker 无权挂载，检查本机路径、访问权限及 SELinux 设置。不要把模型挂载改成可写。

## 版本与内容

- linux/amd64，公开单清单 `sha256:d1906385e808cad65f35f199aba35d0c9e52e568da990416dd56a40183037121`。唯一 gzip 层 `sha256:df038f2a0b1af6779c5c6bf751221ecd2b353e549759e8e402a76486cbcc70a6`，17,769 字节。12 个文本文件共 51,082 字节，零底座层。
- [SHA256SUMS](SHA256SUMS) 列出三组补丁、两个钩子、F67 参数、prepare38.py、serve.py、runtime.sha256、NOTICE 和 LICENSE.sglang。包内另含相同的 SHA256SUMS。仅封装已公开的补丁上下文和必要文件，不含模型、完整上游源码、库或二进制。
- [SGLang v1.0.0-cu130](https://hub.docker.com/r/lmsysorg/sglang/tags?name=v1.0.0-cu130) 的固定索引见拉取命令，amd64 清单为 `sha256:e48aa4d5616bcd0c6e817a91625b0664148b389be8d542fc987021ac8a0a2475`，源码提交 168f85b3a1d85935da845cef2dd7fdd777329db1。上游源码许可及归属见 [LICENSE.sglang](LICENSE.sglang) 和 [NOTICE](NOTICE)。完整底座及其组件适用各自条款，包括底座内 /NGC-DL-CONTAINER-LICENSE。
- 装配时保留原版权头，增加修改标识和 NVIDIA 声明，将 t61 CUDA 源路径重定位到 /runtime。使用历史 F67 v2 钩子，不引入后续工具流改动。服务参数仅替换模型路径和容器内监听地址。

## 从源码复建

保留当前目录中的发布工具。指定 FMS-server-moedel 的本地 Git 仓库，需包含 [固定提交](https://github.com/fms-zth/FMS-server-moedel/tree/b6389845cdf5d5e4285ee3a0b8e15e92fb286643) 的对象。可另行完整克隆该公开仓库。构建脚本用 git show 读取固定提交的七个文件，不使用工作树版本。其余四个文件来自本目录。需要 Docker Buildx。构建包无需官方推理底座。

```sh
python3 build.py /absolute/path/to/FMS-server-moedel local/fms-q38:f67-v2-addon
python3 verify.py local/fms-q38:f67-v2-addon
python3 deploy.py /absolute/path/to/model --local-addon local/fms-q38:f67-v2-addon --check
```

构建固定文件时间、权限和 SOURCE_DATE_EPOCH，关闭额外证明清单。不同 BuildKit 版本或平台可能改变压缩字节、镜像元数据和清单摘要。使用 verify.py 加 --release 可要求逐字节匹配公开清单。--local-addon 只用于自己构建的可信单层包，仍强制校验内容。
