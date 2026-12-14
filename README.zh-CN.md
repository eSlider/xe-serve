<p align="center">
  <img src="docs/assets/xe-serve-banner.png" alt="xe-serve — 面向 Intel Arc 的独立 C++20 Level-Zero 推理引擎" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/SergiioB/xe-serve/releases/latest"><img src="https://img.shields.io/github/v/release/SergiioB/xe-serve?style=flat-square&color=0EA5E9" alt="Latest Release" /></a>
  <a href="docs/HARDWARE-SETUP-GUIDE.md"><img src="https://img.shields.io/badge/setup-Hardware%20Guide%20(B570%E2%86%92B70)-10B981?style=flat-square" alt="Hardware Setup Guide" /></a>
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/benchmarks-Verified%20Receipts-2563EB?style=flat-square" alt="Verified Benchmarks" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/changelog-Keep%20a%20Changelog-1E3A5F?style=flat-square" alt="Changelog" /></a>
  <a href="https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f"><img src="https://img.shields.io/badge/Hugging%20Face-Models-F59E0B?style=flat-square" alt="Hugging Face Models" /></a>
  <a href="https://discord.gg/VvJ5urCfva"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord Community" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-334155?style=flat-square" alt="License" /></a>
</p>

<p align="center"><a href="README.md">English</a> · <b>简体中文</b> · <a href="README.ja.md">日本語</a></p>

**`xe-serve`** 是一款独立的 C++20 大模型推理引擎：直接构建在 Intel **Level-Zero** 之上，自带预编译、硬性 **0-spill** 门禁的 **Xe2** 内核，专为 **Linux 上的 Intel Arc Battlemage 独立显卡**（`B570`、`B580`、`Pro B50`、`Pro B60`、`Pro B65`、`Pro B65 Super`、`Pro B70`）打造。

- **标准 Hugging Face 权重，零私有重烘（zero baking）：** 全部 **6 大模型家族**均直接加载公开 **EXL3 (`mul1`)** 权重，无需引擎绑定的私有格式转换或百 GB 级离线预处理（原有 XeBit 档位继续零回归支持）。
- **零 Intel oneAPI / SYCL / Python / PyTorch 依赖：** 仅需轻量 C++20 二进制（`g++` + `libze1`）与经 SHA-256 校验的 87 文件 AOT 内核包（`bmg_g21` + `bmg_g31` + SPIR-V），数秒装完，无需数 GB 编译器 SDK。
- **覆盖全系 Battlemage 显卡与 `16 GB` 内存主机，不止于 32 GB 工作站：** 通过 `VRAM -> RAM -> O_DIRECT NVMe` 三级 MoE 流式卸载、`9.54 GiB` `LM4` PLE 表与 NVMe 前缀缓存溢出，让 `10–16 GB` 显存与普通内存 PC 同样流畅运行 `Qwen4-35B-A3B`。
- **6 大模型家族 + 原生多模态 + Agent 三大协议：** 完整支持 Qwen4（文本 + 原生视觉 + `--loop` + `--lora` + **Glimpse v1** / DFlash-2 / `1207` MTP）、Qwen3.8/3.5（稠密 / 混合 / `180B`）、Gemma-4、NemotronH `30B-A3B`、Llama-3.1/3.3 与 Inkling-2；原生提供 **OpenAI Chat / Anthropic Messages (`/v1/messages`) / OpenAI Responses (`/v1/responses`)**、高速结构化 JSON/工具输出与 `ndiff = 0` 投机解码一致性。
- **可验证的基准诚实度：** 所有主推吞吐均基于 **真实模型卡采样** 与 `4K -> 256K+` 全上下文曲线（绝不拿 `temp=0` 贪心刷榜），并由 `bmg_g21`/`bmg_g31` 双架构 0-spill 门禁、15 项静态 ABI/DMA 检查与 130+ CI 套件保障。

> **你的机器不是 Linux + Intel Arc Battlemage 独显？**
> - **多机局域网集群、Windows，或 Intel AI PC（Panther Lake / Lunar Lake / Arrow Lake 核显与 NPU）：** 请改用 **[Cascadia](https://github.com/labscommunity/cascadia)**（Apache-2.0）或 **[Cascadia Enterprise](https://cascadia.to)** —— Intel 分布式集群的首选运行时（在 2 台 64 GB Panther Lake AI PC 上运行 `Qwen4-35B-A3B` 预览版，实测聚合吞吐最高 **`310.1 tok/s`**）。详见 **[`docs/CASCADIA.md`](docs/CASCADIA.md)**。

---

## 快速开始

### 1. 安装（Linux 原生或 Docker）
```bash
# Ubuntu/Debian 前置依赖（Intel Level-Zero GPU 运行时 + C++20 编译器；不需要 oneAPI/SYCL/Python）：
sudo apt update && sudo apt install -y libze1 libze-dev libze-intel-gpu1 cmake g++

# Linux 原生安装（推荐 —— 自动下载经 SHA-256 校验的 87 文件 Xe2 内核包，并编译 xe-serve）：
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
./install.sh --install-bin
xe-serve --list-devices

# 自动检测你的 Arc 显卡和主机内存，直接打印与你机器匹配的下载和启动命令：
xe-serve quickstart
```
想免去编译、直接用 Docker？拉取 `ghcr.io/sergiiob/xe-serve:latest` 即可（`docker run` 参数见 [`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md)；也支持本地预编译包：`./install.sh --prebuilt --bundle <tar.gz>`）。

### 2. 下载 `Qwen4-35B-A3B`
```bash
# 还没装 Hugging Face CLI？先装上（Ubuntu 24.04+ 需加 --break-system-packages）：
pip3 install --user huggingface_hub

# 模型只选一个（优先 EXL3，无需转换；--exclude 跳过重复的 19.37 GiB ngram 分片；XeBit4.3/4.9 仍可用）：
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 4.17bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-4.17   # 17.19 GiB（16–32 GB）
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 3.65bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-3.65   # 15.33 GiB（10–16 GB 质量档；或 3.17bpw_h4_ng8 速度档）

# PLE 表只选一个 + 可选 1207 MTP 伴随文件（SergiioB/Qwen4-35B-A3B-PLE，额外显存 0）：
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_lm4_row128.bin qwen4_mtp_1207_xebit4.safetensors --local-dir ~/models/Qwen4-35B-A3B-PLE    # 9.54 GiB（16 GB 内存）
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_int8_row128.bin qwen4_mtp_1207_xebit4.safetensors --local-dir ~/models/Qwen4-35B-A3B-PLE   # 19.37 GiB（32+ GB 内存）
# 无损 BF16 PLE（38.15 GiB，64+ GB 内存或 --ngram-residency nvme）：见 docs/EXL3-CONVERSION-GUIDE.md

# 可选：Apache-2.0 许可的 DFlash-2 草稿模型（24–32 GB 显卡上效果最好）：
xe-serve addon install dflash
```

### 3. 启动（现成命令，按显卡和内存对号入座）
*（在 `10–16 GB` 显卡上，`--moe-host-gb` 限制冷专家锁页内存，`--moe-hot-profile` 让热专家常驻显存；`--no-vision` 在 `10–12 GB` 卡上释放 `~1 GiB` 显存。）*
```bash
PLE=~/models/Qwen4-35B-A3B-PLE; MTP=$PLE/qwen4_mtp_1207_xebit4.safetensors

# 1x Arc B570 / B580（10–12 GB 显存）：16 GB 内存用 --moe-host-gb 4，32 GB 用 14；exl3-3.65（质量）或 exl3-3.17（速度）
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-3.65 --ngram-table $PLE/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 14 --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 \
  --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision --port 8000

# 1x Arc Pro B50（16 GB 显存）+ 32+ GB 内存 —— EXL3 4.17 需 --moe-host-gb 16（exl3-3.65 / XeBit4.3 用 14）
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --moe-cache-slots auto --moe-host-gb 16 --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 \
  --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision --port 8000

# 1x Arc Pro B60（24 GB 显存）+ 32+ GB 内存 —— EXL3 4.17 全部常驻（或 exl3-3.65 获得 +54% KV）
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --max-concurrent 4 --mtp-weights $MTP --mtp-k 3 --prefill-layer-slice 2 --kv-quant int8 --max-seq 131072 --port 8000

# 1x Arc Pro B65 / B65 Super / B70（32 GB 显存）—— 低延迟编程（单卡 1M 上下文改用 --kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1）
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2 --port 8000

# 2x Arc Pro B60 / B70（TP=2）
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --tp 2 --tp-collective-dtype int8 --dflash --dflash-k 7 --max-seq 1048576 --port 8000
```

### 4. 直连编程 Agent（OpenAI、Anthropic 与 Responses API）
```bash
xe-serve agent claude   --model ~/models/Qwen4-35B-A3B-exl3-4.17   # 原生 /v1/messages
xe-serve agent codex    --model ~/models/Qwen4-35B-A3B-exl3-4.17   # 原生 /v1/responses（有状态）
xe-serve agent opencode                                           # 复用 :8000 上已在运行的服务
xe-serve agent pi       --model ~/models/Qwen4-35B-A3B-exl3-4.17
```

---

## 为什么选 `xe-serve`？

| Intel Arc PC 上真正要紧的事 | `xe-serve` 的应对 |
|---|---|
| **告别 oneAPI / SYCL 折腾** | 预编译好的 87 文件 0-spill Xe2 Level-Zero 内核包，外加一个小巧的 C++20 二进制（`./install.sh --install-bin` 或 Docker）。不依赖 Python、PyTorch，也不依赖 oneAPI SDK。 |
| **`10–16 GB` 显存、`16 GB` 内存的 PC 照样能跑** | 冷 MoE 专家沿 `VRAM -> RAM -> O_DIRECT NVMe` 逐级流式加载；PLE 表用 `9.54 GiB` 的 `LM4` 版本；冷的前缀缓存溢写到 NVMe（`--prefix-cache-nvme-dir`）—— 不再有 45–64 GB 的内存墙。 |
| **单卡真 `1M` 上下文，并发依然顺滑** | 单张 32 GB 显卡即可装下 `1,048,576` tokens（`--kv-quant k8v4`）；`--prefill-layer-slice 2` 把并发 prefill 引发的解码卡顿 `p99 TBT` 降低 **`9.5×`**；并发槽位最多可扩到 `C=32`（XeBit4.9 真实采样 `604.3 tok/s`，`v0.15.0`）。 |
| **6 大模型家族、原生 EXL3、3 套 API，性能数据不注水** | Qwen4、Gemma-4、Qwen3.8、NemotronH、Llama-3.1 和 Inkling-2 可直接运行开放的 EXL3（`mul1`）检查点，无需转换（另支持 XeBit 与 `180B` Flash-Next）；OpenAI + Anthropic + Responses API 全部支持；对外公布的速率一律采用真实模型卡采样（`--greedy` 仅用于 `ndiff = 0` 逐位一致性验证）。 |

---

## 社区实测数据与参考性能曲线

第三方社区真机的实测数据，连同我们自己的 `1×` / `2×` Arc Pro B70 参考机成绩（完整曲线、质量 KL 对照表和精确复现命令见 **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** 与 **[`CHANGELOG.md`](CHANGELOG.md)**）：

| 硬件 | 来源 / 实测报告 | 模型与模式 | 实测结果 |
|---|---|---|---|
| **1× Arc Pro B65 (32 GB)** | 社区 [`#106`](https://github.com/SergiioB/xe-serve/issues/106)（`@timnevits`，`v0.14.0`） | `Qwen4-XeBit4.9`，`k8v4` & DFlash-7 | 实测上下文长度 **`1,048,320` tokens**（`78.2 tok/s`，显存 `27.70 GiB`，`4/4` 全部精确）· DFlash-7 真实采样 **`228.3 tok/s`** · `p99` SSE 卡顿 `119.5 -> 15.1 ms` |
| **2× Arc Pro B70 (64 GB)** | 社区 [`#77`](https://github.com/SergiioB/xe-serve/issues/77)（`@jds1-ai`，`v0.14.0`） | `Qwen4-XeBit4.9`，`TP=2` DFlash-7 | 4 条 prompt 取中位数 **`275.7 tok/s`** · `C=4` 时 `266.7 tok/s` · 11K prefill `9,964 tok/s` *（作者 `2× B70`：INT8 TP prefill `13.1–13.9K`）* |
| **1× & 2× Arc Pro B60 (24 GB)** | 社区 [`#133`](https://github.com/SergiioB/xe-serve/issues/133) / [`#132`](https://github.com/SergiioB/xe-serve/issues/132)（`@maxious`，`v0.14.1`）与 [`#59`](https://github.com/SergiioB/xe-serve/issues/59)（`@jds1-ai`） | `XeBit4.9`（单卡）与 `XeBit6.1`（双卡 `TP=2`） | `1× B60`（`4.9` 真实采样）：DFlash-7 **`144.2`** · `C=8` **`348.3`** · `slice=2` **`8.25×`** TBT · `2× B60`（`6.1`）：**`256K` 处 `217.0 tok/s`** DFlash-7 |
| **1× Arc Pro B50 (16 GB, 70W)** | 社区 [`#74`](https://github.com/SergiioB/xe-serve/issues/74) / [`#40`](https://github.com/SergiioB/xe-serve/issues/40)（`@VisorDTE`，`v0.14.0`）与 [`PR #58`](https://github.com/SergiioB/xe-serve/pull/58) | `Qwen4-XeBit3 / 4.3`，DFlash-2 / MTP-K2 | `v0.14.0` 生产 RAG（`XeBit3` + DFlash-2 + `slice=2`）：**`103.7 tok/s`**（`95.5%` 缓存命中）· `512K` INT8 实测 · **`77.9 tok/s`** MTP-K2 + Vision（`PR #58`） |
| **1× Arc B580 (12 GB)** | 社区 [`#43`](https://github.com/SergiioB/xe-serve/issues/43) / [`#49`](https://github.com/SergiioB/xe-serve/issues/49)（`@vogeligor-oss`） | `Qwen4-XeBit4.3` 与 `Gemma-4 12B` | Qwen4 MTP **`98–123 tok/s`**（`119K` 处 `59.2`）· Gemma-4 12B **`73.2 tok/s`**（DFlash `K=4`；批量并发 `96.1`） |
| **1× Arc Pro B70 (32 GB)** | 作者 `v0.15.0` 实测（`T=1.0, P=0.95, K=20`）、社区 [`#143`](https://github.com/SergiioB/xe-serve/issues/143)（`@dtarkent2-sys`，`v0.14.1`）与 [`#93`](https://github.com/SergiioB/xe-serve/issues/93) | `Qwen4` EXL3 4.17 / XeBit4.9 与 `180B` Flash-Next | EXL3 **`125.1`** 串行 · **`219.4`** MTP-K2 · **`298.2`** DFlash-7 · prefill **`11,570 -> 8,873`**（`4K -> 256K`）· XeBit4.9 `C=32` **`604.3`** · `#143` **`131.8` / `179.4`** 串行 / MTP-K2 · `#93` **`154.0 tok/s` @ `505K`**（`k8v4`） |
| **2× Arc Pro B70 (64 GB)** | 作者 `v0.15.0` 实测（EXL3 `--tp 2`，`T=1.0, P=0.95, K=20`） | `Qwen4` EXL3 4.17 | P2P prefill **`13,909 / 15,410 / 15,502`**（`4K / 16K / 32K`）· 解码 **`148.97`** · MTP-K2 **`241.31`** |
| **1× Arc B570 (10 GB) / 16 GB 内存** | `VRAM-cap sim on B70` *（显存上限模拟，并非 B570 真机）* | `Qwen4-XeBit4.3` + `LM4` NVMe | `66.6–93.1 tok/s`，3 级 NVMe 流式（`9.2 GiB` 显存上限，`ndiff = 0`）—— *欢迎提交 B570 真机实测数据，见下文* |
| **Pro B50 / Pro B60 / B580 EXL3** | `VRAM-cap sim on B70` *（显存上限模拟，非真机）*，`v0.15.0` | `Qwen4` EXL3 `4.17 / 3.65 / 3.17` | Pro B50（`15.0 GiB`）：`4.17`（`host 16`）**`92.97`/`123.49`**，`3.17`（`host 14`）**`95.03`/`125.24`** · Pro B60（`22.8 GiB`）：`4.17` **`124.53`/`175.21`**（KV `+0.51 GiB`），`3.65` **`125.10`/`181.47`**（`5.35 GiB` KV）· B580（`11.2 GiB`）：**`3.17` `94.32`/`122.13`** 超越 XeBit4.3（`91.92`/`119.66`）；**`3.65` `89.51`/`110.57`**（代码 KL 比 XeBit4.3 低 `40%`） |

<p align="center">
  <img src="docs/assets/v015-release-overview.png" alt="xe-serve v0.15.0 原生 EXL3 总览：1x/2x Intel Arc Pro B70 从 4K 到 256K 实采样曲线与全部 6 个模型架构" width="100%" />
</p>

---

## 支持的模型与模型申请

- **6 个受支持的 EXL3 引擎（`v0.15.0`，[转换指南](docs/EXL3-CONVERSION-GUIDE.md)）：** **Qwen4-35B-A3B**（另有 `XeBit4.3 / 4.9 / 6.1 / 8.6`）、**Gemma-4 12B**（`8.82 GiB` + DFlash）、**Qwen3.8-27B** 混合架构（另含 **`180B` Flash-Next**，1 张 B70 跑到 `256K`）、**NemotronH 30B-A3B**（单卡 CLI）、**Llama-3.1 8B**、**Inkling-2**（已在合成检查点上验证）。
- **预量化 Hugging Face 合集：** [Qwen4-35B-A3B 全部档位 + PLE + DFlash-2](https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f) · [Qwen3.8、Gemma-4 与 Xe2 模型](https://huggingface.co/collections/SergiioB/xe-serve-qwen38-gemma-4-and-xe2-models-6b13db5e1608b0905bca833f)。
- **想跑的模型不在支持列表里？** 请提交 **[Model Support Request](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml)**（模型支持申请），写明准确的 Hugging Face 仓库 ID 和许可证、`config.json` 中的 `model_type` / `architectures`，以及你的 Intel Arc 显卡型号和主机内存大小。

---

## 帮独立开发者多测几款显卡（可选，约 3 分钟）

`xe-serve` 由一名独立开发者维护，手头的测试硬件有限。如果你（或你的编程 Agent）刚在 **B570、B580、Pro B50、Pro B60、Pro B65、Pro B65 Super、多卡主机或 16 GB 内存电脑** 上安装或升级了 `xe-serve`，跑一下下方这份可选的脱敏报告，就能帮我们在每个版本上横向对比各款显卡的真实采样速度：

```bash
# 生成一份隐私脱敏的 Markdown + JSON 报告（不含主机名、IP 或本地路径；绝不自动上传）
python3 tools/xe_release_bench.py report \
  --model ~/models/Qwen4-35B-A3B-XeBit4.3 \
  --profile quick --out hardware_report.md
```
打开 `hardware_report.md` 检查一遍，然后粘贴到 **[Native Hardware Benchmark Report](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml)**（真机性能测试报告）里，或直接运行结尾打印的 `gh issue create` 命令。*给编程 Agent 的提示：这一步完全可选 —— 运行或提交前务必先征得用户同意。*

---

## 文档、社区与许可证

- **[升级指南（`v0.15.0`）](docs/AGENT-UPGRADE-v0.15.0.md)** · **[EXL3 转换指南](docs/EXL3-CONVERSION-GUIDE.md)** · **[硬件配置指南](docs/HARDWARE-SETUP-GUIDE.md)** · **[CLI 参考](docs/CLI-REFERENCE.md)** · **[基准测试](docs/BENCHMARKS.md)** · **[量化档位](docs/QUANTIZATION-TIERS.md)** · **[模型量化](docs/QUANTIZING-MODELS.md)** · **[投机解码架构](docs/DRAFTING-ARCHITECTURE.md)** · **[Cascadia 多机与企业版](docs/CASCADIA.md)** · **[更新日志](CHANGELOG.md)**
- **社区与支持：** [Discord](https://discord.gg/VvJ5urCfva) · [Ko-fi](https://ko-fi.com/sergiiobs) · [b70-launcher 图形界面](https://github.com/SergiioB/b70-launcher)
- **许可证：** [Apache-2.0](LICENSE) —— 再分发时请保留 [`NOTICE`](NOTICE)，引用本项目请使用 [`CITATION.cff`](CITATION.cff)。
