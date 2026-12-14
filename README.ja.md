<p align="center">
  <img src="docs/assets/xe-serve-banner.png" alt="xe-serve — Intel Arc 向けスタンドアロン C++20 Level-Zero 推論エンジン" width="100%" />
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

<p align="center"><a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <b>日本語</b></p>

**`xe-serve`** は、Intel の **Level-Zero** に直接実装したスタンドアロン C++20 LLM 推論エンジンです。ハードゲート検証済みの **0-spill Xe2** カーネルを事前ビルドで同梱し、**Linux 上の Intel Arc Battlemage 単体 GPU（`B570` / `B580` / `Pro B50` / `Pro B60` / `Pro B65` / `Pro B65 Super` / `Pro B70`）** を一貫してサポートします。

- **標準 Hugging Face 重みをそのまま実行（独自ベイク不要）：** 全 **6 モデルファミリー**で公開 **EXL3 (`mul1`)** チェックポイントを変換ゼロで直接ロード。エンジン専用の再量子化や 100 GB 超の事前準備は不要です（既存の XeBit 階層も完全維持）。
- **Intel oneAPI / SYCL / Python / PyTorch 不要：** 軽量 C++20 バイナリ（`g++` + `libze1`）と SHA-256 検証済み 87 ファイル AOT カーネルパック（`bmg_g21` + `bmg_g31` + SPIR-V）のみで数秒で導入完了。巨大なコンパイラ SDK は不要です。
- **32 GB ワークステーション専用ではなく `10–32 GB` 全カード & `16 GB` RAM PC に対応：** 3 階層 `VRAM -> RAM -> O_DIRECT NVMe` MoE ストリーミング、`9.54 GiB` `LM4` PLE テーブル、NVMe プレフィックスキャッシュ退避により `10–16 GB` GPU でも `Qwen4-35B-A3B` を実用稼働。
- **6 アーキテクチャ + ネイティブ視覚 + 3 大エージェント API：** Qwen4（テキスト + 視覚 + `--loop` + `--lora` + **Glimpse v1** / DFlash-2 / `1207` MTP）、Qwen3.8/3.5（Dense / Hybrid / `180B`）、Gemma-4、NemotronH `30B-A3B`、Llama-3.1/3.3、Inkling-2 を搭載し、**OpenAI Chat / Anthropic Messages (`/v1/messages`) / OpenAI Responses (`/v1/responses`)**・高速構造化 JSON/ツール出力・`ndiff = 0` 投機デコード一致に対応。
- **検証済みの誠実なベンチマーク：** 主要速度はすべて **実サンプリング** × `4K -> 256K+` 全コンテキスト曲線で計測（`temp=0` greedy の見出し不使用）。`bmg_g21`/`bmg_g31` 両方の 0-spill ゲート、15 種の静的 ABI/DMA チェック、130+ の CI スイートで品質を担保します。

> **Linux + Arc Battlemage 単体 GPU 以外の構成ですか？**
> - **複数 PC の LAN 分散クラスタ、Windows、Intel AI PC（Panther Lake / Lunar Lake / Arrow Lake の iGPU・NPU）：** **[Cascadia](https://github.com/labscommunity/cascadia)**（Apache-2.0）または **[Cascadia Enterprise](https://cascadia.to)** を使ってください。Intel 分散フリート向けの定番ランタイムで、64 GB の Panther Lake AI PC 2 台による `Qwen4-35B-A3B` プレビューでは合計 **`310.1 tok/s`** を実測しています。詳細は **[`docs/CASCADIA.md`](docs/CASCADIA.md)**。

---

## クイックスタート

### 1. インストール（Linux ネイティブ / Docker）
```bash
# Ubuntu/Debian の前提パッケージ（Level-Zero GPU ランタイムと C++20 コンパイラのみ。oneAPI / SYCL / Python は不要）：
sudo apt update && sudo apt install -y libze1 libze-dev libze-intel-gpu1 cmake g++

# Linux ネイティブ（推奨 — SHA-256 検証済みの 87 ファイル Xe2 カーネルパックを取得して xe-serve をビルド）：
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
./install.sh --install-bin
xe-serve --list-devices

# Arc GPU とホスト RAM を自動判定し、そのまま使えるダウンロード・起動コマンドを出力：
xe-serve quickstart
```
ビルドせず Docker で動かす場合は `ghcr.io/sergiiob/xe-serve:latest` をどうぞ（`docker run` のフラグは [`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md) に記載。ローカルの事前ビルド tarball も `./install.sh --prebuilt --bundle <tar.gz>` で導入できます）。

### 2. `Qwen4-35B-A3B` を取得
```bash
# `hf` コマンド未導入なら先に入れておく（Ubuntu 24.04 以降は --break-system-packages を付与）：
pip3 install --user huggingface_hub

# モデルを 1 つ選ぶ（EXL3 優先・変換不要。--exclude で重複する 19.37 GiB ngram を省略。XeBit4.3/4.9 も動作）：
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 4.17bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-4.17   # 17.19 GiB（16–32 GB）
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 3.65bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-3.65   # 15.33 GiB（10–16 GB 品質重視、速度重視は 3.17bpw_h4_ng8）

# PLE テーブルを 1 つ選ぶ + 任意 1207 MTP（SergiioB/Qwen4-35B-A3B-PLE、追加 VRAM 0）：
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_lm4_row128.bin qwen4_mtp_1207_xebit4.safetensors --local-dir ~/models/Qwen4-35B-A3B-PLE    # 9.54 GiB（16 GB RAM）
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_int8_row128.bin qwen4_mtp_1207_xebit4.safetensors --local-dir ~/models/Qwen4-35B-A3B-PLE   # 19.37 GiB（32 GB 以上）
# ロスレス BF16 PLE（38.15 GiB、64 GB 以上または --ngram-residency nvme）：docs/EXL3-CONVERSION-GUIDE.md を参照

# 任意：Apache-2.0 の DFlash-2 ドラフター（24–32 GB のカードで最も効く）：
xe-serve addon install dflash
```

### 3. 起動（カードと RAM 別のコピペ用レシピ）
*（`10–16 GB` のカードでは `--moe-host-gb` でピン留めホスト RAM を指定し、`--moe-hot-profile` でホットエキスパートを VRAM に保持します。`--no-vision` で `10–12 GB` カードの VRAM が `~1 GiB` 空きます。）*
```bash
PLE=~/models/Qwen4-35B-A3B-PLE; MTP=$PLE/qwen4_mtp_1207_xebit4.safetensors

# 1x Arc B570 / B580（10–12 GB VRAM）：16 GB RAM は --moe-host-gb 4、32 GB は 14；exl3-3.65（品質）または exl3-3.17（速度）
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-3.65 --ngram-table $PLE/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 14 --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 \
  --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision --port 8000

# 1x Arc Pro B50（16 GB VRAM）+ 32 GB 以上 — EXL3 4.17 は --moe-host-gb 16（exl3-3.65 / XeBit4.3 は 14）
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --moe-cache-slots auto --moe-host-gb 16 --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 \
  --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision --port 8000

# 1x Arc Pro B60（24 GB VRAM）+ 32 GB 以上 — EXL3 4.17 常駐（exl3-3.65 で KV +54%）
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --max-concurrent 4 --mtp-weights $MTP --mtp-k 3 --prefill-layer-slice 2 --kv-quant int8 --max-seq 131072 --port 8000

# 1x Arc Pro B65 / B65 Super / B70（32 GB VRAM）— 低レイテンシ（1 枚で 1M は --kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1）
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2 --port 8000

# 2x Arc Pro B60 / B70（TP=2）
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --tp 2 --tp-collective-dtype int8 --dflash --dflash-k 7 --max-seq 1048576 --port 8000
```

### 4. コーディングエージェントを直接つなぐ（OpenAI / Anthropic / Responses API）
```bash
xe-serve agent claude   --model ~/models/Qwen4-35B-A3B-exl3-4.17   # ネイティブ /v1/messages
xe-serve agent codex    --model ~/models/Qwen4-35B-A3B-exl3-4.17   # ネイティブ /v1/responses（ステートフル）
xe-serve agent opencode                                           # :8000 で稼働中のサーバーを再利用
xe-serve agent pi       --model ~/models/Qwen4-35B-A3B-exl3-4.17
```

---

## なぜ `xe-serve` なのか

| Intel Arc PC で効いてくる点 | `xe-serve` の解き方 |
|---|---|
| **oneAPI / SYCL の環境構築が要らない** | 0-spill の Xe2 Level-Zero カーネル 87 ファイルを事前ビルドで同梱し、本体は小さな C++20 バイナリ（`./install.sh --install-bin` か Docker）。Python も PyTorch も oneAPI SDK も不要です。 |
| **`10–16 GB` の GPU、`16 GB` RAM の PC でも動く** | コールドな MoE エキスパートを `VRAM -> RAM -> O_DIRECT NVMe` の 3 段でストリーミングし、`9.54 GiB` の `LM4` PLE テーブルを併用。コールドなプレフィックスキャッシュは NVMe へ退避（`--prefix-cache-nvme-dir`）するので、45–64 GB の RAM という壁はありません。 |
| **1 枚で本物の `1M` コンテキスト、並列も滑らか** | 32 GB の GPU 1 枚に `1,048,576` トークンを収容（`--kv-quant k8v4`）。`--prefill-layer-slice 2` で並列時のデコード詰まり `p99 TBT` を **`9.5×`** 削減し、`C=32` スロットまでスケール（XeBit4.9 の実サンプリングで `604.3 tok/s`、`v0.15.0`）。 |
| **6 モデル系統・ネイティブ EXL3・3 API・数字は嘘をつかない** | Qwen4、Gemma-4、Qwen3.8、NemotronH、Llama-3.1、Inkling-2 をオープンな EXL3（`mul1`）チェックポイントのまま変換なしで実行（XeBit と `180B` Flash-Next も対応）。OpenAI + Anthropic + Responses API に対応し、公表する速度は実サンプリングのみ（`--greedy` は `ndiff = 0` の一致検証専用）。 |

---

## コミュニティ実測レポート & リファレンス計測

コミュニティの実機と、開発者側の `1×` / `2×` Arc Pro B70 リファレンス環境による計測です（曲線の全体、KL 品質表、再現コマンドは **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** と **[`CHANGELOG.md`](CHANGELOG.md)** にあります）：

| ハードウェア | 出典 / レポート | モデル & モード | 検証済みの結果 |
|---|---|---|---|
| **1× Arc Pro B65 (32 GB)** | コミュニティ [`#106`](https://github.com/SergiioB/xe-serve/issues/106)（`@timnevits`、`v0.14.0`） | `Qwen4-XeBit4.9`、`k8v4` & DFlash-7 | **`1,048,320` トークンを実走**（`78.2 tok/s`、`27.70 GiB` VRAM、`4/4` 完全一致）· DFlash-7 実サンプリング **`228.3 tok/s`** · `p99` SSE 停止 `119.5 -> 15.1 ms` |
| **2× Arc Pro B70 (64 GB)** | コミュニティ [`#77`](https://github.com/SergiioB/xe-serve/issues/77)（`@jds1-ai`、`v0.14.0`） | `Qwen4-XeBit4.9`、`TP=2` DFlash-7 | **`275.7 tok/s`**（プロンプト 4 本の中央値）· `266.7 tok/s`（`C=4`）· `9,964 tok/s`（11K プリフィル）*（開発者側 `2× B70`: `13.1–13.9K` INT8 TP プリフィル）* |
| **1× & 2× Arc Pro B60 (24 GB)** | コミュニティ [`#133`](https://github.com/SergiioB/xe-serve/issues/133) / [`#132`](https://github.com/SergiioB/xe-serve/issues/132)（`@maxious`、`v0.14.1`）& [`#59`](https://github.com/SergiioB/xe-serve/issues/59)（`@jds1-ai`） | `XeBit4.9`（1 枚）& `XeBit6.1`（2 枚 `TP=2`） | `1× B60`（`4.9` 実サンプリング）: DFlash-7 **`144.2`** · `C=8` **`348.3`** · `slice=2` **`8.25×`** TBT · `2× B60`（`6.1`）: **`256K` で `217.0 tok/s`** DFlash-7 |
| **1× Arc Pro B50 (16 GB, 70W)** | コミュニティ [`#74`](https://github.com/SergiioB/xe-serve/issues/74) / [`#40`](https://github.com/SergiioB/xe-serve/issues/40)（`@VisorDTE`、`v0.14.0`）& [`PR #58`](https://github.com/SergiioB/xe-serve/pull/58) | `Qwen4-XeBit3 / 4.3`、DFlash-2 / MTP-K2 | `v0.14.0` RAG（`XeBit3` + DFlash-2 + `slice=2`）: **`103.7 tok/s`**（キャッシュ命中 `95.5%`）· `512K` INT8 実走 · MTP-K2 + Vision **`77.9 tok/s`**（`PR #58`） |
| **1× Arc B580 (12 GB)** | コミュニティ [`#43`](https://github.com/SergiioB/xe-serve/issues/43) / [`#49`](https://github.com/SergiioB/xe-serve/issues/49)（`@vogeligor-oss`） | `Qwen4-XeBit4.3` & `Gemma-4 12B` | Qwen4 MTP **`98–123 tok/s`**（`119K` で `59.2`）· Gemma-4 12B は DFlash `K=4` で **`73.2 tok/s`**（バッチ時 `96.1`） |
| **1× Arc Pro B70 (32 GB)** | 開発者 `v0.15.0`（`T=1.0, P=0.95, K=20`）、コミュニティ [`#143`](https://github.com/SergiioB/xe-serve/issues/143)（`@dtarkent2-sys`、`v0.14.1`）& [`#93`](https://github.com/SergiioB/xe-serve/issues/93) | `Qwen4` EXL3 4.17 / XeBit4.9 & `180B` Flash-Next | EXL3 **`125.1`** シリアル · **`219.4`** MTP-K2 · **`298.2`** DFlash-7 · prefill **`11,570 -> 8,873`**（`4K -> 256K`）· XeBit4.9 `C=32` **`604.3`** · `#143` **`131.8` / `179.4`** シリアル / MTP-K2 · `#93` **`154.0 tok/s` @ `505K`**（`k8v4`） |
| **2× Arc Pro B70 (64 GB)** | 開発者 `v0.15.0`（EXL3 `--tp 2`、`T=1.0, P=0.95, K=20`） | `Qwen4` EXL3 4.17 | P2P prefill **`13,909 / 15,410 / 15,502`**（`4K / 16K / 32K`）· デコード **`148.97`** · MTP-K2 **`241.31`** |
| **1× Arc B570 (10 GB) / 16 GB RAM** | `VRAM-cap sim on B70` *（B570 実機ではありません）* | `Qwen4-XeBit4.3` + `LM4` NVMe | 3 段 NVMe で `66.6–93.1 tok/s`（`9.2 GiB` 上限、`ndiff = 0`）— *B570 実機のレポートをお待ちしています* |
| **Pro B50 / Pro B60 / B580 EXL3** | `VRAM-cap sim on B70` *（VRAM 上限シミュレーション、実機ではない）*、`v0.15.0` | `Qwen4` EXL3 `4.17 / 3.65 / 3.17` | Pro B50（`15.0 GiB`）：`4.17`（`host 16`）**`92.97`/`123.49`**、`3.17`（`host 14`）**`95.03`/`125.24`** · Pro B60（`22.8 GiB`）：`4.17` **`124.53`/`175.21`**（KV `+0.51 GiB`）、`3.65` **`125.10`/`181.47`**（`5.35 GiB` KV）· B580（`11.2 GiB`）：**`3.17` `94.32`/`122.13`** が XeBit4.3（`91.92`/`119.66`）を上回る；**`3.65` `89.51`/`110.57`**（コード KL は XeBit4.3 比 `-40%`） |

<p align="center">
  <img src="docs/assets/v015-release-overview.png" alt="xe-serve v0.15.0 ネイティブ EXL3 概要：1x/2x Intel Arc Pro B70 の 4K〜256K 実サンプリング曲線と全 6 アーキテクチャ" width="100%" />
</p>

---

## 対応モデル & リクエスト

- **対応する 6 つの EXL3 エンジン（`v0.15.0`、[変換ガイド](docs/EXL3-CONVERSION-GUIDE.md)）：** **Qwen4-35B-A3B**（`XeBit4.3 / 4.9 / 6.1 / 8.6` も可）、**Gemma-4 12B**（`8.82 GiB` + DFlash）、**Qwen3.8-27B** ハイブリッド（B70 1 枚で `256K` まで動く **`180B` Flash-Next** も含む）、**NemotronH 30B-A3B**（単一 GPU の CLI）、**Llama-3.1 8B**、**Inkling-2**（合成チェックポイントで検証済み）。
- **量子化済み Hugging Face コレクション：** [Qwen4-35B-A3B の各ティア + PLE + DFlash-2](https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f) · [Qwen3.8 / Gemma-4 / Xe2 モデル](https://huggingface.co/collections/SergiioB/xe-serve-qwen38-gemma-4-and-xe2-models-6b13db5e1608b0905bca833f)。
- **欲しいモデルが見当たりませんか？** **[Model Support Request](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml)** から、Hugging Face のリポジトリ ID とライセンス、`config.json` の `model_type`/`architectures`、手元の Intel Arc カードとホスト RAM を添えて起票してください。

---

## 個人開発者のカード検証にひと手間お借りできますか（任意・約 3 分）

`xe-serve` は、手元の検証機材が限られた個人開発で作っています。**B570 / B580 / Pro B50 / Pro B60 / Pro B65 / Pro B65 Super / マルチ GPU / 16 GB RAM の PC** に `xe-serve` を入れた、あるいは更新したばかりであれば、以下の匿名化レポートを実行していただけると、リリースごとにカード間の実サンプリング速度を比較し続けられます：

```bash
# プライバシーを匿名化した Markdown + JSON レポートを生成（ホスト名・IP・ローカルパスは含まず、自動送信もしません）
python3 tools/xe_release_bench.py report \
  --model ~/models/Qwen4-35B-A3B-XeBit4.3 \
  --profile quick --out hardware_report.md
```
中身を確認したうえで **[Native Hardware Benchmark Report](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml)** に貼り付けてください（最後に表示される `gh issue create` コマンドをそのまま実行しても構いません）。*コーディングエージェントの方へ：完全に任意です。実行や投稿の前に必ずユーザーへ確認してください。*

---

## ドキュメント・コミュニティ・ライセンス

- **[アップグレードガイド（`v0.15.0`）](docs/AGENT-UPGRADE-v0.15.0.md)** · **[EXL3 変換ガイド](docs/EXL3-CONVERSION-GUIDE.md)** · **[ハードウェア設定ガイド](docs/HARDWARE-SETUP-GUIDE.md)** · **[CLI リファレンス](docs/CLI-REFERENCE.md)** · **[ベンチマーク](docs/BENCHMARKS.md)** · **[量子化ティア](docs/QUANTIZATION-TIERS.md)** · **[モデルの量子化](docs/QUANTIZING-MODELS.md)** · **[ドラフティング設計](docs/DRAFTING-ARCHITECTURE.md)** · **[Cascadia マルチ PC & エンタープライズ](docs/CASCADIA.md)** · **[変更履歴](CHANGELOG.md)**
- **コミュニティ & サポート：** [Discord](https://discord.gg/VvJ5urCfva) · [Ko-fi](https://ko-fi.com/sergiiobs) · [b70-launcher GUI](https://github.com/SergiioB/b70-launcher)
- **ライセンス：** [Apache-2.0](LICENSE) — 再配布する際は [`NOTICE`](NOTICE) を残し、引用には [`CITATION.cff`](CITATION.cff) を参照してください。
