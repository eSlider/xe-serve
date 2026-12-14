---
name: xe-serve-release-visuals
description: Permanent standard for xe-serve release charts, social cards, animated explainers, and consumer-first release storytelling (v0.14.0+). Use whenever creating or reviewing release graphics, README charts, demo videos, social threads, or public benchmark visuals.
---

# xe-serve release visuals and consumer storytelling

Every `xe-serve` release must be effortless for a regular Intel Arc GPU owner to understand in five seconds — without requiring them to decode OpenCL kernel names, register counts, or dense tables of decimals. At the same time, every visual must uphold `xe-serve`'s strict engineering truth contracts (`skills/xe-serve-contracts/SKILL.md`): real model-card sampling only, full context-depth curves, honest hardware provenance, and crystal-clear boundaries between what ships today and what comes next.

## Philosophy

1. **One graphic, one clear takeaway.** A chart that tries to show twelve unrelated metrics communicates none of them. Pick one question an Arc GPU owner actually asks and answer it cleanly.
2. **Design for humans, verify like kernel engineers.** Headlines state the real-world outcome in plain English; footers carry the exact hardware, model, quantization, sampling parameters, and provenance so engineers can reproduce every pixel.
3. **Show the trade-off, not just the win.** Every compression, KV-cache, or offload mode trades something (quality, VRAM, concurrency, or scope) for something else. State **What You Win vs What You Lose** side by side.
4. **Never inflate numbers.** Real model-card sampling only. Full context curves, not `0K` cherry-picks. Native silicon separated from `--vram-cap` simulations.

---

## 1. Design system and rendering pipeline

### Required toolchain: Swiss-editorial HTML/CSS + inline SVG → headless Chromium (2× DPI)

Do **not** default to cluttered `matplotlib` walls of numbers for public release visuals. `matplotlib` defaults invite cramped subplots, uneven label spacing, and unreadable tiny legends.

Build static release charts and social cards as **self-contained HTML/CSS + inline SVG** pages rendered through headless Chromium at **2× DPI** (`--force-device-scale-factor=2`):

```bash
chromium --headless=new --disable-gpu --hide-scrollbars \
  --no-first-run --disable-extensions --font-render-hinting=none \
  --force-device-scale-factor=2 --window-size=1440,860 \
  --screenshot=docs/assets/<asset-name>.png \
  file:///abs/path/to/figure.html
```

Playwright (`page.screenshot(scale="device")` with `device_scale_factor=2`) is equally acceptable when Chromium is driven from Python/Node.

### Required toolchain for motion: `ffmpeg` animated `.mp4` / `.gif` explainers

For latency, pacing, and streaming wins — especially **zero-stall layer-sliced prefill**, **concurrent decode smoothness**, and **prefix-cache warm return** — static bars hide what the user actually feels. Render frame sequences (HTML/SVG frames or deterministic Canvas/Cairo frames) and encode with `ffmpeg`:

- **Primary video (`.mp4` for X, Discord, GitHub):** H.264 `yuv420p`, `30` or `60 fps`, `+faststart`, crisp 2× resolution (`1280×720` or `1440×810`), `6–14 seconds`, looping cleanly or holding `1.5–2.0 s` on the end-state summary.
- **Lightweight preview (`.gif` where auto-playing inline previews are needed):** Two-pass `palettegen` / `paletteuse` at `15–20 fps`, capped width (`800–960 px`), keeping file size reasonable while preserving sharp typography.

```bash
# Example MP4 encode from PNG frames
ffmpeg -y -framerate 30 -i frames/f_%04d.png \
  -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart \
  demo_zero_stall.mp4

# Example crisp GIF encode (two-pass palette)
ffmpeg -y -framerate 20 -i frames/f_%04d.png \
  -vf "scale=900:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse" \
  demo_zero_stall.gif
```

### Visual tokens (Swiss-editorial dark canvas)

Keep every asset in a release cohesive by sharing one CSS token sheet:

| Role | Token / Value | Usage |
|---|---|---|
| Canvas background | `#090D14` | Full-bleed page background (zero random gradients or clutter) |
| Panel surface | `#101622` | Subtle elevated cards with `1px solid #1E293B` hairlines (`border-radius: 6px`) |
| Primary text | `#F1F5F9` | Headlines, key values, active labels |
| Secondary / muted text | `#8B9BB4` / `#5B6B84` | Subtitles, axis labels, footers |
| Previous release / baseline | `#475569` | Prior-version bars or dashed baseline curves |
| Primary highlight (new release) | `#22D3EE` (cyan) / `#3B82F6` (cobalt) | Hero curve, new-version bars, primary callout |
| Win / native silicon badge | `#10B981` (emerald) | Positive deltas, `NATIVE SILICON` pills, passing gates |
| Caution / simulation / roadmap | `#F59E0B` (amber) | `VRAM-CAP SIM ON B70` pills, `COMING NEXT` / `CONTRACT ONLY` tags |
| Loss / stall / rejected baseline | `#F43F5E` (coral) | Un-sliced decode stalls, rejected negative controls (`NC2 REJECTED`) |

**Typography rules:**
- Clean grotesque sans-serif for headings and prose (`font-feature-settings: 'tnum' 1` so columns of numbers align).
- Crisp monospace (`font-variant-ligatures: none`) for eyebrows, badges, flags, axis ticks, and metric pills.
- Generous breathing room: at least `40–56 px` outer margins, clear `1px` rules between header, body, and footer, and never pack more than two panels side-by-side unless the layout has ample horizontal whitespace.
- **Data-driven only:** Load every plotted number directly from verified JSON receipts (`tools/xe_release_bench.py`, context-curve sweeps, KL quality receipts). Never type benchmark numbers by hand into SVG strings when a receipt JSON exists.

---

## 2. Consumer-first readability rules

Write every release asset as if the reader owns an Intel Arc B580, Pro B50, Pro B60, or Pro B70 and just wants to know **what got faster, what fits now, and what the catch is**.

### Structure of every figure
1. **Eyebrow:** Short uppercase monospace tag (`XE-SERVE V0.14.0 · FULL CONTEXT SCALING`).
2. **Headline (1 line, consumer outcome):** Lead with the human benefit, not internal implementation mechanics.
   - Good: *"Half a million tokens on one 32 GB GPU — still streaming at 154 tok/s"*
   - Bad: *"Qwen4Engine qwen4_qsa_xmx_prefill_v2_ki8_vmf4 sweep"*
3. **Subtitle (1–2 lines, plain English):** Explain how it works in everyday terms and state the exact flag if helpful.
4. **Top-right provenance & sampling pills:** Always visible at a glance — e.g. `NATIVE 1× ARC PRO B70` (emerald dot) and `REAL SAMPLING · T 1.0 · P 0.95 · K 20` (neutral/emerald dot), or `VRAM-CAP SIM ON B70` (amber dot).
5. **Visual body:** Direct endpoint labels on lines/bars (avoid forcing readers to bounce back and forth to a detached legend). Call out the single key delta with a clean pill (`+16.6%`, `9.25× smoother`, `2.0× less VRAM`).
6. **Footer:** Model name, quantization tier, exact command/tool (`tools/xe_release_bench.py`), and any honest scope caveats (e.g. `k8v4: single-GPU, C=1, text-only`).

### Mandatory "What You Win vs What You Lose" trade-off framing

Whenever a visual covers **quantization tiers (`XeBit4.3 → 8.6`), KV-cache precision (`BF16 / INT8 / k8v4`), recurrent state (`BF16 S_state`), or MoE/NVMe offload**, include explicit plain-English trade-off callouts:

- **What You Win:** concrete VRAM saved, max context unlocked, or speed gained (`Fits 1M context on 1× 32 GB GPU`, `2.0× less state VRAM`, `Zero extra host RAM`).
- **What You Lose (the honest catch):** exact quality delta (full-vocab KL divergence + Top-5 agreement vs exact BF16/FP32 reference), latency overhead, or scope limits (`+0.0048 prefill KL vs INT8`, `C=1 single-GPU text-only`, `~11% slower prefill than BF16 KV`).
- **Anchor the scale:** For KL or quality charts, include a **known-bad rejected control** (e.g. `manifold_2b — NC2 REJECTED`) alongside passing modes so regular readers immediately see how tiny a passing delta actually is.

---

## 3. Mandatory truth and visual gates

Every single release visual, video, README chart, and social post MUST pass all five gates before commit or publication:

### Gate 1 — Zero `--greedy` headline speed inflation (HARD RULE)
- **NEVER** put `--greedy` (`temp=0`) `tok/s` as a headline throughput figure in any chart, social card, video, README section, release note, or social thread.
- Reserve `--greedy` strictly for verifying bit-exactness (`ndiff = 0` parity between serial, speculative, and batched modes).
- Every published decode, speculative, or concurrent `tok/s` number MUST come from **real model-card sampling** (e.g. `T=1.0, P=0.95, K=20, seed=42` on Qwen4 via `tools/xe_release_bench.py`), and the sampling config MUST be visibly printed on the visual.

### Gate 2 — Full context-depth scaling curves (HARD RULE)
- Never cherry-pick a single `0K` or `8K` throughput bar to represent long-context performance.
- Context-scaling charts MUST plot across the real context window (`4K → 16K → 32K → 64K → 128K → 256K / 512K+`) and show **both prefill and decode**.
- Show **BOTH speculative AND serial decode curves** on the context-scaling visual (e.g. DFlash-2 and MTP-K2 alongside serial INT8 / `k8v4`) so users see real-world interactive speed as well as the underlying serial floor.

### Gate 3 — Honest hardware provenance (HARD RULE)
- NEVER present `--vram-cap` simulations measured on an Arc Pro B70 as native B570, B580, Pro B50, or Pro B60 silicon receipts.
- Separate native measurements (`NATIVE SILICON`, emerald badge) from simulated tiers (`VRAM-CAP SIM ON B70`, amber badge) both visually (distinct styling/section) and in text.
- Cite community native receipts with their version and issue/PR provenance when referencing older card measurements.

### Gate 4 — Honest `Shipped` vs `Coming Next` boundaries (HARD RULE)
- Never imply an offline contract, training script, or quantizer is a ready-to-serve engine feature.
- Example boundaries to preserve cleanly:
  - **`XeDraft`:** Open Apache-2.0 contract (`src/xedraft_contract.hpp`) and PyTorch trainer (`tools/xedraft/`) shipped; engine serving loader and trained weights are **coming next**.
  - **Future model foundations (e.g. `Nemotron-H`):** Offline checkpoint parser + quantizer shipped; GPU serving kernels are **coming next**.
- Mark non-serving items explicitly with an amber pill (`CONTRACT + TRAINER`, `OFFLINE FOUNDATION`, or `COMING NEXT`).

### Gate 5 — Mandatory visual inspection before commit or publish (HARD RULE)
Never commit or post a generated image or video blindly. Visually inspect **100% of rendered `.png` files** at full resolution and **extract + inspect key frames** (`start`, `middle`, `peak action`, `end`) of every `.mp4`/`.gif` video before committing:

- [ ] Zero overlapping text, axis ticks, data labels, pills, or legends.
- [ ] Zero clipped titles, truncated footers, or overflowing containers.
- [ ] Zero missing glyphs or ugly tofu boxes.
- [ ] Zero `--greedy` speed numbers anywhere in any frame.
- [ ] Sampling badge (`T / P / K / seed`) and hardware provenance badge (`NATIVE` vs `VRAM-CAP SIM`) clearly visible.
- [ ] `Shipped` vs `Coming Next` boundaries accurate and unmistakably tagged.
- [ ] Every plotted number matches its verified receipt JSON to the displayed decimal place.
- [ ] Clean under `python3 tests/audit_static.py` (no private paths, LAN IPs, or tool/agent attribution in tracked files).

---

## 4. Standard release visual & copy kit

Each major/minor release (`v0.14.0+`) should assemble this compact, non-redundant kit so every channel tells the same clear story:

| Asset | Dimensions / Format | One Clear Takeaway |
|---|---|---|
| **1. Social Hero Card** (`docs/assets/xe-serve-social-card.png`) | `1280×640` PNG (2× DPI) | Release headline + 3–4 flagship consumer wins + real-sampling badge |
| **2. Full Context-Depth Curve** (`docs/assets/v0XX-context-scaling-curve.png`) | `1440×820` PNG (2× DPI) | `4K → 256K / 512K+` Prefill + Decode showing **both speculative & serial** curves |
| **3. Quality vs Memory Trade-Off** (`docs/assets/v0XX-quality-vs-efficiency.png`) | `1440×800` PNG (2× DPI) | Plain-English **"What You Win vs What You Lose"** across KV/state modes + weight tiers + rejected NC2 control |
| **4. Release Before/After** (`docs/assets/v0XX-b70-before-after.png`) | `1440×800` PNG (2× DPI) | Head-to-head real-sampling upgrade gains (`C=1` through `C=32` / Swarm) |
| **5. Card-Tier / Ecosystem Overview** (`docs/assets/v0XX-all-cards-*.png`, `v0XX-vram-and-context.png`, `v0XX-cross-model-breakthroughs.png`) | `1440×800` PNG (2× DPI) | Hardware-tier wins (`NATIVE` vs `VRAM-CAP SIM` separated), memory savings, and cross-model/roadmap highlights |
| **6. Animated Streaming / Latency Explainer** (`.mp4` + optional `.gif`) | `1280×720` `30 fps` MP4 | Visually feel zero-stall layer-sliced prefill (`p99 TBT` drop) or instant warm-cache return side by side |

### Consumer-first release copy mapping
Draft release copy in an untracked local directory covering four tailored channels — **let the charts carry the detailed numbers, keep the text short, conversational, and easy to read**:
- **Social post format rule (HARD RULE):** Every X/Twitter, Discord, or social post MUST be **plain text with ZERO Markdown** (no `**bold**`, no `` `backticks` ``, no `#` headings, no bullet walls of decimals). Write like a human talking to Intel Arc owners: explain *what changed* and *why it helps them*, and let the attached 2× DPI charts show the full tables and numbers.
1. **GitHub Release Notes:** Plain-English headline summary → "Why upgrade?" bullets → reproducible `tools/xe_release_bench.py` snippet → compact receipts & contributor credits.
2. **Short X / social thread (3–4 posts):** Plain text, zero Markdown, 1 clear idea + 1 visual per post, readable on mobile in 5 seconds (numbers live in the image, not crammed into the text).
3. **Community post (`r/LocalLLaMA`, `r/IntelArc`):** Respectful, plain-English story ("Why we made this change and what you actually gain"), honest trade-offs, and simple copy-paste commands to try it.
4. **Discord announcement:** Plain text (no Markdown clutter), friendly highlights, one-line install/Docker command, and shoutout to contributors & native testers.

---

## 5. Repo hygiene for visual scripts and receipts

- Keep raw receipt JSONs, temporary HTML sources, frame directories, and draft social copy in a local gitignored directory (never committed).
- Commit only finished, visually verified public assets under `docs/assets/` and public documentation (`README.md`, `CHANGELOG.md`, `docs/*.md`, `skills/`).
- Before committing, always run:

```bash
python3 tests/audit_static.py
./tools/sync_xpu_skill.sh --check
```
