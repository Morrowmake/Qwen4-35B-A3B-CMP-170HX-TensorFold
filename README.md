<h1 align="center">Qwen4-35B-A3B (FITQ 5.00 bpw) on 1× CMP 170HX (64 GB)</h1>

<p align="center">
  <sub>by <a href="https://x.com/Morrowmake">Morrowmake</a> · <code>1× 64 GB</code> CMP 170HX (<code>sm_80</code>) · TensorFold 1.3.10</sub>
  <br><br>
  <a href="https://x.com/Morrowmake" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Follow%20on%20X-@Morrowmake-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow @Morrowmake on X" height="28" /></a>
  <a href="https://github.com/Morrowmake/fitq" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/FITQ%20Format-Spec%20%26%20Vectors-D97706?style=for-the-badge" alt="FITQ Format Specification" height="28" /></a>
</p>

<p align="center">
  <img src=".github/sparkdash-qwen4-35b-a3b-5p00bpw-1x170hx.webp" alt="Qwen4-35B-A3B 5.00 bpw sparkDash Benchmark on 1× CMP 170HX (64 GB, 250 W stock)" width="100%" />
</p>

Dockerized serving recipe for **[`Morrowmake/Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake)** (`44.19 GB` on disk; **`21.35 GiB` text GPU weights** + `~20.5 GB` host-RAM n-gram PLE table) with the standalone **[`Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake)** drafter (`522.6 MB`, `8.00 bpw` `plain8` unrotated) on a `64 GB` CMP 170HX (or `A100` / `64 GB+` GPU) using **TensorFold 1.3.10** (`2866350d5c` + [`patches/`](patches/)).

> **Have a `24 GB` GPU (`RTX 3090`)?** See [`Morrowmake/Qwen4-35B-A3B-RTX-3090-TensorFold`](https://github.com/Morrowmake/Qwen4-35B-A3B-RTX-3090-TensorFold) (`3.20 bpw`, `36.23 GB` disk / `13.93 GiB` GPU weights).
>
> **Hardware status:** Hardware testing and tuning cover **NVIDIA Ampere (`sm_80` / `sm_86`)** only. Newer NVIDIA GPUs (`sm_89` / `sm_120` / `sm_121`) and Apple Silicon (`Metal`) are not yet hardware-tested or tuned.

---

## Quick Start

```bash
git clone https://github.com/Morrowmake/Qwen4-35B-A3B-CMP-170HX-TensorFold.git
cd Qwen4-35B-A3B-CMP-170HX-TensorFold
./start.sh
```

On the first run, `./start.sh` automatically runs `./scripts/prepare.sh` to:
1. Build `tensorfold-fitq:2866350-sm80` from pinned upstream TensorFold (`2866350d5c4230832e5f2807f9e78d6172056275`) + [`patches/`](patches/) (`0001-fitq-qwen4-cuda.patch`, `0002-qwen4-sampler-and-gdn-optimizations.patch`, `0003-qwen4-cuda-vision.patch`, `0004-qwen4-oct-sparse-prefill-causal-mask.patch`, `0005-fitq-page-release.patch`, and `0006-qwen4-int8-kv-ikc-ring.patch`) using pinned Zig `0.17.0` and `libtfgrammar.so` (`xgrammar v0.2.8`).
2. Download the model, companion tokenizer/config files, and DFlash2 drafter into `$HOME/models/hf/` via resumable `curl` (`HF_TOKEN` is sent if set), link `model.fitq` and `drafter.fitq`, and verify `FITQ` magic bytes and pinned SHA-256 checksums.
3. Auto-size `PARALLEL × CONTEXT` from the target GPU's VRAM tier (`AUTO_SCALE=1`, e.g., `8 × 256K` on `64 GB`, `12 × 256K` on unlocked `80 GB`, `16 × 256K` on `96 GB+`), validate serving flags, launch the container on `GPU 0` (`int8` KV, auto GPU prompt cache up to `~7.75 GiB`, DFlash2, CUDA vision enabled), wait for `/health`, and run a live `/v1/chat/completions` smoke test.

Stop cleanly with `./stop.sh`. Preview the Docker command without launching via `DRY_RUN=1 ./start.sh`.

```bash
curl -s http://127.0.0.1:8000/v1/models

curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a Python fibonacci function."}],
  "max_tokens": 512
}'
```

---

## Updating

```bash
git pull && ./start.sh restart
```

`./start.sh restart` automatically detects patch changes, skips re-downloading and re-verifying already-checked weights, reuses cached CUDA/Zig Docker layers (and BuildKit Zig cache), rebuilds only the patched engine, and restarts the server cleanly.

---

## Requirements

- Linux host with Docker and the NVIDIA Container Toolkit (`--gpus`)
- `1× 64 GB` NVIDIA GPU (`CMP 170HX` / `A100` / `sm_80`)
- `>= 15 GB` free disk under Docker root for the image build + `~45 GB` for checkpoints
- `>= 28 GiB` free host RAM (`HOST_MEM_FLOOR_GIB=28`) — `Qwen4-35B-A3B` streams its `~20.5 GB` 8-bit n-gram PLE table from host RAM without occupying GPU VRAM

---

## Presets & Hardware-Adaptive VRAM Sizing (`40–96+ GB` HBM)

On a `64 GB` CMP 170HX, the `21.35 GiB` text GPU weights, `0.49 GiB` DFlash2 drafter (`8.00 bpw` `plain8` unrotated), `1.52 GiB` (`1,552 MiB` measured) Qwen4 ViT vision tower + scratch (`VISION=1`, default; pass `VISION=0` for text-only), and runtime scratch leave `~37.5 GiB` of HBM for active KV streams and the auto-sized GPU prompt cache (`~20.5 GB` of the checkpoint is the 8-bit n-gram PLE table streamed from host RAM). With `--kv-cache int8` (default), KV storage across the 10 full-attention layers is `13,600 B/tok` (`~13.0 MiB / 1K tokens`) plus `~64 MiB` of fixed Gated DeltaNet/conv/PLE state per stream.

When `AUTO_SCALE=1` (default) and `CONTEXT` / `PARALLEL` are unset (or `auto`), `scripts/config.sh` queries `nvidia-smi` for `GPU_ID` and picks a VRAM-matched default tier (halving `PARALLEL` automatically when `KV_DTYPE=bf16`). Set `AUTO_SCALE=0` or explicit `PARALLEL=` / `CONTEXT=` values to override:

| Detected GPU VRAM | Auto Tier (`int8` KV) | Total Active KV Tokens | Notes |
|---|---|---:|---|
| `< 45,000 MiB` (`40 GB` A100 / CMP) | `4 × 128K` | `0.52M` | Fits comfortably under `40 GiB` |
| `45,000–57,999 MiB` (`48 GB`) | `4 × 256K` | `1.05M` | Leaves room for prompt cache |
| `58,000–73,999 MiB` (`64 GB` CMP 170HX *(default)*) | `8 × 256K` | `2.10M` | `53.21 GiB` active (`VISION=1`) / `51.69 GiB` (`VISION=0`) + `7.75 GiB` auto prompt cache |
| `74,000–89,999 MiB` (`80 GB` unlocked CMP 170HX / A100) | `12 × 256K` | `3.15M` | Full `prefill_step=2048` + `8 GiB` prompt cache |
| `>= 90,000 MiB` (`96 GB+`) | `16 × 256K` | `4.19M` | Max concurrency at full `256K` window |

Explicit preset overrides (any `64 GB+` card; active VRAM shown with `VISION=1`, subtract `1.52 GiB` when `VISION=0`):

| Preset | Command | Active Streams (`PARALLEL × CONTEXT`) | Active VRAM (`VISION=1`) | Auto GPU Prompt Cache |
|---|---|---|---:|---:|
| **`8 × 256K` `int8` KV *(64 GB auto)*** | `./start.sh` | `8 × 256K` (`2.1M` total KV tokens) | `53.21 GiB` *(53.55 GiB post-vision)* | `7.75 GiB` |
| **`12 × 256K` `int8` KV *(80 GB auto)*** | `./start.sh` | `12 × 256K` (`3.15M` total KV tokens) | `~66.8 GiB` | up to `8 GiB` |
| **`16 × 128K` `int8` KV** | `PARALLEL=16 CONTEXT=131072 ./start.sh restart` | `16 × 128K` (`2.1M` total KV tokens) | `~53.6 GiB` | auto |
| **`16 × 192K` `int8` KV *(80 GB swarm)*** | `PARALLEL=16 CONTEXT=196608 ./start.sh restart` | `16 × 192K` (`3.1M` total KV tokens) | `~67.3 GiB` | auto |
| **`4 × 256K` `int8` KV** | `PARALLEL=4 CONTEXT=262144 ./start.sh restart` | `4 × 256K` (`1.0M` total KV tokens) | `~39.6 GiB` | auto |
| **`2 × 1M` `int8` KV** | `PARALLEL=2 CONTEXT=1048576 ./start.sh restart` | `2 × 1M` (`2.1M` total KV tokens, native 1M) | `~52.5 GiB` | auto |

---

## Quality Evaluation (Published Checkpoint Fidelity)

Measured against exact BF16 `Qwen/Qwen4-35B-A3B` with INT8 dynamic activations (batch size 16; `0` weights below `3 bpw`):

| Evaluation Set | Scored Tokens | Forward KL | BF16 Self-Noise | vs. BF16 Self-Noise | Top-1 | Top-5 | Confident Flips (`p ≥ 0.90`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Held-out self-generated replies (`48` conversations) | `41,389` | `0.038936` | `0.022903` | `1.70×` | `94.59%` | `99.84%` | `0.108%` |
| Built-in `fitq eval` benchmark (`48` documents) | `32,102` | `0.027362` | `0.015654` | `1.75×` | `94.32%` | `99.85%` | `0.048%` |

### Served End-to-End Verification (`TensorFold 1.3.10`, `int8` KV + `8.00 bpw` DFlash2)

Measured live through the served OpenAI API (`--kv-cache int8`, FP32 Gated DeltaNet state, live `8.00 bpw` `plain8` DFlash2 drafter, `xgrammar`, model-card sampling `temperature=0.6`, `top_p=0.95`, `top_k=20`, thinking on):

| Benchmark | Result | Details |
|---|---|---|
| **`GSM8K-Platinum`** (`1,209` items) | **`99.26%`** (`1,200 / 1,209`) | `0` token-cap hits, `0` loops |
| **Long-Context (`16K / 64K / 128K`)** (`180` probes) | **`100.0%`** (`180 / 180`) | `RULER` Multi-Key + 5-Hop Variable Tracking + Zero-Overlap `NoLiMa` (`60/60` at `16K`, `60/60` at `64K`, `60/60` at `128K`, `0` loops) |
| **`IFEval`** (`541` prompts / `834` instructions) | **`77.63%`** / **`83.21%`** *(strict)* | Official Google checker, thinking on (`82.26%` prompt / `86.21%` instruction loose) |
| **100-Prompt Loop / JSON Canary** | **`1.0` loop / 100** | **`100%` valid JSON** on all EOS-completed schema prompts (`37 / 37`) |

---

## Performance (`1× CMP 170HX`, `64 GB`, `250 W` Stock, `5.00 bpw`, `--kv-cache int8`, DFlash2)

### `sparkDash PrefillBench` (`4K–256K`, `--context 266240 --parallel 1`)

| Context | Actual Prompt Tokens | Prefill Speed (tok/s) | Median TTFT |
|---|---:|---:|---:|
| `4K` | `4,147` | `12,860.1` | `0.35 s` |
| `8K` | `8,243` | `12,732.7` | `0.68 s` |
| `16K` | `16,431` | `12,422.4` | `1.35 s` |
| `32K` | `32,813` | `11,933.0` | `2.78 s` |
| `64K` | `65,589` | `11,330.2` | `5.82 s` |
| `128K` | `131,122` | `10,553.0` | `12.46 s` |
| `256K` | `262,193` | `9,527.3` | `27.55 s` |

### `sparkDash DecodeBench` (`C1–C16`, `--kv-cache int8`, DFlash2, `temperature 0.7`, `top-k 20`, `max_tokens 400`)
`93 / 93` streams OK (`0` failures; thinking off):

| Concurrency | Prose — Aggregate *(Mean / user)* | Code — Aggregate *(Mean / user)* | Structured — Aggregate *(Mean / user)* |
|---:|---:|---:|---:|
| `1` | `299.4 tok/s` *(299.4)* | `547.8 tok/s` *(547.8)* | `736.4 tok/s` *(736.4)* |
| `2` | `462.3 tok/s` *(236.8)* | `851.8 tok/s` *(433.5)* | `1,164.9 tok/s` *(595.7)* |
| `4` | `677.8 tok/s` *(178.0)* | `1,232.4 tok/s` *(333.6)* | `1,866.8 tok/s` *(493.8)* |
| `8` | `1,046.3 tok/s` *(144.2)* | `1,681.3 tok/s` *(249.2)* | `2,715.2 tok/s` *(370.6)* |
| `16` | `1,418.2 tok/s` *(108.2)* | `1,761.2 tok/s` *(159.5)* | `3,481.1 tok/s` *(247.6)* |

### Kernel Optimizations (`patches/0002-qwen4-sampler-and-gdn-optimizations.patch`)

Six `sm_80` CUDA optimizations layered cleanly on top of `0001-fitq-qwen4-cuda.patch`:
1. **Sliced top-k sampler wiring (`cuda_draw.zig`):** Passes the unused tail of `d.meta` as scratch to `d.draws.drawRows()`, enabling the 31-CTA sliced top-k path instead of single-CTA `tf_draw_rows` (`~430–630 µs` → `~37 µs` at `R=8`).
2. **1-pass `uint4` pigeonhole `slice_top` (`sample_slices.cuh`):** Replaces 20 SMEM scans (`40 __syncthreads()`) with a single vectorized register load, bitonic per-thread max threshold, and warp-prefix compaction (`2.85×–3.24×` faster: `42.8 → 15.0 µs` at `R=8`, `259.5 → 84.0 µs` at `R=64`, `0` mismatches).
3. **Unified 512-thread preloaded-state multi-row GDN (`qwen4_kv8.cu`, `cuda_gdn.zig`):** Hoists `S_0` `ldcs_f4` loads to kernel entry to overlap DRAM latency with conv/norm/WY setup, uses `8 wm × 2 wk` BF16 `m16n8k16` with intra-CTA `ksplit_ws`/`ksplit_oq` (zero global `ys_buf`/atomics), and unifies `batch_max_rows` `2..8` (`30.40 → 16.33 µs/layer` L2-cold at `C=1`, `1.86×`; `23.49 → 17.24 µs/layer` at `C=8`, `1.36×`; 0-bit match vs `multi_split`).
4. **16-row eighth-block narrow `plain8` decode (`fitq_narrow.cuh`, `fitq_dec.cu`, `fitq_p5.zig`, `fitq.zig`):** Eliminates global Split-K (`nks=1`) and atomic reduction for `plain8` narrow projections (`o_proj`, `qkv`, `q_proj`; `44` regs, 0-bit exact): `1.25×–1.66×` faster on `[2048, 4096]` (`11.19 → 8.94 µs` at `M=8`, `19.22 → 11.61 µs` at `M=14`) and `1.25×–2.14×` faster on `[2048, 2048]` / `[4096, 2048]` (`1,203 GB/s`).
5. **Fused MoE FP32 mix + HC writeback + RMSNorm (`qwen4_hc.cu`, `cuda_hc.zig`, `cuda_fitq.zig`, `cuda_gpu.zig`):** Defers `q4_mix_f32` and fuses it directly into `qwen4_hc_writeback_norm_fused` / `qwen4_hc_writeback_vec` (0-bit exact), eliminating `40` kernel launches/round and `[M, 2048]` BF16 branch round-trips (`1.16×–1.47×` faster across `M=4..64`).
6. **Direct-register & Split-K BF16 `hc.down` + `shared.down` (`qwen4_projection.cu`, `cuda_gpu.zig`):** Zero-SMEM K-permuted `uint4` `m16n8k16` (`qwen4_bf16_regtc_w16x8_wk8`, `256` CTAs) for `hc.down [256, 8192]` at `M=2..8` (`9.74 → 8.06 µs`, `1.15×–1.21×`); `32x64_sep + bf16_sk_reduce` (`SK=32`, fused `act_mode=1`, eliminating `80` `hc_act_vec` launches/round) at `M=17..32` & `M=64`; and 128-CTA `tc64_w16x8_wk4` (`sk_inter=1`) for `shared.down [2048, 512]` at `M=2..8` (`6.35 → 5.57 µs`, `1.14×–1.17×`).

Verified on unlocked `128 SM` CMP 170HX cards (`180 W` cap, `--kv-cache int8`, DFlash2 `T=0.7, top_k=20`, `max_tokens=400`; `4K / 32K / 128K` needle-in-a-haystack pass, `test-fitq-host` and `test-qwen4-host` pass):

| Card & Tier | Metric | Stock (`0001`) | Optimized (`0001 + 0002`) | Delta |
|---|---|---:|---:|---:|
| **`64 GB` CMP 170HX** (`8 × 256K`, `1458 MHz` HBM, `180 W`) | Pure decode round time (`C1` / `C2` / `C4` / `C8`, `T=0.7`) | `10.87` / `12.47` / `14.89` / `18.53 ms/rnd` | `10.04` / `11.43` / `14.33` / `17.87 ms/rnd` | **`-0.56` to `-1.04 ms/rnd` (`+3.7%` to `+9.1%`)** |
| **`64 GB` CMP 170HX** (`8 × 256K`, `1458 MHz` HBM, `180 W`) | `sparkDash` Structured (`C1` / `C2` / `C4` / `C8`) | `644.2` / `1,007.7` / `1,412.0` / `1,946.6 tok/s` | `698.0` / `1,117.3` / `1,563.6` / `2,031.6 tok/s` | **`+4.4%` to `+10.9%`** |
| **`80 GB` CMP 170HX** (`12 × 256K`, `1458 MHz` HBM, `180 W`) | Pure decode round time (`C1` / `C2` / `C4` / `C8` / `C12`, `T=0.7`) | `10.56` / `11.70` / `14.14` / `17.61` / `21.85 ms/rnd` | `9.67` / `10.93` / `13.56` / `17.02` / `21.15 ms/rnd` | **`-0.58` to `-0.89 ms/rnd` (`+3.3%` to `+9.2%`)** |
| **`80 GB` CMP 170HX** (`12 × 256K`, `1458 MHz` HBM, `180 W`) | `sparkDash` Structured (`C1` / `C2` / `C8` / `C12`) | `671.4` / `1,129.1` / `2,133.9` / `2,490.3 tok/s` | `748.5` / `1,259.6` / `2,312.2` / `2,500.4* tok/s` | **`+0.4%` to `+11.6%`** |
| **`80 GB` CMP 170HX** (`12 × 256K`, `1458 MHz` HBM, `180 W`) | `sparkDash` `C1` / `C2` / `C12` Code & Prose | Code `541.5` / `822.1` / `1,485.4` · Prose `267.4` / `1,013.5` | Code `678.9` / `975.4` / `1,624.9` · Prose `327.3` / `1,150.4` | **`+9.4%` to `+25.4%`** |
| **`80 GB` CMP 170HX +HBM** (`12 × 256K`, `1728 MHz` HBM, `180 W`) | Pure decode round time (`C1` / `C2` / `C4` / `C8` / `C12`, `T=0.7`) | `9.96` / `11.16` / `13.82` / `17.34` / `21.87 ms/rnd` | `9.32` / `10.26` / `13.32` / `16.98` / `21.25 ms/rnd` | **`-0.36` to `-0.90 ms/rnd` (`+2.1%` to `+8.8%`)** |

<sub>\* `C12` Structured on `80 GB` reported as 3-run median (`2,500.4 tok/s` on `1458 MHz`, `2,494.9 tok/s` on `1728 MHz`; peak `80 GB +HBM` reaches `763.1` C1 / `1,301.7` C2 / `2,345.0` C8 Structured and `343.2` C1 Prose).</sub>

### Memory & Context Optimizations (`patches/0005` & `patches/0006`, contributed by `@nvmmonkey`)

Two lossless patches on top of `0001`–`0004` that cut host RSS after load and reclaim `int8` KV VRAM without changing any model weights or outputs:
1. **[`0005-fitq-page-release.patch`](patches/0005-fitq-page-release.patch):** Releases host pages of GPU-uploaded FITQ records after load-time `pread` integrity hashing and device upload, keeping only the host-read PLE n-gram table and embedding mapped (`MADV_RANDOM`; measured host RSS drop `34.19 GiB → 0.79 GiB` on `3.20 bpw`, `-97.7%`). Optional environment flags (forwarded automatically by `./start.sh`): `TF_FITQ_RELEASE=0`, `TF_FITQ_HASH_READ=mmap`, `TF_FITQ_HASH_DROP=gpu`, and `TF_FITQ_PREFETCH=1` (opt-in background `pread` prefetch, cleanly joined on shutdown).
2. **[`0006-qwen4-int8-kv-ikc-ring.patch`](patches/0006-qwen4-int8-kv-ikc-ring.patch):** Stores the `--kv-cache int8` raw BF16 indexer key cache (`IKC`) in a lossless `8,192`-row ring (`pos & 8191`, ring-aware pooling for both text and `0003` M-RoPE vision paths, prompt-cache tag `qwen4-i8kv-ikr8192-v1`; BF16 KV unchanged), reclaiming `~640 MiB` per `256K` stream (~`5.1 GiB` across `8 × 256K` for extra auto GPU prompt cache or higher concurrency). Bit-identical outputs verified past `8,192` tokens across cold prefill, snapshot save/restore, and live CUDA vision (`compute-sanitizer` `0/0/0`).

---

## Configuration & Environment Overrides

All settings live in [`scripts/config.sh`](scripts/config.sh) and can be overridden via environment variables or a local `.env` file:

| Variable | Default | Purpose |
|---|---|---|
| `GPU_ID` | `0` | Host GPU index passed to Docker `--gpus device=$GPU_ID` |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Listen address and port |
| `AUTO_SCALE` | `1` | `1` auto-sizes `PARALLEL × CONTEXT` from `GPU_ID` VRAM tier; `0` uses static `8 × 256K` |
| `CONTEXT` / `PARALLEL` | `auto` (`8 × 256K` on 64 GB, `12 × 256K` on 80 GB) | Window length and concurrent stream slots (explicit values override `AUTO_SCALE`) |
| `GPU_VRAM_MIB` | *(auto via `nvidia-smi`)* | Override detected GPU VRAM (MiB) for dry-runs or testing |
| `KV_DTYPE` | `int8` | Global KV cache precision (`int8` or `bf16`; auto-scale halves `PARALLEL` for `bf16`) |
| `DRAFTS` | `1` | `1` enables DFlash2 (`--drafter`), `0` passes `--no-drafts` |
| `THINKING` / `REASONING_EFFORT` | `1` / *(unset)* | Thinking mode toggle and effort override |
| `VISION` / `VISION_URLS` | `1` / `0` | Enable Qwen4 CUDA vision (`--vision`, `--vision-urls`; pass `VISION=0` for text-only, saving `~1.52 GiB`) |
| `VISION_MAX_IMAGES` / `VISION_IMAGE_TOKENS` | *(unset)* | Optional per-request image count and per-image token cap (`--vision-max-images`, `--vision-image-tokens`) |
| `PROMPT_CACHE_GIB` | *(auto)* | Cap GPU prompt cache size in GiB |
| `HOST_MEM_FLOOR_GIB` | `28` | Pre-flight host RAM floor in GiB (for `~20.5 GB` host-RAM PLE table) |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `1` | VRAM reserve in GiB |
| `TENSORFOLD_API_KEY` | *(unset)* | Optional bearer token for the API (passed into container by name only) |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token for `scripts/fetch.sh` |
| `MODEL_DIR` / `DRAFTER_DIR` | `$HOME/models/hf/...` | Local checkpoint directories |

Extra CLI arguments passed to `./start.sh` are appended to `tensorfold-native serve` after the defaults.

---

## Layout & Licence

- [`start.sh`](start.sh) / [`stop.sh`](stop.sh) — Container lifecycle, pre-flight checks, smoke test, and graceful shutdown
- [`scripts/`](scripts/) — [`config.sh`](scripts/config.sh), [`prepare.sh`](scripts/prepare.sh), [`fetch.sh`](scripts/fetch.sh), [`banner.sh`](scripts/banner.sh)
- [`patches/`](patches/) — [`0001-fitq-qwen4-cuda.patch`](patches/0001-fitq-qwen4-cuda.patch), [`0002-qwen4-sampler-and-gdn-optimizations.patch`](patches/0002-qwen4-sampler-and-gdn-optimizations.patch), [`0003-qwen4-cuda-vision.patch`](patches/0003-qwen4-cuda-vision.patch), [`0004-qwen4-oct-sparse-prefill-causal-mask.patch`](patches/0004-qwen4-oct-sparse-prefill-causal-mask.patch) (causal mask fix in `int8` KV sparse oct prefill past `2,048` tokens, `@nvmmonkey`), [`0005-fitq-page-release.patch`](patches/0005-fitq-page-release.patch) (host page release for GPU-uploaded FITQ records, `@nvmmonkey`), and [`0006-qwen4-int8-kv-ikc-ring.patch`](patches/0006-qwen4-int8-kv-ikc-ring.patch) (lossless `8,192`-row `int8` KV IKC ring, `@nvmmonkey`) applied on top of pinned upstream TensorFold `1.3.10` (`2866350d5c`)
- **Licence:** Apache License 2.0 (`Copyright 2026 Morrowmake`, see [`LICENSE`](LICENSE)).
