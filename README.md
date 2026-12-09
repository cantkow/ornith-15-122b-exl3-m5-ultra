# Ornith-1.5-122B EXL3 4bpw (KL-Safe 8-bit Backbone) + DFlash2 + Vision + 1M YaRN on Apple Silicon (Metal 4 NAX)

Native Apple Silicon Metal 4 NAX serving recipe for **[ornith-ai/Ornith-1.5-122B](https://huggingface.co/ornith-ai/Ornith-1.5-122B)** (Qwen3.5-MoE 122B-A10B with vision) quantized to **EXL3 4.00 bpw routed experts + KL-safe 8-bit MLX affine backbone + verbatim BF16 vision** ([BobClawblaw/Ornith-1.5-122B-EXL3-4bpw](https://huggingface.co/BobClawblaw/Ornith-1.5-122B-EXL3-4bpw) @ `15868c8953a9`) running in **TensorFold** (`BobClawblaw/TensorFold` branch `feat/qwen4-metal4-unified` @ `d9e384fb6e`) on macOS arm64 (256 GB Apple M5 Ultra verified; 128 GB+ for 256K context).

- **Verified `recipe-harness` gate on 1x Apple M5 Ultra 256 GB (`d9e384fb6e`, 1M YaRN x4):** **10/10** logic (thinking on, **202.0 tok/s**, peak **296.9**), **8/10** logic (thinking off, **207.0 tok/s**), **5/6** vision (**96.1 tok/s**), **18/18** structured (`12/12` drafted == plain, bad regex -> HTTP 400), **9/9** seeded sampling parity, **4/4 exact** speculative parity (**160.4** vs **63.7 tok/s**, **2.52x**, peak **205.0 tok/s** on structured), and **224.6 tok/s** code decode on the ruler.
- **3,611 tok/s cold prefill (+16% to +40% faster than MLX-4bit, 2x faster than MLX-8bit):** 4096-row EXL3 MoE NAX prefill + zero-spill `RM=4` 8-bit `tf_lane_reg` prefill + streaming causal FlashAttention-2 + Metal 4 NAX chunkwise WY Gated DeltaNet (`d9e384fb6e`) hit **3,422.2 tok/s** (2.2K), **3,611.1 tok/s** (8.8K), **3,083.8 tok/s** (35.0K), and **1,733.3 tok/s** (139.9K) under 1M YaRN x4.
- **Verified 1M (`1,048,576`) context via `--rope-yarn 4`:** Exact needle-in-a-haystack recall at **430,944 tokens** (1.64x past the 262,144 native context boundary) at **750.4 tok/s** prefill.
- **KL-safe BF16 LoRA (`v2-a05`) + 8-bit g64 backbone (`61.96 GiB` / `66.53 GB` on disk):** All 48 layers x 256 routed experts are EXL3 4.00 bpw (`54.30 GiB`, mean `gu_snr` `22.85 dB`, `dn_snr` `23.74 dB`); all 373 backbone linears (attention, Gated DeltaNet, shared experts, embeddings, `lm_head`) carry the KL-safe BF16 LoRA merged before 8-bit MLX affine g64 quantization (`6.78 GiB`, `AvgKL = 0.02829` vs BF16, `dPPL = -2.66%` vs BF16); the 27-layer Qwen-VL vision tower stays verbatim BF16 (`860.8 MiB`).
- **Automatic native libraries:** `python3 -m mac build` builds `tensorfold-native` (`ReleaseFast`) plus pinned `libtfgrammar.dylib` (`xgrammar v0.2.8`), `libturbojpeg.0.dylib` (`libjpeg-turbo 3.1.4.1`), and `libwebpdecoder.3.dylib` (`libwebp v1.6.0`) into `../lib`.

**Live `recipe-harness` receipts:** [Target Dashboard](https://bobclawblaw.github.io/recipe-harness/target/ornith-15-122b-exl3-m5/) | [Quick Gate (`20261209-050150-quick`)](https://bobclawblaw.github.io/recipe-harness/target/ornith-15-122b-exl3-m5/20261209-050150-quick/) | [Prefill (`20261209-050452-prefill`)](https://bobclawblaw.github.io/recipe-harness/target/ornith-15-122b-exl3-m5/20261209-050452-prefill/) | [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/ornith-15-122b-exl3-m5/) | [Ledger Markdown](https://github.com/BobClawblaw/recipe-harness/blob/main/stats/ornith-15-122b-exl3-m5.md)

---

## Verified `recipe-harness` Results (`20261209-050150-quick` & `20261209-050452-prefill`)

Served on 1x Apple M5 Ultra (256 GB unified memory, macOS arm64), `engine_commit = d9e384fb6e`, `drafter = incoai/Ornith-1.5-122B-DFlash2@a5ed7396f5f9` (`--drafter-bits 4`), `--context 1048576 --rope-yarn 4 --parallel 1 --prompt-cache-gib 12 --vision`.

### 10-Question Logic Gate (Thinking Off vs Thinking On)

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/ornith-15-122b-exl3-m5/) | [Run `20261209-050150-quick` Dossier](https://bobclawblaw.github.io/recipe-harness/target/ornith-15-122b-exl3-m5/20261209-050150-quick/)

- **Thinking Off** (`max_tokens=4,096`): **8/10 (80.0%)** | **207.0 tok/s** | 2,914 completion tokens | 14.1s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **202.0 tok/s** | 6,719 completion tokens | 11,940 reasoning chars | 33.3s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **FAIL** (`1`, 94.3 tok/s, 0.68s, 64 tok) | **PASS** (`3`, 146.0 tok/s, 6.67s, 974 tok, 2,799c think) | **+thinking fixed** | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ornith-15-122b-exl3-m5/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 138.4 tok/s, 2.39s, 331 tok) | **PASS** (`C`, 174.2 tok/s, 3.18s, 554 tok, 1,066c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ornith-15-122b-exl3-m5/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 197.4 tok/s, 2.46s, 486 tok) | **PASS** (`Bob`, 202.7 tok/s, 4.61s, 934 tok, 2,175c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ornith-15-122b-exl3-m5/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 211.9 tok/s, 1.82s, 385 tok) | **PASS** (`Delta`, 199.0 tok/s, 2.65s, 528 tok, 884c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ornith-15-122b-exl3-m5/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 243.1 tok/s, 0.47s, 114 tok) | **PASS** (`25`, 261.4 tok/s, 0.79s, 206 tok, 197c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ornith-15-122b-exl3-m5/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 278.7 tok/s, 1.10s, 306 tok) | **PASS** (`23`, 293.1 tok/s, 2.72s, 797 tok, 832c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ornith-15-122b-exl3-m5/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 296.3 tok/s, 1.76s, 523 tok) | **PASS** (`68`, 296.9 tok/s, 2.33s, 692 tok, 758c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ornith-15-122b-exl3-m5/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **FAIL** (`23`, 166.2 tok/s, 1.37s, 227 tok) | **PASS** (`21`, 171.0 tok/s, 5.77s, 987 tok, 2,156c think) | **+thinking fixed** | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ornith-15-122b-exl3-m5/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 267.5 tok/s, 1.10s, 294 tok) | **PASS** (`58`, 250.7 tok/s, 3.47s, 869 tok, 777c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ornith-15-122b-exl3-m5/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 198.3 tok/s, 0.93s, 184 tok) | **PASS** (`100`, 164.8 tok/s, 1.08s, 178 tok, 296c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/ornith-15-122b-exl3-m5/dedup-invariant/) |

### Speculative Decoding (`DFlash2 4-bit` vs Undrafted)

Drafted **160.4 tok/s** vs Undrafted **63.7 tok/s** (**2.52x** speedup) | Greedy parity **4/4 EXACT**:

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 118.5 | 63.7 | **1.86x** | 0.07s | **EXACT** (`f0220e25aa82`) |
| `code` | 176.6 | 63.7 | **2.77x** | 0.07s | **EXACT** (`50b252093c8c`) |
| `structured` | **205.0** | 63.6 | **3.22x** | 0.07s | **EXACT** (`d82e65f73769`) |
| `list` | 141.4 | 63.6 | **2.22x** | 0.08s | **EXACT** (`6dbf24099d53`) |

### Decode Ruler (`c=1`) & Capabilities

- **Ruler (fresh):** `115.9` prose / **`224.6`** code / `145.2` structured / `127.1` list (`TTFT 0.05-0.08s`, `4.036 tok/rnd`, `26.34 ms/rnd`)
- **Ruler (after):** `115.7` prose / **`224.5`** code / `144.9` structured / `126.9` list (`TTFT 0.05-0.08s`)
- **Vision (BF16 tower):** **5/6 (83.3%)** at **96.1 tok/s** (`color-shape`, `object-count`, `spatial-layout`, `multi-image-compare`, `chart-bar-max` pass; `ocr-code` returned `C0DE4829` vs `CODE-4829`)
- **Structured Output:** **18/18 obey**, **12/12 `drafted == plain`**, bad regex -> HTTP 400
- **Tools:** **4/5** (missed `named/thinking` at length limit)
- **Sampling & Prompt Cache Turns:** **9/9** seeded parity (repeat and undrafted); cached `5,566 / 5,584` tokens (`TTFT 0.066s`); vision URLs `public 200 / loopback 400 / http 400`

### Cold Prefill (`20261209-050452-prefill`, 1M YaRN x4) vs Prior MLX Builds

| Prompt | This Recipe (EXL3 4bpw + 8-bit bb, 1M YaRN) | Prior MLX-4bit (best, 256K) | Gain vs MLX-4bit | Prior MLX-8bit (best, 256K) | Gain vs MLX-8bit |
|---:|---:|---:|---:|---:|---:|
| **2.2K** | **3,422.2 tok/s** (`0.65s`) | 2,962.8 tok/s (`0.75s`) | **+15.5%** | 1,685.0 tok/s (`1.31s`) | **2.03x** |
| **8.8K** | **3,611.1 tok/s** (`2.43s`) | 2,929.2 tok/s (`2.99s`) | **+23.3%** | 1,730.2 tok/s (`5.08s`) | **2.09x** |
| **35.0K** | **3,083.8 tok/s** (`11.35s`) | 2,203.8 tok/s (`15.89s`) | **+39.9%** | 1,463.0 tok/s (`23.96s`) | **2.11x** |
| **139.9K** | **1,733.3 tok/s** (`80.71s`) | 1,412.9 tok/s (`99.10s`) | **+22.7%** | 1,003.7 tok/s (`139.32s`) | **1.73x** |
| **430.9K** (NIAH) | **750.4 tok/s** (`574.3s`) | - | Exact recall past 262K | - | - |

---

## Quickstart

### Prerequisites
- Apple Silicon Mac (macOS arm64): **256 GB unified memory** recommended for 1M context (`128 GB+` works at 256K with `CONTEXT=262144 ROPE_YARN=0 PARALLEL=1 PROMPT_CACHE_GIB=8`).
- Xcode Command Line Tools (`clang`, `git`), `cmake`, Zig `0.17.0` (matches `.zig-version` in TensorFold), and Python 3.11+ with `huggingface_hub` (`pip install -U huggingface_hub`).

### Run
```bash
git clone https://github.com/BobClawblaw/ornith-15-122b-exl3-m5-ultra.git
cd ornith-15-122b-exl3-m5-ultra

# Validate resolved settings and serve command (no downloads or GPU access)
python3 -m mac validate

# Download pinned HF checkpoint + DFlash2 drafter, build TensorFold Metal 4 + xgrammar + vision codecs, and start
python3 -m mac up

# Check health and host memory
python3 -m mac status

# Send a test prompt
python3 -m mac chat "Explain why chunkwise WY parallelizes linear attention prefill."

# Tail server logs or stop
python3 -m mac logs -n 50
python3 -m mac down
```

### Memory & Concurrency Presets (256 GB Apple M5 Ultra)

| Preset | Command | KV Footprint | Notes |
|---|---|---:|---|
| **1M x 1 (default)** | `python3 -m mac up` | `24 GiB` | Full `1,048,576` context (`--rope-yarn 4`), `12 GiB` cache, zero paging even alongside another GPU service |
| **512K x 2** | `CONTEXT=524288 ROPE_YARN=2 PARALLEL=2 PROMPT_CACHE_GIB=24 python3 -m mac up` | `24 GiB` | 2 concurrent `524,288` streams + `24 GiB` prompt cache |
| **256K x 4** | `CONTEXT=262144 ROPE_YARN=0 PARALLEL=4 PROMPT_CACHE_GIB=32 python3 -m mac up` | `24 GiB` | 4 concurrent native `262,144` streams + `32 GiB` prompt cache (`3,644 tok/s` 8K prefill) |
| **Reference (no drafts)** | `PROFILE=reference python3 -m mac up` | `24 GiB` | Plain target decode (`--no-drafts`, `63.7 tok/s`) |
