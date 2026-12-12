# Run Ornith-1.5-122B Locally on Apple Silicon (EXL3 4bpw + DFlash2 + Vision + 1M Context)

Turnkey macOS serving recipe for **[ornith-ai/Ornith-1.5-122B](https://huggingface.co/ornith-ai/Ornith-1.5-122B)** (Qwen3.5-MoE 122B-A10B with vision) running natively on Apple Silicon Metal 4 via [TensorFold](https://github.com/BobClawblaw/TensorFold/tree/feat/ornith-exl3-metal4) (`feat/ornith-exl3-metal4` @ `4ff5217de9`, rebased onto upstream `ashhart/TensorFold` `main` @ `b333fa36c7`). It serves a local OpenAI-compatible API (`http://0.0.0.0:8888/v1`) with 1M context, vision, tool calling, structured outputs, and toggleable reasoning for Hermes, Open WebUI, Cursor, or any OpenAI client.

> Looking for the abliterated/uncensored build (10/10 thinking logic, 1-2% refusal)? See [BobClawblaw/ornith-15-122b-obliterated-exl3-m5-ultra](https://github.com/BobClawblaw/ornith-15-122b-obliterated-exl3-m5-ultra).

## At a Glance

| | |
|---|---|
| **Model Weights** | [BobClawblaw/Ornith-1.5-122B-EXL3-4bpw](https://huggingface.co/BobClawblaw/Ornith-1.5-122B-EXL3-4bpw) @ `15868c8953a9` (`61.96 GiB` on disk) |
| **Hardware Needed** | Apple Silicon Mac (macOS arm64): **256 GB unified memory** verified for 1M context (**128 GB+** works at 256K) |
| **Decode & Prefill Speed** | Up to **232.3 tok/s** code decode (**2.54x** via 4-bit DFlash2, 4/4 bit-exact parity, peak **317.2 tok/s** thinking logic); **3,443 tok/s** cold prefill (+12% to +32% faster than MLX-4bit) |
| **Context & Features** | **1M (`1,048,576`) context** via static YaRN x4 (exact 430.9K needle recall), BF16 vision (up to 4 images), tool calling, JSON Schema/regex, toggleable `<think>` |
| **Verified Quality** | **10/10 (100%)** thinking logic, **8/10** non-thinking logic, **5/6** vision, **18/18** structured, **9/9** sampling, **4/4** chained multi-turn, **PASS** `agentic-hermes` (`AvgKL = 0.02829`, `dPPL = -2.66%` vs BF16) |
| **API Endpoint** | `http://0.0.0.0:8888/v1` (OpenAI-compatible `/v1/chat/completions`, `/v1/models`, model `Ornith-1.5-122B`) |
| **Live Telemetry** | [Target Dashboard](https://recipes.c21r.com/target/ornith-15-122b-exl3-m5/) \| [Quick Gate](https://recipes.c21r.com/target/ornith-15-122b-exl3-m5/20261212-232507-quick/) \| [Prefill](https://recipes.c21r.com/target/ornith-15-122b-exl3-m5/20261212-232938-prefill/) \| [10-Question Logic](https://recipes.c21r.com/logic/ornith-15-122b-exl3-m5/) |

---

## Quickstart

### Prerequisites
- **Mac:** Apple Silicon (macOS arm64) with **256 GB unified memory** recommended for 1M context (`128 GB+` works at 256K using `CONTEXT=262144 ROPE_YARN=0 PARALLEL=1 PROMPT_CACHE_GIB=8`).
- **Tools:** Xcode Command Line Tools (`clang`, `git`), `cmake`, Zig `0.17.0` (matches `.zig-version` in TensorFold), and Python 3.11+ with `huggingface_hub` (`pip install -U huggingface_hub`).

### Start the Server
```bash
git clone https://github.com/BobClawblaw/ornith-15-122b-exl3-m5-ultra.git
cd ornith-15-122b-exl3-m5-ultra

# 1. Optional dry-run to inspect the exact serve command (no downloads or GPU usage)
python3 -m mac validate

# 2. Download pinned weights + DFlash2 drafter, build TensorFold Metal 4 + codecs, and start on 0.0.0.0:8888
python3 -m mac up

# 3. Check status, send a test prompt, view logs, or stop
python3 -m mac status
python3 -m mac chat "Explain why chunkwise WY parallelizes linear attention prefill."
python3 -m mac logs -n 50
python3 -m mac down
```

### Memory & Concurrency Presets (256 GB Apple M5 Ultra)

| Preset | Command | KV Footprint | Notes |
|---|---|---:|---|
| **1M x 1 (default)** | `python3 -m mac up` | `24 GiB` | Full `1,048,576` context (`--rope-yarn 4`), `12 GiB` cache, zero paging even alongside another GPU service |
| **512K x 2** | `CONTEXT=524288 ROPE_YARN=2 PARALLEL=2 PROMPT_CACHE_GIB=24 python3 -m mac up` | `24 GiB` | 2 concurrent `524,288` streams + `24 GiB` prompt cache |
| **256K x 4** | `CONTEXT=262144 ROPE_YARN=0 PARALLEL=4 PROMPT_CACHE_GIB=32 python3 -m mac up` | `24 GiB` | 4 concurrent native `262,144` streams + `32 GiB` prompt cache |
| **128 GB Mac** | `CONTEXT=262144 ROPE_YARN=0 PARALLEL=1 PROMPT_CACHE_GIB=8 python3 -m mac up` | `6 GiB` | Lower-RAM Apple Silicon Macs |
| **Reference (no drafts)** | `PROFILE=reference python3 -m mac up` | `24 GiB` | Plain target decode (`--no-drafts`, `62.1 tok/s`) |

---

## Architecture & Quantization Details

- **KL-Safe BF16 LoRA (`v2-a05`) + 8-bit g64 Backbone (`61.96 GiB` / `66.53 GB` on disk):** All 48 layers x 256 routed experts are EXL3 4.00 bpw (`54.30 GiB`, mean `gu_snr` `22.85 dB`, `dn_snr` `23.74 dB`); all 373 backbone linears (attention, Gated DeltaNet, shared experts, embeddings, `lm_head`) carry the KL-safe BF16 LoRA merged before 8-bit MLX affine g64 quantization (`6.78 GiB`, `AvgKL = 0.02829` vs BF16, `dPPL = -2.66%` vs BF16); the 27-layer Qwen-VL vision tower stays verbatim BF16 (`860.8 MiB`).
- **Metal 4 NAX Kernels (`4ff5217de9` on upstream `b333fa36c7`):** 4096-row EXL3 MoE NAX prefill (with upstream FP32 accumulator precision) + zero-spill `RM=4` 8-bit `tf_lane_reg` prefill + streaming causal FlashAttention-2 + Metal 4 NAX chunkwise WY Gated DeltaNet + `--rope-yarn` static YaRN.
- **Automatic Native Libraries:** `python3 -m mac build` compiles `tensorfold-native` (`ReleaseFast`) plus pinned `libtfgrammar.dylib` (`xgrammar v0.2.8`), `libturbojpeg.0.dylib` (`libjpeg-turbo 3.1.4.1`), and `libwebpdecoder.3.dylib` (`libwebp v1.6.0`) into `../lib`.

---

## Verified `recipe-harness` Results (`20261212-232507-quick` & `20261212-232938-prefill`)

Live receipts: [Target Dashboard](https://recipes.c21r.com/target/ornith-15-122b-exl3-m5/) | [Quick Gate (`20261212-232507-quick`)](https://recipes.c21r.com/target/ornith-15-122b-exl3-m5/20261212-232507-quick/) | [Prefill (`20261212-232938-prefill`)](https://recipes.c21r.com/target/ornith-15-122b-exl3-m5/20261212-232938-prefill/) | [10-Question Logic Gate](https://recipes.c21r.com/logic/ornith-15-122b-exl3-m5/) | [Ledger Markdown](https://github.com/BobClawblaw/recipe-harness/blob/main/stats/ornith-15-122b-exl3-m5.md)

Served on 1x Apple M5 Ultra (256 GB unified memory, macOS arm64), `engine_commit = 4ff5217de9` (rebased onto upstream `ashhart/TensorFold` `main` `b333fa36c7`), `drafter = incoai/Ornith-1.5-122B-DFlash2@a5ed7396f5f9` (`--drafter-bits 4`), `--context 1048576 --rope-yarn 4 --parallel 1 --prompt-cache-gib 12 --vision`.

### 10-Question Logic Gate (Thinking Off vs Thinking On)

- **Thinking Off** (`max_tokens=4,096`): **8/10 (80.0%)** | **189.7 tok/s** | 2,667 completion tokens | 14.1s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **204.0 tok/s** | 7,329 completion tokens | 12,556 reasoning chars | 35.9s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **FAIL** (`1`, 94.3 tok/s, 0.75s, 71 tok) | **PASS** (`3`, 144.7 tok/s, 8.17s, 1,183 tok, 3,040c think) | **+thinking fixed** | [Before/After](https://recipes.c21r.com/logic/ornith-15-122b-exl3-m5/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 143.0 tok/s, 1.87s, 267 tok) | **PASS** (`C`, 172.8 tok/s, 3.55s, 614 tok, 1,200c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ornith-15-122b-exl3-m5/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 182.9 tok/s, 2.26s, 414 tok) | **PASS** (`Bob`, 198.0 tok/s, 4.71s, 932 tok, 2,209c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ornith-15-122b-exl3-m5/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 188.1 tok/s, 1.74s, 328 tok) | **PASS** (`Delta`, 217.1 tok/s, 2.67s, 580 tok, 927c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ornith-15-122b-exl3-m5/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 245.7 tok/s, 0.46s, 114 tok) | **PASS** (`25`, 257.5 tok/s, 1.13s, 292 tok, 209c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ornith-15-122b-exl3-m5/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 275.9 tok/s, 1.11s, 306 tok) | **PASS** (`23`, 298.8 tok/s, 2.75s, 822 tok, 870c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ornith-15-122b-exl3-m5/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 219.6 tok/s, 1.12s, 246 tok) | **PASS** (`68`, **317.2 tok/s**, 2.54s, 806 tok, 940c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ornith-15-122b-exl3-m5/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **FAIL** (`23`, 163.3 tok/s, 2.01s, 328 tok) | **PASS** (`21`, 155.5 tok/s, 5.27s, 819 tok, 1,842c think) | **+thinking fixed** | [Before/After](https://recipes.c21r.com/logic/ornith-15-122b-exl3-m5/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 243.3 tok/s, 1.50s, 365 tok) | **PASS** (`58`, 269.1 tok/s, 4.17s, 1,121 tok, 1,094c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ornith-15-122b-exl3-m5/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 185.7 tok/s, 1.23s, 228 tok) | **PASS** (`100`, 167.9 tok/s, 0.95s, 160 tok, 225c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ornith-15-122b-exl3-m5/dedup-invariant/) |

### Speculative Decoding (`DFlash2 4-bit` vs Undrafted)

Drafted **157.8 tok/s** vs Undrafted **62.1 tok/s** (**2.54x** speedup, `5.07 tok/rnd`, `27%` accept, `32.1 ms/rnd`) | Greedy parity **4/4 EXACT**:

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 110.8 | 62.1 | **1.78x** | 0.07s | **EXACT** (`28073c244ddb`) |
| `code` | 163.3 | 62.0 | **2.63x** | 0.07s | **EXACT** (`2ffffddb28ea`) |
| `structured` | **209.4** | 62.1 | **3.37x** | 0.08s | **EXACT** (`774910b7a76a`) |
| `list` | 147.5 | 62.1 | **2.38x** | 0.08s | **EXACT** (`f5683fd6d576`) |

### Decode Ruler (`c=1`) & Capabilities

- **Ruler (fresh):** `107.7` prose / **`232.3`** code / `145.8` structured / `137.6` list (`TTFT 0.05-0.08s`, `4.531 tok/rnd`, `29.07 ms/rnd`)
- **Ruler (after):** `107.7` prose / **`232.2`** code / `145.9` structured / `136.9` list (`TTFT 0.05-0.08s`, `4.531 tok/rnd`, `29.10 ms/rnd`)
- **Agentic & Multi-Turn:** `agentic-hermes` **PASS** (6 replies, 4/4 trail modules, 0 repeat reads, turn 1 **3,289.9 tok/s**, 88.8% warm cache, avg TTFT 0.84s); `chain` **PASS 4/4**; `ttft-hello` **PASS** (38-74 ms TTFT); `story` **PASS** (direct 73.9 tok/s 488w, thinking 78.7 tok/s 593w)
- **Vision (BF16 tower):** **5/6 (83.3%)** at **85.1 tok/s** (`color-shape`, `object-count`, `spatial-layout`, `multi-image-compare`, `chart-bar-max` pass; `ocr-code` returned `C60E-4829` vs `CODE-4829`)
- **Structured Output:** **18/18 obey**, **12/12 `drafted == plain`**, bad regex -> HTTP 400
- **Tools & ASM:** Tools **4/5** (missed `named/thinking`); ASM **3/4** (`157.4 tok/s`; passed `linux-x86-asm` direct/thinking and `apple-silicon-asm` thinking)
- **Sampling & Prompt Cache Turns:** **9/9** seeded parity (repeat and undrafted); cached `5,589 / 5,607` tokens (`TTFT 0.068s`); vision URLs `public 200 / loopback 400 / http 400`

### Cold Prefill (`20261212-232938-prefill`, 1M YaRN x4) vs Prior MLX Builds

| Prompt | This Recipe (EXL3 4bpw + 8-bit bb, 1M YaRN) | Prior MLX-4bit (best, 256K) | Gain vs MLX-4bit | Prior MLX-8bit (best, 256K) | Gain vs MLX-8bit |
|---:|---:|---:|---:|---:|---:|
| **2.2K** | **3,323.4 tok/s** (`0.67s`) | 2,962.8 tok/s (`0.75s`) | **+12.2%** | 1,685.0 tok/s (`1.31s`) | **1.97x** |
| **8.8K** | **3,406.8 tok/s** (`2.57s`) | 2,929.2 tok/s (`2.99s`) | **+16.3%** | 1,730.2 tok/s (`5.08s`) | **1.97x** |
| **35.0K** | **2,904.7 tok/s** (`12.07s`) | 2,203.8 tok/s (`15.89s`) | **+31.8%** | 1,463.0 tok/s (`23.96s`) | **1.99x** |
| **139.7K** | **1,645.7 tok/s** (`84.90s`) | 1,412.9 tok/s (`99.10s`) | **+16.5%** | 1,003.7 tok/s (`139.32s`) | **1.64x** |
| **430.9K** (NIAH) | **750.4 tok/s** (`574.3s`) | - | Exact recall past 262K | - | - |

## License

MIT (`LICENSE`). See `NOTICE` for upstream model, drafter, TensorFold, and native codec attributions.
