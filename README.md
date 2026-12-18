# LumiServe-llm

**Pure Rust (0 external crates) + custom CUDA PTX sparse MoE inference engine and OpenAI-compatible SSE server for low-VRAM GPUs on Windows and Linux.**

LumiServe-llm is a fork of [FerrousLLM](https://github.com/rohitrppatil9188/ferrous-llm) focused on serving huge 25 GB to 53+ GB local MoE models on consumer 4 GB to 8 GB GPUs without Out-of-Memory crashes or OS swap thrashing, built from the ground up for frontends like **Lumiverse**, **SillyTavern**, **OpenWebUI**, and OpenAI SDKs.

- **Zero Dependencies, Single Binary:** Pure Rust `std` + direct OS FFI (`kernel32.dll` on Windows; `io_uring` + `O_DIRECT` + `mmap` on Linux) + dynamic CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`). No Python, no PyTorch, no Ollama, and no `llama.cpp` runtime needed.
- **Built-in OpenAI HTTP/SSE Server (`serve`):** Full streaming SSE with `TCP_NODELAY`, 5-second `: prefill` keep-alives, instant client-disconnect/Stop abort, live prefill/decode telemetry, incremental KV/recurrent prefix cache reuse, `[THINK]`/`<think>` reasoning extraction, and **Multimodal Vision** (`image_url` base64 data URIs & local paths via layer-streamed GPU `mmproj` encoders).
- **NemoChonk-Nano-95B-A7B at 50K+ Context:** Multi-shard GGUF streaming (`53.36 GB` MXFP4), DeepSeek Sparse Attention (`DSA` top-2048 indexer), Gated Delta Product (`R=3`), Wide-Residual Hyper-Connections (`HC=3`), and `blk.40` MTP speculative decoding.
- **195 T/s Layer-by-Layer GPU-Streamed Prefill:** Reads each SSD expert layer once per 12K-token window and computes it on the GPU via custom 64x32x32 shared-memory tiled MXFP4 GEMM kernels, prefilling **11,025 tokens in 56.5 seconds** on an 8 GB RTX 4070 Laptop GPU (10x faster than chunked CPU prefill).
- **Safe 3-Tier Per-Expert Memory Engine:** Automatically budgets VRAM and system RAM (up to 128 GB+) while always leaving at least 1.5 to 2 GB free for your OS.

---

## Benchmarks

### 1. NemoChonk-Nano-95B-A7B at 50K Context (RTX 4070 Laptop 8 GB VRAM + 32 GB RAM)

Tested on `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE` (2 shards, `53.36 GB`, `ctx=50000`, `DSA=active`):

| Workload | Result | Notes |
| :--- | :--- | :--- |
| **Model load (`53.36 GB`, 2 shards)** | **`2.8s`** (`6.45 GB` VRAM) | 432 Tier-0 VRAM slots + ~4,460 Tier-1 RAM slots |
| **11,025-token prompt prefill** | **`195.0 T/s`** (`56.55s`) | 10.0x faster than `B=16` (`19.6 T/s` / ~9.4 min); exact needle recall at 11K |
| **Turn 2 multi-turn follow-up (SSE)** | **`1.12s` TTFT** | Reused 53/66 cached prefix tokens (only 13 new tokens evaluated) |
| **Warm decode (`ctx=50000`, `DSA=active`)** | **`7.2 to 13.2 T/s`** | Reaches 94%+ combined VRAM+RAM expert hit rate on Turn 2+ |

### 2. 4 GB VRAM Laptop Head-to-Head vs `llama.cpp` & `Ollama`

Measured by upstream [FerrousLLM](https://github.com/rohitrppatil9188/ferrous-llm) on an NVIDIA RTX 3050 Laptop (4 GB VRAM) + 16 GB RAM (`ctx=1024`, 6 CPU threads, greedy decoding, AC power):

![Benchmark Comparison vs llama.cpp and Ollama](benchmarks/benchmark_comparison.png)

| Model | File Size | `llama.cpp b13363` | `Ollama v0.40.14` | **LumiServe / FerrousLLM** | Speedup |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **LFM2.5-8B-A1B** (`Q6_K`) | `6.96 GB` | `11.2 T/s` | `15.1 T/s` *(36s load)* | **`53.7 T/s`** warm / `25.2` cold *(peak `57.7`, 6.5s load)* | **`4.8x`** vs llama.cpp / **`3.6x`** vs Ollama |
| **Qwen3-30B-A3B** (`Q2_K`) | `11.26 GB` | `7.2 T/s` | `15.0 T/s` *(36s cold TTFT)* | **`42.1 T/s`** warm / `21.9` cold *(peak `46.4`, 2s TTFT)* | **`5.9x`** vs llama.cpp / **`2.8x`** vs Ollama |
| **Qwen3-30B-A3B** (`Q6_K`) | **`25.09 GB`** | `1.59 T/s` | **Crashed (OOM)** | **`8.58 T/s`** warm / `5.09` cold *(4 to 6 T/s w/ apps open)* | **`5.4x`** vs llama.cpp *(runs where Ollama crashes)* |
| **Qwen4-35B-A3B** (`UD-Q6_K` + Engram) | **`50.95 GB`** | Could not load split | **Crashed (OOM)** | **`10.6 T/s`** prose / **`9.9 to 11.1 T/s`** code *(~7 cold)* | **Runs full 51 GB 6-bit model on 4 GB VRAM** |

> Full methodology and raw logs are archived in [HEAD_TO_HEAD_BENCHMARK.md](HEAD_TO_HEAD_BENCHMARK.md), [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md), [`benchmarks/raw_logs/`](benchmarks/raw_logs/), and [`benchmarks/reproduce.ps1`](benchmarks/reproduce.ps1).

---

## System Requirements

- **OS:** 64-bit **Windows 10/11** or **Linux** (x86-64 Intel or AMD CPU with AVX2 or AVX-512 VNNI).
- **GPU:** Any NVIDIA **GTX 16xx, RTX 20xx, RTX 30xx, RTX 40xx, or RTX 50xx** laptop or desktop GPU.
- **NVIDIA Driver:** Standard Windows or Linux driver from **2023 onward (528+ / CUDA 12.0+)**. Embedded portable **PTX (`sm_75`)** kernels run across older cards and JIT natively onto RTX 40xx/50xx GPUs (no CUDA Toolkit required at runtime).
- **RAM:** 8 GB to 128 GB+ (auto-scaled while preserving OS headroom).

---

## Building From Source (Windows & Linux)

### Prerequisites
- [Rust](https://rustup.rs/) (`rustc >= 1.85`, edition 2024)
- C/C++ compiler: Visual Studio C++ Build Tools (MSVC) on Windows, or GCC/Clang on Linux
- [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (`nvcc` in `CUDA_PATH`/`CUDA_HOME`, `/usr/local/cuda`, `/opt/cuda`, or `PATH`; Linux also supports falling back to `libnvrtc.so`)

### Clone & Build

**Windows (PowerShell):**
```powershell
git clone https://github.com/Archkr/LumiServe-llm.git
cd LumiServe-llm
cargo build --release
```

**Linux (bash):**
```bash
git clone https://github.com/Archkr/LumiServe-llm.git
cd LumiServe-llm
cargo build --release
```

Optional build-time environment variables:
- `LUMISERVE_CUDA_ARCH` (also accepts `FERROUS_CUDA_ARCH`): target a specific GPU architecture such as `sm_86` (RTX 30xx), `sm_89` (RTX 40xx), or `sm_120` (RTX 50xx). Defaults to universal `sm_75`.
- `LUMISERVE_USE_NVRTC=1` (Linux): compile CUDA kernels with `libnvrtc.so` instead of `nvcc`.
- `LUMISERVE_CUDA_HOST_COMPILER` (Linux): override the host C++ compiler passed to `nvcc`.

### Verify Math, Server & GPU Kernels (16 Unit Tests)

```bash
cargo test --release -- --nocapture
```

---

## OpenAI-Compatible API Server (`serve`)

Start the server and point **Lumiverse**, **SillyTavern**, **OpenWebUI**, or any OpenAI-compatible client to `http://127.0.0.1:8080/v1` (any placeholder API key works).

**Windows (PowerShell):**
```powershell
.\target\release\lumiserve-llm.exe serve `
  --model "C:\path\to\NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf" `
  --ctx 50000 `
  --host 127.0.0.1 `
  --port 8080
```

**Linux (bash):**
```bash
./target/release/lumiserve-llm serve \
  --model ./models/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf \
  --ctx 50000 \
  --host 127.0.0.1 \
  --port 8080
```

*(For split GGUF models like `*-00001-of-00002.gguf`, pass the first shard; LumiServe-llm automatically discovers and opens all remaining shards in the same folder.)*

### Supported Routes

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health` (`/v1/health`) | Liveness check (`{"status":"ok"}`) |
| `GET /v1/models` (`/models`) | Lists loaded model ID and `max_model_len` |
| `GET /props` | Exposes `n_ctx` and `total_slots` for Lumiverse / SillyTavern auto-detection |
| `POST /v1/chat/completions` (`/chat/completions`) | OpenAI chat completions (SSE streaming and non-streaming JSON) |
| `POST /v1/completions` (`/completions`) | Raw text completions (SSE streaming and non-streaming JSON) |
| `POST /tokenize` (`/v1/tokenize`) | Token IDs and exact token count helper |
| `OPTIONS *` | Full CORS preflight headers |

### Server Capabilities
- **Incremental Prefix Cache Reuse:** Multi-turn conversations automatically reuse cached KV, DSA, GDP, and GDN states whenever a prompt extends the previous turn, evaluating only the new suffix tokens.
- **Live Terminal Progress & SSE Keep-Alives:** Logs request arrival, live prefill progress (`%`, `T/s`, `ETA`), and live decode throughput (`T/s`, `phase=thinking|content`). During long prefills, sends `: prefill` SSE comments every 5 seconds to prevent client timeouts and immediately aborts prefill or decode if the client disconnects or clicks Stop.
- **Reasoning Controls:** Splits `[THINK]...[/THINK]` (NemoChonk / Mistral v15) and `<think>...</think>` (Qwen3/Qwen4) into OpenAI-style `reasoning_content` deltas and re-injects `reasoning_content` across turns (`--reasoning-format none` keeps raw tags inline). Pass `--no-reasoning-preserve` to strip prior assistant reasoning blocks from multi-turn prompts, and `--reasoning-budget <N>` (plus optional `--reasoning-budget-message <TEXT>`) to cap thinking tokens in SSE chat streaming.
- **Disk Prompt Cache & State Checkpoints:** `--cache-disk <DIR>` (with `--cache-disk-max-size` and `--cache-disk-min-tokens`) persists NemoChonk KV, indexer, GDP recurrent, and MTP `pending_h` state snapshots to SSD across chat switches and restarts. `--ctx-checkpoints <N>` (spaced by `--checkpoint-min-step <N>`) keeps periodic in-RAM snapshots for fast rewind on hybrid recurrent models.
- **Tool Calling & Schema Validation:** Parses Mistral `[TOOL_CALLS]name[ARGS]{...}` and `<tool_call>{...}</tool_call>` outputs into OpenAI `tool_calls` (with `finish_reason: "tool_calls"`) on non-streaming chat responses. Includes a zero-dependency JSON prefix/schema validator (`src/grammar.rs`, `Sampler::sample_constrained`) and parses `response_format` (`json_object` / `json_schema`).
- **Per-Request Sampling Overrides:** Accepts `temperature`, `top_p`, `top_k` (`0` = disabled), `min_p`, `repeat_penalty` / `repetition_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty`, `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `xtc_probability`, `xtc_threshold`, `max_tokens` / `max_completion_tokens` / `n_predict`, `stop` (string or array), `seed`, `stream`, `stream_options.include_usage`, `reasoning_budget`, and `reasoning_effort` (`low`/`high`/`max` on NemoChonk; `off`/`low`/`medium`/`high` on Qwen4). Server defaults (`temp=0.7`, `top_p=0.95`, `top_k=40`, `max_tokens=2048`) can also be set via CLI flags.

---

## CLI Usage (`chat`, `run`, `bench`, `profile`, `info`)

```bash
# Interactive live-streaming terminal chat
./target/release/lumiserve-llm chat --model ./models/LFM2.5-8B-A1B-Q6_K.gguf --ctx 2048

# Single prompt execution
./target/release/lumiserve-llm run --model ./models/Qwen3-30B-A3B-Q2_K.gguf \
  --prompt "Explain sparse Mixture-of-Experts simply." --chat --max-tokens 128

# Benchmark throughput with full VRAM / RAM / NVMe telemetry
./target/release/lumiserve-llm bench --model ./models/LFM2.5-8B-A1B-Q6_K.gguf \
  --max-tokens 64 --ctx 1024 --runs 3 --chat

# Inspect GGUF metadata, shard count, and tensor quantization breakdown
./target/release/lumiserve-llm info --model ./models/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf

# Run Qwen4-35B-A3B (51 GB) with built-in MTP speculative decoding + 0 MB RAM Engram
./target/release/lumiserve-llm chat --model ./models/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf \
  --spec mtp --spec-k 3 --no-think --ctx 2048
```

In interactive `chat` mode, type `/think` to toggle reasoning, `/stats` for cache and speed telemetry, `/clear` to reset context while keeping hot experts in VRAM, or `/exit` to quit.

### Key CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model`, `-m <PATH>` | *(required)* | Path to GGUF v2/v3 file (first shard for split models) |
| `--ctx`, `-c <N>` | `2048` | Max context / KV cache length (enables DSA on NemoChonk above `2048`) |
| `--kv-quant <TYPE>` | `f16` | Quantize both K and V caches (`f16`, `q8_0`, `q5_0`, `q4_1`, `q4_0`) to cut long-context VRAM by up to 72% |
| `--cache-type-k`, `-ctk <TYPE>` | `f16` | Override K cache quant independently (e.g. `-ctk q8_0 -ctv q4_1`) |
| `--cache-type-v`, `-ctv <TYPE>` | `f16` | Override V cache quant independently |
| `--host <ADDR>` | `127.0.0.1` | Bind address for `serve` |
| `--port <N>` | `8080` | TCP port for `serve` |
| `--alias`, `-a <NAME>` | *(auto)* | Override served model ID/name for `serve` (default: derived from GGUF filename) |
| `--reasoning-format <M>` | `auto` | Reasoning split in `serve`: `auto` (`reasoning_content`) or `none` (inline) |
| `--max-tokens`, `-n <N>` | `128` (`512` chat, `2048` serve) | Max generated tokens |
| `--temp <F>` | `0.0` (`0.7` chat/serve) | Sampling temperature (`0.0` uses GPU argmax fast path) |
| `--top-k <N>` / `--top-p <F>` | `40` / `0.9` (`0.95` serve) | Top-K (`0` = disabled) and nucleus sampling |
| `--min-p <F>` | `0.0` | Min-P probability truncation relative to top token (`0.0` = disabled) |
| `--repeat-penalty <F>` | `1.0` (`1.08` chat) | Repetition penalty |
| `--presence-penalty <F>` / `--frequency-penalty <F>` | `0.0` / `0.0` | Additive presence and count-scaled frequency penalties |
| `--dry-multiplier <F>` | `0.0` | DRY suffix-match penalty multiplier (`--dry-base`, `--dry-allowed-length`, `--dry-penalty-last-n`) |
| `--xtc-probability <F>` / `--xtc-threshold <F>` | `0.0` / `0.10` | XTC (Exclude Top Choices) probability and threshold |
| `--vram-mb <N>` / `--ram-mb <N>` | `0` (auto) | Explicit VRAM or RAM expert cache budget in MiB |
| `--threads`, `-t <N>` | `0` (auto) | CPU worker threads for Tier-1 RAM experts |
| `--spec <MODE>` | `none` | Speculative decoding: `none`, `ngram`, `ngram-mod`, `ngram+mtp`, `draft`, `mtp`, `dflash2` |
| `--spec-k <N>` | `4` | Speculative lookahead tokens `K` |
| `--spec-ngram-match` / `--spec-ngram-min` / `--spec-ngram-max` | `12` / `2` / `16` | Lookup length and draft bounds for `ngram-mod` / `ngram+mtp` |
| `--draft-model <PATH>` | *(none)* | Draft GGUF for `--spec draft` or `--spec dflash2` |
| `--mtp-model <PATH>` | *(auto)* | Sidecar MTP GGUF (auto-detected `mtp*.gguf` from model folder when MTP is enabled) |
| `--no-reasoning-preserve` | *(off)* | Strip prior assistant reasoning blocks from multi-turn prompts |
| `--reasoning-budget <N>` | *(unlimited)* | Max tokens inside thinking block in SSE chat streaming (`--reasoning-budget-message <TEXT>`) |
| `--cache-disk`, `-cdisk <DIR>` | *(disabled)* | Persist NemoChonk prompt/KV/GDP state snapshots to SSD |
| `--cache-disk-max-size <MIB>` / `--cache-disk-min-tokens <N>` | `8192` / `1024` | Max `--cache-disk` directory size and minimum prompt length to persist |
| `--ctx-checkpoints`, `-ctxcp <N>` | `0` | Max in-RAM periodic hybrid state checkpoints |
| `--checkpoint-min-step`, `-cms <N>` | `4096` | Minimum token spacing between in-RAM state checkpoints |
| `--ple <PATH>` | *(auto)* | Split-2 PLE Engram GGUF for Qwen4-35B-A3B |
| `--mmproj <PATH>` | *(auto)* | Vision projector GGUF (`mmproj*.gguf`, auto-detected from model folder; `--no-mmproj` to disable) |
| `--image`, `-i <PATH>` | *(none)* | Attach image(s) for `run` / `bench` / `profile` (repeatable); `/image <path>` in `chat` |
| `--image-max-tokens <N>` | `576` | Max visual tokens per image (`576` = `768x768` on Qwen4) |
| `--think` / `--no-think` | *(auto)* | Force reasoning block ON or OFF when supported |

---

## Supported Architectures, Quantizations & Limitations

Because LumiServe-llm is implemented from scratch rather than wrapping `llama.cpp`, it supports specific architectures and GGUF quantizations:

### Supported Today
- **MoE Architectures:**
  - `NemoChonk` (`nemochonk`, e.g. `mistralai/NemoChonk-Nano-95B-A7B-Preview`): Wide-Residual `HC=3`, Gated Delta Product `R=3`, NoPE MQA + DeepSeek Sparse Attention top-2048, MXFP4 Latent Shortcut MoE, multi-shard Direct I/O, Mistral v15 chat template, optional `blk.40` MTP.
  - `Qwen4-MoE` (`qwen4exp`): Hyper-Connections, Gated Delta Net, FullAttn `HD=256`, SSD-Direct PLE Engram, built-in MTP, DFlash2 block-diffusion drafting.
  - `Qwen3-MoE` (`qwen3moe`, e.g. 30B-A3B).
  - `LFM2 / LFM2.5-MoE` (`lfm2moe`, e.g. 8B-A1B, 24B-A2B): ShortConv + GQA + MoE.
  - `gpt-oss` (`gpt-oss`, e.g. 20B): MXFP4 + SwiGLU-OAI + Attention Sinks.
- **Dense Architectures:** `Llama` / `Mistral` / `SmolLM` (`llama`), `Qwen2 / Qwen2.5` (`qwen2`), `Qwen3` (`qwen3`).
- **Multimodal Vision (`--mmproj`):** Qwen3-VL / Qwen4-VL (`qwen3vl_merger` with Interleaved M-RoPE) and Pixtral (`pixtral`, ready for NemoChonk / Mistral `mmproj` files) via layer-streamed GPU execution (`0 MiB` persistent VRAM), OpenAI `image_url` / base64 API, and CLI `--image` / `/image`.
- **GGUF Quantizations:** `Q2_K`, `Q3_K`, `Q4_K` (`Q4_K_M`/`Q4_K_S`), `Q5_K`, `Q6_K`, `Q4_0`, `Q5_0`, `Q8_0`, `MXFP4`, `F16`, `BF16`, `F32` (single-file and multi-shard `*-00001-of-0000N.gguf`).

### Not Supported Yet
- **Architectures:** Gemma 2/3, Phi-3/4, DeepSeek-V3 (MLA), and Qwen3.5/3.8 hybrid-dense. Unsupported GGUF architectures exit cleanly at load time.
- **Quantizations:** I-quants (`IQ1`, `IQ2`, `IQ3`, `IQ4_XS`/`IQ4_NL`) and legacy `Q4_1`/`Q5_1`.
- **Hardware / OS:** Requires an NVIDIA GPU on 64-bit Windows or Linux (x86-64). No CPU-only fallback, AMD/Intel GPU backend, macOS, or ARM builds yet.

---

## Under the Hood

### 3-Tier Per-Expert Memory Hierarchy

Instead of offloading whole layers and letting OS `mmap` thrash your page cache, LumiServe-llm manages experts individually across three tiers:

```text
+-----------------------------------------------------------------------+
|  Tier 0: GPU VRAM (Safe Auto-Budget)                                  |
|  * Keeps 100% of Attention / GDP / GDN / ShortConv / Shared layers    |
|  * Dynamic per-expert LFU/LRU hot-cache across ALL MoE layers         |
+-----------------------------------^-----------------------------------+
                                    | Async PCIe Swap-Demote
+-----------------------------------v-----------------------------------+
|  Tier 1: Bounded System RAM Cache (AVX-512 VNNI / AVX2 on CPU)        |
|  * Auto-sized to preserve >= 1.5 to 2.0 GiB free RAM for the OS       |
|  * 4K-aligned slabs act as zero-copy Direct I/O targets               |
+-----------------------------------^-----------------------------------+
                                    | QD=6..32 Overlapped Direct I/O
+-----------------------------------v-----------------------------------+
|  Tier 2: NVMe SSD Streaming (Read-Only Direct I/O)                    |
|  * Windows: FILE_FLAG_NO_BUFFERING + overlapped ReadFile              |
|  * Linux:   io_uring + O_DIRECT (with automatic pread fallback)       |
|  * Bypasses OS page cache completely (zero swap thrashing)            |
+-----------------------------------------------------------------------+
```

### Key Optimizations
- **Layer-by-Layer GPU-Streamed Long Prefill:** For prompts longer than one micro-batch on MXFP4 MoE models (like NemoChonk), flips the prefill loop to layer-outer over up to 12,288 tokens, reading each cold SSD expert once per window and computing it on GPU with 64x32x32 shared-memory tiled MXFP4 GEMM kernels overlapped behind NVMe waves.
- **DeepSeek Sparse Attention (DSA):** Custom CUDA Lightning Indexer + Top-2048 Sparse NoPE MQA kernels (`kernels/nemochonk.cu`) keep 50K+ context fast and memory-light on 8 GB GPUs.
- **Zero-Trap Windows WDDM Sync & Indirect CUDA Graphs:** Replaces per-layer `cuStreamSynchronize` kernel traps with mapped-pinned host spin-sync (`signal_host_flag`) and collapses multi-expert launches via `MoeIndirectCtrl`.
- **Laptop GPU P0 Boost Micro-Heartbeat:** Keeps NVIDIA laptop GPUs from downclocking into P8 idle states during CPU/NVMe MoE phases.
- **Hand-Written CUDA PTX + SIMD Kernels:** Custom quantized GEMV/GEMM kernels in CUDA (`kernels/`) including fused BF16 GEMV and 256-bit AVX2 / AVX-512 VNNI multi-token CPU kernels (`src/quant.rs`).
- **Prefill-Buffer Borrowing for Decode VRAM Slots:** During decode on NemoChonk, temporarily attaches idle `LongPrefillScratch` VRAM buffers (`latent_in`, `latent_acc`, `moe_mid`) as extra Tier-0 expert cache slots and cleanly detaches them before the next long prefill or cache reset.
- **Native & Sidecar Speculative Decoding:** Built-in `blk.40` MTP (Qwen4 and NemoChonk), standalone sidecar `mtp*.gguf` loading (header-only `GgufSplitMeta`, zero `mmap` bloat), `DFlash2` block-diffusion drafting, long-range `ngram-mod`, chained `ngram+mtp`, and probabilistic rejection verification (`Sampler::verify_probabilistic`).

### Further Documentation
- [DESIGN.md](DESIGN.md): Engine architecture, memory hierarchy, and roofline analysis
- [HEAD_TO_HEAD_BENCHMARK.md](HEAD_TO_HEAD_BENCHMARK.md): Upstream 4 GB laptop comparison vs `llama.cpp` and `Ollama`
- [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md): Detailed optimization history
- [CONTRIBUTING.md](CONTRIBUTING.md): Development workflow and PR checklist
- [SECURITY.md](SECURITY.md): Security policy and private vulnerability reporting

---

## Credits & License

Originally forked from [FerrousLLM](https://github.com/rohitrppatil9188/ferrous-llm). Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for full terms.
