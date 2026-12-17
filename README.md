# FerrousLLM

**A custom, from-scratch Rust AI engine built to run huge local LLMs fast on normal low-VRAM laptops (4 GB GPU + 16 GB RAM).**

Most AI tools like Ollama or `llama.cpp` slow down to a crawl—or crash with Out-of-Memory errors—when you try to run big 25 GB–53 GB models on a 4–8 GB laptop GPU. **FerrousLLM** was built completely from scratch in **pure Rust (0 external crates)** + custom NVIDIA CUDA code to solve that exact problem.

- **Tiny & Zero Setup:** Compiles to a single standalone `.exe` — no Python, no PyTorch, no Ollama, no `llama.cpp`, and no CUDA Toolkit needed to run it.
- **3× to 6× Faster on 4 GB VRAM Laptops:** Runs 8B–30B MoE models at **42–57 tokens/sec** on an RTX 3050 (4 GB VRAM) + 16 GB RAM laptop.
- **Runs 25 GB – 53 GB+ Models Safely:** Streams multi-shard models bigger than your entire RAM directly from your SSD without freezing Windows (always leaves `>= 1.5 GB` RAM free for your OS) — including **95B-A7B NemoChonk** at **50K context** with sparse attention.
- **Built-in OpenAI-Compatible API Server (`serve`):** Pure-Rust HTTP/1.1 + SSE server ready for **Lumiverse**, **SillyTavern**, OpenWebUI, and OpenAI SDKs with multi-turn KV/recurrent prefix cache reuse and `[THINK]`/`<think>` reasoning extraction.

![FerrousLLM vs llama.cpp vs Ollama Benchmark](benchmarks/benchmark_comparison.png)

---

## Real Speed Comparison (Tested on a 4 GB RTX 3050 + 16 GB RAM Laptop)

Tested on the exact same laptop, same session, and exact same `.gguf` model files (`ctx=1024`, `6` CPU threads, greedy decoding, AC power). `llama.cpp` was given its strongest tuned GPU-offload flags (`-fa 1`, `-fit`, and `-ngl 99 -ncmoe`).

| Model | File Size | `llama.cpp b13363` | `Ollama v0.40.14` | **FerrousLLM (Ours)** | Speedup |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **LFM2.5-8B-A1B** (`Q6_K`) | `6.96 GB` | `11.2 T/s` | `15.1 T/s` *(36s load)* | **`53.7 T/s`** warm / `25.2` cold *(peak `57.7`, 6.5s load)* | **`4.8×`** vs llama.cpp / **`3.6×`** vs Ollama |
| **Qwen3-30B-A3B** (`Q2_K`) | `11.26 GB` | `7.2 T/s` | `15.0 T/s` *(36s cold TTFT)* | **`42.1 T/s`** warm / `21.9` cold *(peak `46.4`, 2s TTFT)* | **`5.9×`** vs llama.cpp / **`2.8×`** vs Ollama |
| **Qwen3-30B-A3B** (`Q6_K`) | **`25.09 GB`** | `1.59 T/s` | **Crashed (OOM)** | **`8.58 T/s`** warm / `5.09` cold *(4–6 T/s w/ apps open)* | **`5.4×`** vs llama.cpp *(runs where Ollama crashes)* |
| **Qwen4-35B-A3B** (`UD-Q6_K` + Engram) | **`50.95 GB`** | Could not load split | **Crashed (OOM)** | **`10.6 T/s`** prose / **`9.9–11.1 T/s`** code *(~7 cold)* | **Runs full 51 GB 6-bit model on 4 GB VRAM** |

> **Why Turn 1 starts slower than Turn 2–3:** Your very first prompt starts with a cold VRAM expert cache (`~25–28 T/s` on 8B, `~20–22 T/s` on 30B-Q2_K) while FerrousLLM learns and promotes your hottest experts from RAM into VRAM. By **Turn 2–3**, VRAM hit rate reaches `80%+` and speed jumps to **`42–53+ T/s`**. *(Tip: stay plugged into AC power on laptops, and pass `--temp 0 --repeat-penalty 1.0` in `chat` mode for maximum GPU-argmax speed — `chat` defaults to `--temp 0.7` creative CPU sampling.)*
>
> Want full proof & raw unedited logs? See **[HEAD_TO_HEAD_BENCHMARK.md](HEAD_TO_HEAD_BENCHMARK.md)**, **[BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)**, **[`benchmarks/raw_logs/`](benchmarks/raw_logs/)**, and **[`benchmarks/reproduce.ps1`](benchmarks/reproduce.ps1)**.

---

## System Requirements

- **OS:** Windows 10/11 or Linux (64-bit, Intel or AMD x86-64 CPU).
- **GPU:** Any NVIDIA **GTX 16xx, RTX 20xx, RTX 30xx, RTX 40xx, or RTX 50xx** laptop or desktop GPU.
- **NVIDIA Driver:** Any standard Windows or Linux NVIDIA driver from **2023 onward (528+ / CUDA 12.0+)** — embeds portable **PTX (`sm_75`)** kernels, so it runs on older GPUs *and* auto-JITs natively onto newer RTX 40xx/50xx cards. *(No CUDA Toolkit needed at runtime.)*
- **RAM:** 8 GB–128 GB (automatically scales to your real free VRAM & RAM while always keeping `>= 1.5–2 GB` free for your OS).
- *(Not supported yet: CPU-only PCs without an NVIDIA GPU, AMD/Intel GPUs, Mac / Apple Silicon, or Windows on ARM.)*

---

## How to Run Local Models (Pick Option A or Option B)

### Option A — Fastest Way (No Compiling, Ready in 60 Seconds)

**Step 1 — Download the prebuilt engine (`2.48 MB`):**  
Go to [**Releases → v0.3.0**](https://github.com/rohitrppatil9188/ferrous-llm/releases/tag/v0.3.0) and download **`ferrous-llm-v0.3.0-win-x64.exe`**. Put it in any folder (for example, `C:\ferrous-llm\`).

**Step 2 — Download a GGUF model (pick one to start):**  
Open PowerShell in that folder and run one of these commands:

```powershell
mkdir models

# Recommended #1 — Fast 8B MoE (6.96 GB, ~54 T/s on 4 GB VRAM)
curl.exe -L --progress-bar -o .\models\LFM2.5-8B-A1B-Q6_K.gguf "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q6_K.gguf"

# Recommended #2 — 30B MoE 2-bit (11.26 GB, ~42 T/s on 4 GB VRAM)
curl.exe -L --progress-bar -o .\models\Qwen3-30B-A3B-Q2_K.gguf "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q2_K.gguf"
```

**Step 3 — Run it (interactive chat, single prompt, or speed benchmark):**

```powershell
# 1) Interactive live-streaming chat (recommended!)
.\ferrous-llm-v0.3.0-win-x64.exe chat --model .\models\LFM2.5-8B-A1B-Q6_K.gguf --ctx 1024 --threads 6

# 2) Run a single prompt and exit
.\ferrous-llm-v0.3.0-win-x64.exe run --model .\models\LFM2.5-8B-A1B-Q6_K.gguf --prompt "Explain quantum computing simply." --chat --max-tokens 128 --ctx 1024 --threads 6

# 3) Benchmark speed & see full VRAM / RAM / SSD telemetry
.\ferrous-llm-v0.3.0-win-x64.exe bench --model .\models\LFM2.5-8B-A1B-Q6_K.gguf --max-tokens 64 --ctx 1024 --runs 3 --chat --threads 6
```

*(In chat mode, type `/think` to toggle reasoning, `/stats` for speed & cache telemetry, `/clear` to reset chat while keeping experts warm in VRAM, or `/exit` to quit.)*

---

### Option B — If You Cloned This Repository (`git clone`)

**Prerequisites to build from source:**
- [Rust](https://rustup.rs/) (`rustc >= 1.85`, edition 2024)
- C/C++ toolchain: Visual Studio C++ Build Tools (MSVC) on Windows, or GCC/Clang on Linux
- [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (`nvcc` in `CUDA_PATH`/`CUDA_HOME`, `/usr/local/cuda`, `/opt/cuda`, or `PATH`; falls back to `libnvrtc.so` on Linux)

*(Tip: If you don't have CUDA Toolkit or Rust installed, skip Step 2 below and just drop `ferrous-llm-v0.3.0-win-x64.exe` from [Releases](https://github.com/rohitrppatil9188/ferrous-llm/releases/latest) into the cloned folder!)*

**1. Clone the repository:**
```powershell
git clone https://github.com/rohitrppatil9188/ferrous-llm.git
cd ferrous-llm
```

**2. Build the release binary (pure Rust + compiles CUDA kernels automatically):**
```powershell
cargo build --release
```
*(Optional: for maximum native speed on your exact GPU, set `$env:FERROUS_CUDA_ARCH = "sm_86"` for RTX 30xx, `"sm_89"` for RTX 40xx, or `"sm_120"` for RTX 50xx before `cargo build --release`. Default `sm_75` works universally across GTX 16xx–RTX 50xx.)*

**3. Download a model into `.\models\`:**
```powershell
# Using curl (built into Windows):
mkdir models
curl.exe -L --progress-bar -o .\models\LFM2.5-8B-A1B-Q6_K.gguf "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q6_K.gguf"

# Or using the included parallel multi-stream downloader (resumable + SHA-256 verified):
python scripts/download_hf_gguf.py unsloth/Qwen3-30B-A3B-GGUF Qwen3-30B-A3B-Q2_K.gguf ./models
```

**4. Run local models (copy-paste commands):**

```powershell
# 1) Interactive live-streaming chat (recommended!)
.\target\release\ferrous-llm.exe chat --model .\models\LFM2.5-8B-A1B-Q6_K.gguf --ctx 1024 --threads 6

# 2) Run a single prompt and exit
.\target\release\ferrous-llm.exe run --model .\models\Qwen3-30B-A3B-Q2_K.gguf --prompt "Explain quantum computing simply." --chat --max-tokens 128 --ctx 1024 --threads 6

# 3) Benchmark speed & see full VRAM / RAM / SSD telemetry
.\target\release\ferrous-llm.exe bench --model .\models\LFM2.5-8B-A1B-Q6_K.gguf --max-tokens 64 --ctx 1024 --runs 3 --chat --threads 6

# 4) Run 51 GB Qwen4-35B-A3B (UD-Q6_K) with built-in MTP speculative decoding + 0 MB RAM Engram!
#    (Place both split files in .\models\ or pass --ple <path-to-split-2.gguf>)
.\target\release\ferrous-llm.exe chat --model .\models\Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf --spec mtp --spec-k 3 --no-think --ctx 1024 --threads 6

# 5) Serve 53 GB NemoChonk-Nano-95B-A7B (multi-shard MXFP4) at 50K context for Lumiverse / SillyTavern!
#    (Auto-discovers all shards from -00001-of-00002.gguf and activates DSA sparse attention above 2048 ctx)
.\target\release\ferrous-llm.exe serve --model .\models\NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf --ctx 50000 --port 8080
```

**Useful in-chat commands:**
- `/think` — turn step-by-step reasoning ON or OFF
- `/stats` — show exact tokens/sec, VRAM/RAM/SSD hit rates, and memory usage
- `/clear` — start a new conversation (keeps hot experts warm in VRAM!)
- `/exit` — quit chat

**Run the built-in math, server & GPU verification suite (11 unit tests):**
```powershell
cargo test --release -- --nocapture
```

---

## OpenAI-Compatible API Server (`serve`)

FerrousLLM includes a zero-dependency OpenAI-compatible HTTP/1.1 + SSE server built for frontends like **Lumiverse**, **SillyTavern**, **OpenWebUI**, and OpenAI SDKs:

```powershell
.\target\release\ferrous-llm.exe serve `
  --model .\models\NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf `
  --ctx 50000 `
  --host 127.0.0.1 `
  --port 8080
```

Point your frontend to **`http://127.0.0.1:8080/v1`** (any placeholder API key).

- **Routes:** `GET /health`, `GET /v1/models` (`/models`), `GET /props` (exposes `n_ctx`), `POST /v1/chat/completions` (`/chat/completions`), `POST /v1/completions` (`/completions`), `POST /tokenize`, plus full CORS (`OPTIONS`).
- **Incremental Prefix Cache Reuse:** Multi-turn conversations automatically reuse the cached KV / DSA / GDP / GDN state for the shared prefix, evaluating only newly appended turn tokens (cutting TTFT dramatically on long 20K–50K chats) while aborting decode immediately if the client stops generation.
- **Reasoning Extraction:** Splits `[THINK]...[/THINK]` (NemoChonk / Mistral v15) and `<think>...</think>` (Qwen3/4) into OpenAI-style `reasoning_content` deltas and re-injects `reasoning_content` across turns. Pass `--reasoning-format none` to stream raw tags inline.
- **Per-Request Sampling Overrides:** Accepts `temperature`, `top_p`, `top_k`, `repeat_penalty` / `repetition_penalty`, `repeat_last_n`, `max_tokens` / `max_completion_tokens` / `n_predict`, `stop` (string or array), `seed`, `stream`, `stream_options.include_usage`, and `reasoning_effort` (`low` / `high` / `max` on NemoChonk; `off` / `low` / `medium` / `high` on Qwen4). Server defaults (`temp=0.7`, `top_p=0.95`, `top_k=40`, `max_tokens=2048`) can also be configured via CLI flags.

---

## What Works & Current Limitations (Honest Scope)

Because FerrousLLM is written **100% from scratch** (not a `llama.cpp` wrapper), it supports specific architectures and GGUF quantization types rather than every model ever released:

### What Works Today (Including Untested Sizes & Fine-Tunes)
- **Supported Architectures:**
  - **MoE:** `NemoChonk` (`nemochonk`, e.g., `mistralai/NemoChonk-Nano-95B-A7B-Preview`: Wide-Residual HC=3, Gated Delta Product R=3, NoPE MQA + DeepSeek Sparse Attention top-2048, MXFP4 Latent Shortcut MoE, multi-shard GGUF, optional `blk.40` MTP), `Qwen4-MoE` (`qwen4exp` + Engram + MTP/DFlash2), `Qwen3-MoE` (`qwen3moe`, e.g., 30B-A3B), `LFM2 / LFM2.5-MoE` (`lfm2moe`, e.g., 8B-A1B / 24B-A2B), `gpt-oss` (`gpt-oss`, e.g., 20B).
  - **Dense:** `Llama` / `Mistral` / `SmolLM` (`llama`), `Qwen2 / Qwen2.5` (`qwen2`), `Qwen3` (`qwen3`).
- **Supported GGUF Quantizations:**  
  `Q2_K`, `Q3_K`, `Q4_K` (`Q4_K_M` / `Q4_K_S`), `Q5_K`, `Q6_K`, `Q4_0`, `Q5_0`, `Q8_0`, `MXFP4`, `F16`, `BF16`, `F32` (including multi-shard split GGUFs `*-00001-of-0000N.gguf`).
- **Automatic Hardware Scaling:** Automatically detects your GPU's free VRAM, system RAM (up to 128 GB+), and CPU SIMD (`AVX-512 VNNI` or `AVX2`) at startup.

### Current Gaps / Not Supported Yet
- **Architectures not yet implemented:** Gemma 2/3, Phi-3/4, DeepSeek-V3 (MLA), Qwen3.5/3.8 hybrid-dense, and Vision/Multimodal (VL) / Pixtral image inputs (NemoChonk runs text-only). *(Unsupported models exit cleanly at load time with an error message.)*
- **Quantizations not yet implemented:** I-quants (`IQ1`, `IQ2`, `IQ3`, `IQ4_XS` / `IQ4_NL`) and legacy `Q4_1` / `Q5_1`.
- **Hardware / OS not yet supported:** Requires an NVIDIA GPU on 64-bit Windows (`nvcuda.dll`) or Linux (`libcuda.so.1`). No CPU-only fallback without an NVIDIA GPU, no AMD/Intel GPU backend, and no macOS / ARM builds yet.
- **Physical Testing Note:** The 4 GB benchmark table above was physically measured on an **NVIDIA RTX 3050 Laptop (4 GB VRAM) + 16 GB RAM**. Multi-shard **NemoChonk-Nano-95B-A7B (53.36 GB MXFP4)** + `serve` at **50K context (`DSA=active`)** was additionally verified on an **NVIDIA RTX 4070 Laptop (8 GB VRAM) + 32 GB RAM** (`3.5s` load, `6.46 GB` VRAM, `7.2–12.5 T/s` warm). Universal **PTX 8.0 (`sm_75`)** forward-compatibility targets GTX 16xx through RTX 50xx (`sm_120`).

---

## Under the Hood: How It Works (Technical Deep Dive)

### Why It Beats `llama.cpp` and `Ollama` on Small GPUs
Normal inference engines offload **whole layers** onto your GPU (`-ngl` / `-ncmoe`) and map the rest of the file with OS `mmap`. On a 4 GB GPU running a 7 GB–51 GB Mixture-of-Experts (MoE) model, ~70–80% of layers get pushed off the GPU into slow single-channel RAM or disk page faults.

**FerrousLLM uses a custom 3-Tier Per-Expert Memory Engine instead:**

```
+-----------------------------------------------------------------------+
|  Tier 0 — GPU VRAM (Safe Auto-Budget, ~180+ GB/s GDDR6)               |
|  • Keeps 100% of Attention / GDN / ShortConv / Shared layers on GPU   |
|  • Dynamic per-expert LFU/LRU hot-cache across ALL layers             |
|    (achieves 55%–85% VRAM hit rate using only 8%–41% of experts!)     |
+-----------------------------------^-----------------------------------+
                                    | Async PCIe Swap-Demote (0 stalls)
+-----------------------------------v-----------------------------------+
|  Tier 1 — Bounded System RAM Cache (AVX-512 VNNI / AVX2 on CPU)       |
|  • Auto-sized to always leave >= 1.5 GiB free for Windows             |
|  • 4K-aligned slabs act as zero-copy Direct I/O targets               |
+-----------------------------------^-----------------------------------+
                                    | QD=6..32 Overlapped Direct I/O
+-----------------------------------v-----------------------------------+
|  Tier 2 — NVMe SSD Streaming (FILE_FLAG_NO_BUFFERING, Read-Only)      |
|  • Bypasses Windows OS page cache completely (zero swap thrashing!)   |
|  • 5 us GPU shadow-router prefetches Layer l+1 cold misses early      |
|  • Qwen4's 21.8 GB Engram streams directly from SSD (0 MiB RAM/VRAM!) |
+-----------------------------------------------------------------------+
```

### Key Low-Level Optimizations
- **Zero-Trap Windows WDDM Sync**: Replaces 48× per-layer `cuStreamSynchronize` kernel traps with mapped-pinned host spin-sync (`signal_host_flag`) and fuses CPU MoE residual adds directly into CUDA Graphs (`vec_add_if_flag`).
- **Indirect-Control Graphed GPU MoE**: Collapses multi-expert Gate/Up + SwiGLU + Down GPU launches into a single `cuGraphLaunch` per layer (`MoeIndirectCtrl`).
- **Laptop GPU P0 Boost Micro-Heartbeat**: Prevents Windows/NVIDIA from dropping laptop GPUs into P8 idle clocks (`405 MHz` VRAM) during long CPU/NVMe MoE layers via a live-calibrated `0.60 ms` register-only pulse.
- **Native Speculative Decoding**: Built-in `Qwen4` and `NemoChonk` Multi-Token Prediction (`blk.40` MTP with zero-MoE KV catchup), `DFlash2` block-diffusion drafting, and lossless multi-order N-Gram prompt lookup.
- **Long-Context Sparse Attention (DSA)**: Custom CUDA Lightning Indexer + Top-2048 Sparse NoPE MQA kernels (`nemochonk.cu`) enabling 50K+ context on 8 GB laptop GPUs without quadratic attention bottlenecks.
- **Custom Quantized Kernels (Hand-written CUDA PTX + AVX-512 VNNI / AVX2)**: Supports `F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `MXFP4`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`.

### Supported Model Architectures
- **MoE Models:** `NemoChonk` (`nemochonk`: Wide-Residual HC=3, Gated Delta Product R=3, NoPE MQA + DSA Sparse Attention, MXFP4 Latent Shortcut MoE, multi-shard Direct I/O, MTP), `Qwen4-MoE` (`qwen4exp`: Hyper-Connections, Gated Delta Net, FullAttn HD=256, SSD-Direct PLE Engram, MTP, DFlash2), `Qwen3-MoE`, `LFM2 / LFM2.5-MoE` (ShortConv + GQA + MoE), `gpt-oss` (MXFP4 + SwiGLU-OAI + Attention Sinks).
- **Dense Models:** `Llama`, `Mistral`, `Qwen2`, `Qwen3` (VRAM-resident full CUDA Graphs + hybrid GPU/RAM/Ping-Pong NVMe streaming for 12B–24B dense models).

### Architecture & Engineering Docs
- [DESIGN.md](DESIGN.md) — Engine architecture, memory hierarchy, and hardware roofline analysis
- [HEAD_TO_HEAD_BENCHMARK.md](HEAD_TO_HEAD_BENCHMARK.md) — Exact comparison vs. `llama.cpp b13363` and `Ollama v0.40.14`
- [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) — Full optimization history across all 8 tested models

---

## License

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE).
