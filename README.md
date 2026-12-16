# FerrousLLM

**From-scratch pure Rust (0 external crates) + custom CUDA PTX + AVX-512/AVX2 LLM & sparse MoE inference engine — built for low-VRAM Windows laptops.**

- **Zero ML frameworks & zero Cargo crates**: No `llama.cpp`, Candle, Burn, ONNX, cuBLAS, or Python wrappers (`18.3k` LOC Rust + `4.8k` LOC hand-written CUDA PTX → **`2.53 MB`** standalone `.exe`).
- **3× to 6× faster than `llama.cpp` and `Ollama` on 4 GB VRAM / 16 GB RAM laptops** across 8B–35B sparse MoE models — and runs **25 GB and 51 GB real 6-bit models** cleanly where Ollama OOM-crashes.
- **Zero-copy 3-tier MoE engine**: Per-expert dynamic VRAM hot-cache + bounded RAM LRU + Win32 Overlapped Unbuffered Direct I/O (`FILE_FLAG_NO_BUFFERING`) NVMe streaming + **`0 MiB` RAM/VRAM SSD-Direct Engram** for `Qwen4-35B-A3B`.

![FerrousLLM vs llama.cpp vs Ollama Benchmark](benchmarks/benchmark_comparison.png)

---

## Head-to-Head Benchmarks (`ferrous-llm` vs. `llama.cpp b13363` vs. `Ollama v0.40.14`)

All numbers measured on the **exact same laptop, same session, same `.gguf` files** (**NVIDIA RTX 3050 Laptop 4 GiB VRAM**, **1×16 GiB Single-Channel DDR4-2667**, **Intel i5-11260H 6C/12T AVX-512 VNNI**, **KIOXIA 512 GB NVMe SSD**, AC power, `ctx=1024`, `threads=6`, `temp=0`). `llama.cpp` was given its strongest fair flags (`-fa 1` + swept `-fitt 256` & explicit `-ngl 99 -ncmoe N`).

| Model (Exact Same `.gguf`) | File Size | **`llama.cpp b13363`**<br>*(Best Tuned CUDA + AVX-512)* | **`Ollama v0.40.14`**<br>*(CUDA + FlashAttn)* | **`ferrous-llm v0.3.0`**<br>*(Pure Rust + Custom CUDA)* | Speedup |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **LFM2.5-8B-A1B (`Q6_K`)**<br>*8.5B MoE* | `6.96 GB` | Cold: `2.93 T/s`<br>Warm: **`10.91–11.24 T/s`** | Load: `36.0s`<br>Run 1: `18.07 T/s`<br>Warm: **`14.43–15.10 T/s`** | Load: **`6.5s`** *(100% prewarm)*<br>Cold: **`25.21 T/s`**<br>Warm: **`53.72 T/s`** *(peak `56–57.7`)* | **`4.8×`** vs `llama.cpp`<br>**`3.0×–3.7×`** vs `Ollama` |
| **Qwen3-30B-A3B (`Q2_K`)**<br>*30.5B MoE, 3B active* | `11.26 GB` | Cold: `1.62 T/s`<br>Warm (`-ncmoe 42`): **`7.16 T/s`** | Load: `36.6s`, TTFT `36.4s`<br>Cold: `4.86 T/s`<br>Warm: **`15.03 T/s`** | Load: **`14.3s`** *(100% prewarm)*<br>Cold: **`21.90 T/s`** *(TTFT `1.97s`)*<br>Warm: **`42.10 T/s`** *(peak `44.7–46.4`)* | **`5.9×`** vs `llama.cpp`<br>**`2.8×`** warm / **`4.5×`** cold vs `Ollama` |
| **Qwen3-30B-A3B (`Q6_K`)**<br>*30.5B MoE, 3B active* | **`25.09 GB`** | Cold (`-fit`): `1.08 T/s` *(TTFT `39.3s`, ate RAM to `0.48 GB` free)*<br>Warm (`-ncmoe 48`): **`1.59 T/s`** | **OOM Crash on Load**<br>*(`unable to allocate CUDA_Host buffer`)* | Load: **`1.25s`** *(0 OS page bloat)*<br>Cold: **`5.09 T/s`**<br>Warm (`7 GB` RAM cache): **`8.58 T/s`** *(peak `9.2–10.0`; `4–6 T/s` w/ `4.6 GB` cache)* | **`5.4×`** vs `llama.cpp`<br>**Runs where Ollama OOMs** |
| **Qwen4-35B-A3B (`UD-Q6_K`)**<br>*35B MoE + 21.76 GB Engram* | **`50.95 GB`** | **Cannot load cross-drive split** *(requires 51 GB in one dir & mmap-thrashes 16 GB RAM)* | **Cannot load (OOM)** | Load: **`2.86s`** (**`0 MiB`** RAM/VRAM for Engram!)<br>Prose (`MTP K=2`): Cold `6.94` \| Warm **`10.62 T/s`**<br>Code (`MTP K=3`): Cold `7.38` \| Warm **`9.86–11.05 T/s`**<br>Structured (`DFlash2 K=7`): Warm **`17.37 T/s`** | **Only engine running real `50.95 GB` Q6 at `10+ T/s` on 4 GB VRAM** |

> **Full Proofs & Raw Logs**:
> - Complete head-to-head writeup: [HEAD_TO_HEAD_BENCHMARK.md](HEAD_TO_HEAD_BENCHMARK.md)
> - Full Wave 7 optimization & physical roofline report (all 8 models including `Qwen3-0.6B` at `287 T/s`, `Mistral-Nemo-12B`, `Mistral-Small-24B`): [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)
> - Unedited raw terminal logs: [`benchmarks/raw_logs/`](benchmarks/raw_logs/)
> - 1-click reproduction script: [`benchmarks/reproduce.ps1`](benchmarks/reproduce.ps1)

---

## 30-Second Quickstart (Windows x64 + NVIDIA GPU)

### Requirements
- **OS**: Windows 10/11 64-bit (`x86_64`, Intel or AMD CPU — auto-dispatches AVX-512 VNNI → AVX2 → scalar).
- **GPU**: Any NVIDIA **GTX 16xx, RTX 20xx, 30xx, 40xx, or 50xx** (`sm_75+`) with a standard NVIDIA graphics driver installed (**no CUDA Toolkit or Python needed** to run the prebuilt `.exe`!).

### 1. Download `ferrous-llm.exe` (`2.53 MB`)
Grab **`ferrous-llm-v0.3.0-win-x64.exe`** from the [**Releases page**](https://github.com/rohitrppatil9188/ferrous-llm/releases/latest) (no installer, no dependencies).

### 2. Download Any Supported GGUF Model
Examples from Hugging Face (or use the included parallel downloader `python scripts/download_hf_gguf.py <repo> <file> ./models`):
- **Fast 8B MoE (`6.96 GB`)**: `LiquidAI/LFM2.5-8B-A1B-GGUF` → `LFM2.5-8B-A1B-Q6_K.gguf`
- **Fast 30B MoE (`11.26 GB`)**: `unsloth/Qwen3-30B-A3B-GGUF` → `Qwen3-30B-A3B-Q2_K.gguf`
- **High-Precision 30B MoE (`25.09 GB`)**: `unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF` → `Qwen3-30B-A3B-Instruct-2507-Q6_K.gguf`
- **Flagship 35B MoE + Engram (`50.95 GB`, 2 splits)**: `unsloth/Qwen4-35B-A3B-GGUF` → `UD-Q6_K` split 1 + split 2

### 3. Start Interactive Live-Streaming Chat
```powershell
# LFM2.5-8B or Qwen3-30B (auto-sizes safe VRAM & RAM budgets!)
.\ferrous-llm.exe chat --model ".\models\LFM2.5-8B-A1B-Q6_K.gguf" --ctx 1024 --threads 6

# Qwen4-35B-A3B (with built-in MTP speculative decoding + SSD-Direct Engram!)
.\ferrous-llm.exe chat --model ".\models\Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf" --spec mtp --spec-k 3 --no-think --ctx 1024 --threads 6
```

**Built-in chat commands**: `/think` (toggle reasoning), `/stats` (full memory & bandwidth telemetry), `/clear` (reset KV while keeping hot experts warm), `/exit`.

**Benchmark any GGUF**:
```powershell
.\ferrous-llm.exe bench --model ".\models\Qwen3-30B-A3B-Q2_K.gguf" --max-tokens 64 --ctx 1024 --runs 2 --chat --threads 6
```

---

## Why Is It 3×–6× Faster on Low-VRAM Laptops?

```
                    +---------------------------------------------------+
                    |  Tier 0: GPU VRAM (~3.08 GiB Safe Budget, 187 GB/s)|
                    |  • 100% of Attention / GDN / ShortConv / Shared   |
                    |  • Per-Expert Dynamic LFU/LRU Hot-Expert Pool     |
                    |    (55%–85% hit rate using only 8%–41% of experts)|
                    +------------------------^--------------------------+
                                             | Async Swap-Demote (PCIe DMA)
                    +------------------------v--------------------------+
                    |  Tier 1: Bounded System RAM LRU (AVX-512 / AVX2)  |
                    |  • Auto-sized to leave >= 1.5 GiB free for OS     |
                    |  • Zero-copy 4K-aligned Direct-I/O target slabs   |
                    +------------------------^--------------------------+
                                             | QD=6..32 Overlapped Direct I/O
                    +------------------------v--------------------------+
                    |  Tier 2: NVMe SSD (FILE_FLAG_NO_BUFFERING)        |
                    |  • Zero Windows OS page-cache bloat or swap freeze|
                    |  • GPU Shadow-Router prefetches Layer l+1 misses  |
                    |  • 0 MiB RAM/VRAM SSD-Direct Qwen4 Engram lookup  |
                    +---------------------------------------------------+
```

1. **Per-Expert Dynamic Hot-Caching vs. Whole-Layer Offload**: `llama.cpp` and `Ollama` offload whole layers (`-ngl`/`-ncmoe`). On a 4 GB GPU, ~70–80% of layers fall back to slow RAM/SSD. FerrousLLM keeps **every layer's attention/trunk on GPU** and caches the **hottest individual experts across all layers** in remaining VRAM, with async swap-demotion so evicted experts never re-hit disk.
2. **Overlapped Direct I/O vs. `mmap` Page Thrashing**: Bypasses Windows OS page cache completely (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`), overlapping wave-by-wave NVMe DMA behind 6-core AVX-512 VNNI compute and GPU shared experts, while predicting next-layer cold misses via a 5 µs GPU shadow-router.
3. **Zero-Trap Windows WDDM Execution**: Replaces 48× per-layer `cuStreamSynchronize` kernel traps with mapped-pinned host spin-sync (`signal_host_flag`), fuses CPU MoE delta adds into CUDA Graphs (`vec_add_if_flag`), collapses GPU MoE into 1 indirect `cuGraphLaunch`, and prevents laptop GPU P8 idle clock collapse via a calibrated 0.60 ms micro-heartbeat.
4. **Native Speculative Decoding**: Built-in `Qwen4` Multi-Token Prediction (`blk.40` MTP with `0.08 ms` zero-MoE KV catchup), `DFlash2` block-diffusion drafting, and lossless multi-order N-Gram lookup.

---

## Supported Architectures & Quantizations

- **Architectures**: `Qwen4-MoE` (`qwen4exp`: Hyper-Connections, Gated Delta Net, FullAttn HD=256, SSD-Direct PLE Engram, Built-in MTP, DFlash2), `Qwen3-MoE`, `LFM2 / LFM2.5-MoE` (Hybrid ShortConv + GQA + MoE), `gpt-oss` (MXFP4 + SwiGLU-OAI + Attention Sinks + Sliding Window), `Llama / Mistral` (dense hybrid GPU+RAM+Ping-Pong NVMe), `Qwen2 / Qwen3` (dense).
- **Quantization Formats (Hand-written CUDA + AVX-512 VNNI / AVX2)**: `F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `MXFP4`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`.

---

## Build From Source

**Prerequisites**: Windows x64, Rust (`edition = "2024"`, `rustc >= 1.85`), Visual Studio C++ Build Tools (MSVC), and NVIDIA CUDA Toolkit (`nvcc` in `CUDA_PATH` or `PATH`).

```powershell
# Universal binary (GTX 16xx / RTX 20xx / 30xx / 40xx / 50xx via sm_75 PTX):
cargo build --release

# Optional: compile native PTX for your exact GPU (e.g. RTX 30xx=sm_86, 40xx=sm_89, 50xx=sm_120):
$env:FERROUS_CUDA_ARCH = "sm_86"
cargo build --release

# Run all 9 mathematical parity & CUDA/VNNI unit tests:
cargo test --release -- --nocapture
```

---

## License

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE).
