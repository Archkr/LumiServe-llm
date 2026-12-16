# FerrousLLM — Hardware-Calibrated From-Scratch Rust + CUDA Inference Engine Design

**Date**: 2026-12-09  
**Target Machine**: Windows 11 (x86_64) Laptop — Intel Core i5-11260H (6C/12T, AVX-512 + VNNI), 16 GB Single-Channel DDR4-2667 RAM, NVIDIA RTX 3050 Laptop GPU (4 GiB GDDR6, `sm_86`), KIOXIA 512 GB NVMe SSD  
**Constraint**: 100% from-scratch Rust + custom CUDA `.cu` kernels (`nvcc` 13.3.33 -> `sm_86` PTX loaded via `nvcuda.dll`) + Rust `std::arch::x86_64` AVX-512/AVX2 SIMD. Zero external ML frameworks (no `llama.cpp`, Candle, Burn, ONNX, or Python inference wrappers).

---

## 1. Exact Hardware Probe & Measured Micro-Benchmarks

All measurements below were captured directly on this laptop using a native compiled CUDA (`sm_86`) + AVX-512 + Windows `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` micro-benchmark (`hw_bench`).

### 1.1 Hardware Specification
| Subsystem | Probed Hardware | Key Capabilities / Limits |
| :--- | :--- | :--- |
| **CPU** | 11th Gen Intel Core i5-11260H @ 2.60 GHz (Tiger Lake-H) | 6 physical cores / 12 threads; L2 7.5 MiB (1.25 MiB/core), L3 12 MiB |
| **CPU SIMD** | Verified via `CPUID` | `AVX`, `FMA`, `F16C`, `AVX2`, **`AVX-512F`, `DQ`, `BW`, `VL`, `CD`, `VNNI`, `VBMI`, `VBMI2`** |
| **System RAM** | **1× 16 GiB** DDR4-2667 (`CB16GS2666.C8ET`, 1 of 2 DIMMs) | **Single-channel 64-bit** -> Theoretical peak **21.33 GB/s** (15.73 GiB usable; ~4–9 GiB free/reclaimable under Windows) |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop GPU (GA107, `sm_86`) | 16 SMs (2048 CUDA cores), **4095.5 MiB GDDR6** (~3.96 GiB free), 128-bit @ 12.0 Gbps -> Theoretical peak **192.03 GB/s**, L2 1.5 MiB, 1 Async Copy Engine, Driver 610.60 / CUDA 13.3 |
| **PCIe Link** | PCIe Gen 4 max (x8 current active lane width) | Single DMA copy engine; pinned memory critical (3.24× faster than pageable) |
| **NVMe SSD** | KIOXIA KBG40ZNS512G 512 GB NVMe | PCIe Gen3 x4; C: 27.6 GB free, D: 36.3 GB free, F: 67.3 GB free |

### 1.2 Measured Sustained Bandwidth (Ground Truth)
| Tier / Transfer Path | Benchmark Configuration | Measured Bandwidth | % of Theoretical |
| :--- | :--- | ---: | ---: |
| **Tier 0: GPU VRAM Read-Only** | CUDA `sm_86` `float4` `__ldg` stream (512 MiB × 30) | **187.21 GB/s** | **97.5%** (of 192.03 GB/s) |
| **Tier 0: GPU VRAM Copy (R+W)** | CUDA `sm_86` `float4` copy (2 × 512 MiB × 20) | **182.75 GB/s** | **95.2%** (of 192.03 GB/s) |
| **Tier 1: CPU System RAM Read** | AVX-512 persistent pool, 12T (512 MiB × 8) | **13.34 GB/s** (peak **14.62 GB/s**) | **62.5–68.5%** (of 21.33 GB/s) |
| **Tier 1: CPU System RAM Read (6T)** | AVX-512 persistent pool, 6 physical cores | **12.07 GB/s** (peak **13.58 GB/s**) | **56.6–63.7%** |
| **PCIe H2D (Pinned RAM → VRAM)** | `cuMemAllocHost` + `cuMemcpyHtoD` (256 MiB × 8) | **7.80 GB/s** | — |
| **PCIe D2H (VRAM → Pinned RAM)** | `cuMemAllocHost` + `cuMemcpyDtoH` (256 MiB × 8) | **6.88 GB/s** | — |
| **PCIe H2D (Pageable RAM → VRAM)** | `malloc` + `cuMemcpyHtoD` (256 MiB × 4) | **2.41 GB/s** | *(3.24× penalty vs pinned!)* |
| **Tier 2: NVMe Sequential Read** | `FILE_FLAG_NO_BUFFERING`, 4 MiB chunks (512 MiB) | **1.71 GB/s** | — |
| **Tier 2: NVMe Random 1 MiB (QD=1)** | `FILE_FLAG_NO_BUFFERING \| OVERLAPPED`, 1 MiB | **1.24–1.40 GB/s** | (0.75 ms / 1 MiB) |
| **Tier 2: NVMe Random 1 MiB (QD=4)** | `FILE_FLAG_NO_BUFFERING \| OVERLAPPED`, 1 MiB × 4 | **1.98 GB/s** | **+60% vs QD=1** |
| **Tier 2: NVMe Random 1 MiB (QD=8)** | `FILE_FLAG_NO_BUFFERING \| OVERLAPPED`, 1 MiB × 8 | **2.08 GB/s** | **+68% vs QD=1** |
| **Tier 2: NVMe Random 4 MiB (QD=1)** | `FILE_FLAG_NO_BUFFERING`, 4 MiB × 64 | **1.74 GB/s** | (2.41 ms / 4 MiB) |

### 1.3 Critical Physics Discovery from Probing This Exact Laptop
1. **Single-Channel DDR4-2667 is the #1 non-VRAM bottleneck** (13.34 avg / 14.62 peak GB/s — NOT 35–50 GB/s like dual-channel DDR5!).
2. **CPU-direct RAM execution (13.3–14.6 GB/s) beats PCIe H2D streaming (7.80 GB/s) by ~1.8× for batch=1!**
   - *Implication*: Never stream RAM-resident MoE experts across PCIe to GPU for single-token decode! Instead, execute **VRAM-pinned hot experts on CUDA @ 187.2 GB/s** and **RAM-resident warm experts directly in-place on the i5-11260H AVX-512/VNNI cores @ 13.3–14.6 GB/s**, transferring only the tiny 8 KB activation vector over PCIe!
   - *Exception*: During **batched speculative verification (`K ≥ 4`)** or **prefill**, compute intensity rises `K×` and PCIe transfer amortizes over `K` tokens, OR CPU AVX-512 GEMM amortizes each RAM read across all tokens hitting that expert.
3. **Pinned host memory is mandatory** (7.80 GB/s vs 2.41 GB/s pageable).
4. **Async Overlapped NVMe Direct I/O (QD=4..8)** boosts random expert read speed by **+60% to +68%** (1.24 → 2.08 GB/s) and prevents OS page-cache thrashing on a 16 GB machine.

---

## 2. Honest Hardware Physics Roofline Analysis

For batch=1 autoregressive decoding, quantized GEMV arithmetic intensity is ~3.5–7 FLOPs/byte, far below the RTX 3050 ridge point (`7,130 GFLOP/s / 187.2 GB/s = 38.1 FLOPs/byte`). Decode throughput is therefore strictly **memory-bandwidth bound**:

$$\text{Roofline T/s} = \frac{1}{\frac{B_{\text{VRAM}}}{187.2\text{ GB/s}} + \frac{B_{\text{RAM}}}{14.6\text{ GB/s}} + \frac{B_{\text{NVMe}}}{2.08\text{ GB/s}}}$$

*(Where VRAM + CPU RAM execution can partially overlap per layer, bounded by $\max(t_{\text{VRAM}}, t_{\text{RAM}})$ when active experts split cleanly across tiers.)*

### 2.1 Honest Roofline Table (Batch=1 vs. Speculative Batched Verification)

| Model Class & Real GGUF Example | Total Size | Active Bytes / Token | Memory Placement (4 GB VRAM + 16 GB RAM + NVMe) | **Batch=1 Physics Ceiling** | **With Speculative Decoding (2.2–3.0× eff. BW)** | Realistic Practical Target |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| **Small Dense (VRAM-Resident)**<br>`Qwen3-0.6B-Q4_K_M` / `Qwen2.5-0.5B-Q4_K_M` | 0.40–0.49 GB | ~0.35–0.38 GB | **100% VRAM** (0.5 GB used of 4 GB) | **492–535 T/s** | N/A | **180–300+ T/s** |
| **Medium-Small Dense (VRAM-Resident)**<br>`Qwen2.5-1.5B-Q4_K_M` / `Qwen3-1.7B-Q4_K_M` | 1.11–1.12 GB | ~0.95 GB | **100% VRAM** (1.3 GB used of 4 GB) | **197 T/s** | **250–320 T/s** *(0.6B draft)* | **100–160 T/s** |
| **Dense 20B (`Q4_K_M`)**<br>*(e.g., 20B dense 4-bit)* | ~11.5 GB | ~11.3 GB | 3.0 GB VRAM + 8.3 GB RAM (0% NVMe) | **1.7 T/s** | **~3.5–4.5 T/s** | **1.2–1.6 T/s** *(batch=1)* |
| **Dense 20B (`Q2_K` / `IQ2_XXS`)** | 5.5–7.2 GB | 5.3–7.0 GB | 3.0 GB VRAM + 2.3–4.0 GB RAM | **3.5–5.8 T/s** | **~8–13 T/s** | **2.5–4.5 T/s** *(batch=1)* |
| **Dense 20B (NVMe-Spilled)** | 11.5 GB | 11.3 GB | 3.0 GB VRAM + 3.0 GB RAM + 5.3 GB NVMe | **0.36 T/s** | **~0.8 T/s** | **0.25–0.35 T/s** |
| **MoE 30B (`Qwen3-30B-A3B-Q2_K`)**<br>48L, 128E top-8 (~3.3B active) | **11.26 GB** | **1.26 GB**<br>(0.59G trunk + 0.66G exps) | **100% trunk + ~27% hottest experts in VRAM (~2.8 GB)**;<br>Remaining warm experts in RAM; cold on NVMe | **21 T/s** *(0% VRAM exp hit)*<br>**39 T/s** *(50% VRAM exp hit)*<br>**54 T/s** *(70% VRAM exp hit)*<br>**2.1 T/s** *(100% cold NVMe)* | **45–95+ T/s**<br>*(VRAM `Qwen3-0.6B` draft or n-gram, K=4–6 batched GEMM)* | **15–35 T/s** *(batch=1 warm)*<br>**30–65+ T/s** *(speculative warm)* |
| **MoE 24B (`LFM2-24B-A2B-Q4_0`)**<br>40L (30 conv + 10 GQA), 64E top-4 (~2.2B active) | **13.47 GB** | **1.35 GB**<br>(0.54G trunk + 0.81G exps) | **100% trunk + ~22% hottest experts in VRAM (~2.8 GB)**;<br>Warm experts in RAM LRU; cold on NVMe | **17 T/s** *(0% VRAM exp hit)*<br>**32 T/s** *(50% VRAM exp hit)*<br>**46 T/s** *(70% VRAM exp hit)*<br>**2.1 T/s** *(100% cold NVMe)* | **35–80+ T/s**<br>*(n-gram / self-speculative batched verification)* | **12–28 T/s** *(batch=1 warm)*<br>**25–55+ T/s** *(speculative warm)* |
| **MoE 21B (`gpt-oss-20b-MXFP4`)**<br>24L, 32E top-4 (~3.6B active) | **12.11 GB** | **2.56 GB**<br>(1.30G trunk + 1.27G exps) | **100% trunk + ~20% hottest experts in VRAM (~2.0 GB)**;<br>Warm experts in RAM LRU; cold on NVMe | **10.6 T/s** *(0% VRAM exp hit)*<br>**19.8 T/s** *(50% VRAM exp hit)*<br>**28.4 T/s** *(70% VRAM exp hit)*<br>**1.4 T/s** *(100% cold NVMe)* | **25–55+ T/s**<br>*(n-gram / draft batched verification)* | **8–18 T/s** *(batch=1 warm)*<br>**18–40+ T/s** *(speculative warm)* |

### 2.2 100% Honest Physics Conclusion
- **Small VRAM-resident dense models (0.5B–1.7B)**: Hitting **100–250+ T/s** is well within the RTX 3050's **187.21 GB/s** VRAM ceiling.
- **Dense 20B models**: On this exact laptop (4 GB VRAM + **single-channel** DDR4-2667 @ 14.6 GB/s), 50–80 T/s is **physically impossible** (hard roofline is **1.7 T/s** at Q4_K_M and **3.5–5.8 T/s** at 2-bit). Our engine will fully support dense 20B models cleanly with zero OOM via 3-tier streaming, and honestly report achieved T/s vs the 1.7–5.8 T/s physics ceiling.
- **20B–30B Sparse MoE (`Qwen3-30B-A3B-Q2_K`, `LFM2-24B-A2B-Q4_0`, `gpt-oss-20b-MXFP4`)**:
  - Without VRAM hot-expert caching or speculation, single-channel DDR4-2667 caps `Qwen3-30B-A3B-Q2_K` at **~21 T/s**, `LFM2-24B-A2B-Q4_0` at **~17 T/s**, and `gpt-oss-20b-MXFP4` at **~10.6 T/s** (and cold NVMe misses at **~2.1 T/s**).
  - **The ONLY physically valid path toward 50–80 T/s on a 20B–30B MoE on this laptop** combines ALL FOUR architectural multipliers simultaneously:
    1. **Minimal-footprint Quantization**: `Q2_K`/`Q3_K` (`Qwen3-30B-A3B`, 1.26 GB active, 1.71 MB/expert) or `Q4_0` (`LFM2-24B-A2B`, 1.35 GB active) or native `MXFP4` (`gpt-oss-20b`).
    2. **100% VRAM-Pinned Shared Trunk + Dynamic Hot-Expert VRAM Cache (~2.8 GB)**: Keeps the hottest ~22–28% of experts in 187.2 GB/s GDDR6 (serving 50–70% of Zipfian token routes at GPU speed!).
    3. **Split-Tier Hybrid Execution (GPU CUDA + CPU AVX-512/VNNI in parallel)** with **Async QD=4–8 Overlapped NVMe Direct I/O**: Eliminates the 7.80 GB/s PCIe wall for RAM-cached experts and hides cold NVMe latencies.
    4. **Speculative Decoding + Batched MoE Expert Verification (`K=4..6`)**: Drafts tokens at ~200+ T/s in VRAM (using `Qwen3-0.6B` for `Qwen3-30B-A3B`) or at 0 ms via n-gram prompt/suffix lookup, then verifies all `K` tokens in ONE grouped forward pass — amortizing shared trunk reads `K×` and shared active-expert RAM reads `~2–3×`!

---

## 3. System Architecture (`ferrous-llm`)

### 3.1 Crate & Module Layout
Pure Rust workspace in `D:\LLM Engine\` with minimal/zero third-party runtime dependencies (we can rely solely on Rust `std`, Windows FFI `kernel32.dll`, and CUDA Driver API `nvcuda.dll` — plus compile our `.cu` kernels to `sm_86` PTX via `nvcc` 13.3.33 in `build.rs`!).

```
D:\LLM Engine\
├── Cargo.toml                  # Single pure-Rust crate (zero ML framework deps)
├── build.rs                    # Compiles kernels/*.cu -> sm_86 PTX via nvcc 13.3.33
├── DESIGN.md                   # This architecture & roofline document
├── BENCHMARK_REPORT.md         # Final measured results vs hardware roofline (Phase 3)
├── kernels/
│   ├── common.cuh              # Warp reductions, fp16/bf16/e8m0 helpers, __dp4a macros
│   ├── quant_gemv.cu           # Fused dequant + GEMV & batched GEMM (Q4_0, Q5_0, Q8_0, Q2_K, Q3_K, Q4_K, Q6_K, MXFP4, F16/F32)
│   ├── ops.cu                  # RMSNorm, QK-Norm, RoPE (NeoX/GPT-J/YaRN), SwiGLU (std + OAI clamp), ShortConv, Softmax
│   └── attention.cu            # GQA FlashDecoding online-softmax attention (FP16 KV, sliding window, attention sinks)
└── src/
    ├── main.rs                 # CLI: `run`, `bench`, `profile`, `bench-hw`
    ├── gguf.rs                 # Zero-copy GGUF v3 parser + Windows mmap (`CreateFileMappingW` / `MapViewOfFile`)
    ├── tokenizer.rs            # Pure Rust GPT-2 / Qwen2 / LFM2 / GPT-4o byte-level BPE tokenizer + chat templates
    ├── quant.rs                # Exact block structs, FP32 reference dequantizers, AVX2 + AVX-512 + VNNI CPU GEMV/GEMM kernels
    ├── cuda.rs                 # Raw dynamic FFI bindings to `nvcuda.dll` (context, streams, events, pinned host, PTX module loader)
    ├── gpu_ops.rs              # High-level wrappers launching custom sm_86 CUDA kernels + scratch arena allocator
    ├── tiered.rs               # 3-Tier Memory Engine (Tier 0 VRAM LFU/LRU slab + Tier 1 Pinned/Aligned RAM LRU + Tier 2 Async Overlapped Direct I/O NVMe)
    ├── model.rs                # Unified Transformer + MoE + Hybrid ShortConv execution engine (`llama`, `qwen2`, `qwen3`, `qwen3moe`, `lfm2moe`, `gpt-oss`)
    ├── spec.rs                 # Speculative decoding (VRAM Draft Model with lossless rejection sampling + N-Gram Prompt/Suffix Lookup)
    ├── sampler.rs              # Greedy, temperature, top-k, top-p (nucleus), repetition penalty, XorShift64 PRNG
    ├── profiler.rs             # Hardware event timers (CUDA events + QPC), cache hit counters, roofline BW % analyzer
    └── tests.rs                # Exhaustive accuracy unit tests against FP32 reference math (quants, RoPE, GQA, MoE, ShortConv, CUDA==CPU parity)
```

### 3.2 Exact Supported Architectures
Our unified model graph natively supports:
1. **`qwen2` / `qwen3` / `llama` (Dense)**:
   - Covers `Qwen2.5-0.5B`, `Qwen2.5-1.5B`, `Qwen3-0.6B`, `Qwen3-1.7B`, and dense models up to ~20B (via 3-tier layer streaming when total weights > 3.2 GiB).
   - Handles optional Q/K/V biases (`qwen2`), per-head QK-RMSNorm (`qwen3`), tied vs untied embeddings (`token_embd.weight` / `output.weight`), GQA, NeoX-style RoPE.
2. **`qwen3moe` (Primary 30B-Class MoE Target — `Qwen3-30B-A3B-Q2_K`, 11.26 GB)**:
   - 48 layers, `dim=2048`, 32Q/4KV GQA (`head_dim=128`), QK-Norm, 128 experts top-8 (`expert_ffn=768`), softmax routing with `norm_topk_prob=true`.
   - **Bonus**: Identical 151,936 tokenizer to **`Qwen3-0.6B-Q4_K_M`** (0.40 GB in VRAM!) — enables **real lossless draft-model speculative decoding** out of the box!
3. **`lfm2moe` (Hybrid ShortConv + MoE Target — `LFM2-24B-A2B-Q4_0`, 13.47 GB)**:
   - 40 layers (2 leading dense + 38 MoE; 30 double-gated ShortConv `B*x -> conv1d(L=3) -> C*x -> out_proj` + 10 GQA attention with QK-Norm), 64 experts top-4 (`expert_ffn=1536`), sigmoid gating (`expert_gating_func=2`) with `exp_probs_b.bias`, tied embeddings (`token_embd.weight` Q6_K).
4. **`gpt-oss` (Native MXFP4 MoE Target — `gpt-oss-20b-MXFP4`, 12.11 GB)**:
   - 24 layers, `dim=2880`, 64Q/8KV GQA (`head_dim=64`), alternating 128-token sliding-window / full attention, learned per-head `attn_sinks.weight`, YaRN RoPE (`base=150000`, `factor=32`), 32 experts top-4 (`MXFP4` weights + F32 biases), clamped SwiGLU ($\alpha=1.702$, $\text{limit}=7.0$, `up + 1.0` linear residual).

### 3.3 Quantization Formats & Fused Kernel Design
All layouts verified against GGUF v3 / `ggml-common.h`:

| GGML Type | ID | Block Elements | Bytes / Block | Effective bpw | CUDA Fused Kernel Strategy (`sm_86`) | CPU SIMD Kernel Strategy (i5-11260H) |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `Q4_0` | 2 | 32 | 18 | 4.50 | On-the-fly `Q8_1` activation + `__dp4a` int8×4 | AVX-512 / AVX2 nibble unpack + VNNI `vpdpbusd` |
| `Q5_0` | 6 | 32 | 22 | 5.50 | High-bit merge + `Q8_1` `__dp4a` | AVX2/AVX-512 bit unpack + FMA |
| `Q8_0` | 8 | 32 | 34 | 8.50 | Direct `int4` vectorized load + `Q8_1` `__dp4a` | AVX-512 VNNI `vpdpbusd` / FMA |
| `Q2_K` | 10 | 256 | 84 | 2.63 | 2-bit unpack per 16-elem sub-block + `Q8_1` `__dp4a` | AVX-512 / AVX2 super-block dot |
| `Q3_K` | 11 | 256 | 110 | 3.44 | 2-bit `qs` + 1-bit `hmask` + 6-bit scale + `__dp4a` | AVX-512 / AVX2 super-block dot |
| `Q4_K` | 12 | 256 | 144 | 4.50 | Vectorized 32-bit nibble loads + 6-bit `d/m` + `__dp4a` | AVX-512 / AVX2 super-block dot |
| `Q6_K` | 14 | 256 | 210 | 6.56 | `ql` (4-bit) \| `qh` (2-bit) + `i8` scale + `__dp4a` | AVX-512 / AVX2 super-block dot |
| `MXFP4` | 39 | 32 | 17 | 4.25 | Constant-memory 16-entry FP4 LUT + `E8M0` bit-shift scale | AVX-512 `vpshufb` 16-entry LUT + FMA |
| `F16`/`BF16`/`F32` | 1/30/0 | 1 | 2/2/4 | 16–32 | Coalesced `float4` / `half2` warp-reduced GEMV | AVX-512 / F16C FMA |

#### CUDA Kernel Micro-Architecture (`sm_86` GA107 — 16 SMs, 1.5 MiB L2)
To approach **187.21 GB/s** on batch=1 decode:
- **Zero intermediate dequant buffers**: Every weight block is loaded once into registers via coalesced 32-bit/128-bit transactions (`uint4` / `uint2`), unpacked in registers, dot-multiplied with L1/shared-memory-cached input activation `x` (quantized once per layer into `Q8_1` for integer `__dp4a`, or FP32 in shared memory), and reduced via warp shuffle `__shfl_down_sync`.
- **Multi-warp / Multi-row Occupancy**: Each thread block (128 threads = 4 warps) computes 4 output rows simultaneously (1 warp = 32 lanes streaming across K blocks in lockstep), ensuring `gridDim.x = ceil(N / 4)` easily launches 512–2048 blocks across all 16 SMs (64+ active warps/SM) to completely hide GDDR6 latency!
- **Batched Speculative / Prefill GEMM (`B = 2..16`)**: Same fused dequant kernel loops over `b = 0..B-1` activations kept in registers per loaded weight block — **1 weight load feeds `B` FMAs**, cutting memory traffic per token by `B×`!
- **Fused QKV & Gate+Up Projections**: Where possible, launch merged kernels (and fused `SiLU(gate) * up`, fused `residual_add + RMSNorm`) to cut WDDM kernel launch overhead (~5–8 µs/launch on Windows WDDM!).

### 3.4 3-Tier Memory Hierarchy & MoE Expert Caching Engine
```
┌─────────────────────────────────────────────────────────────────────────┐
│ TIER 0: RTX 3050 VRAM (3.7 GiB usable budget, 187.21 GB/s)              │
│  ├─ Pinned Shared Trunk (~0.55–1.30 GiB): Attn/ShortConv, Norms,        │
│  │  Routers, LM Head (NEVER evicted)                                    │
│  ├─ FP16 KV Cache (~0.08–0.35 GiB) + Scratch Arena (~0.10 GiB)          │
│  ├─ Optional Speculative Draft Model (~0.40 GiB for Qwen3-0.6B)         │
│  └─ Hot-Expert VRAM Slab Pool (~1.9–2.7 GiB):                           │
│     • Holds ~500–1,600 hottest experts across all layers                │
│     • Frequency-weighted LFU/LRU promotion during prompt + decode       │
│     • Executed directly by CUDA fused MoE kernel @ 187 GB/s             │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ (8 KB hidden/partial vec over PCIe,
                                │  OR 7.80 GB/s pinned DMA on promotion)
┌───────────────────────────────┴─────────────────────────────────────────┐
│ TIER 1: System RAM Expert LRU Cache (Configurable, e.g., 4–8 GiB)       │
│  ├─ 64-byte aligned / pinned slab slots for warm experts                │
│  ├─ Executed IN-PLACE on 6C/12T AVX-512 + VNNI persistent thread pool   │
│  │  @ 13.3–14.6 GB/s (1.8× faster than 7.80 GB/s PCIe H2D for batch=1!) │
│  ├─ Runs CONCURRENTLY with Tier 0 GPU experts in the same layer!        │
│  └─ Evicts least-recently-used expert slab on cold miss (zero OOM!)     │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Async Overlapped Direct I/O (QD=4..8,
                                │ 1.98–2.08 GB/s, 4 KB sector aligned)
┌───────────────────────────────┴─────────────────────────────────────────┐
│ TIER 2: NVMe SSD (Cold Experts & Dense Spillover, zero page-cache bloat)│
│  ├─ Windows `CreateFileW(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)`│
│  ├─ Sector-aligned 4 KB reads into pinned bounce/LRU slab buffers       │
│  ├─ Concurrent QD=4..8 reads for all missing experts in a layer         │
│  └─ Optional Layer-Ahead Prefetch Queue for predicted next-layer hits   │
└─────────────────────────────────────────────────────────────────────────┘
```

### 3.5 Zero-OOM Hard Memory Budgeting
On a 16 GB Windows laptop (where OS + background apps already hold ~7–11 GB), naive `mmap` of a 12–14 GB GGUF file causes catastrophic Windows working-set thrashing and paging storms. Our engine enforces **strict explicit byte budgets**:
- `--vram-budget-mb` (default: auto-detect free VRAM minus 300 MiB WDDM safety margin, ~3,600 MiB).
- `--ram-cache-mb` (default: auto-detect `GlobalMemoryStatusEx` available RAM × 70%, clamped safely, e.g., 3,500–7,000 MiB; user-overridable).
- Cold expert reads use `FILE_FLAG_NO_BUFFERING` so Windows **never bloats the filesystem cache** with 13 GB of cold weights!

---

## 4. Execution & Verification Roadmap
1. **Milestone 1 (Core Engine + Small VRAM-Resident Model)**:
   - Build pure Rust GGUF v3 mmap loader, byte-level BPE tokenizer, CPU AVX2/AVX-512 + custom CUDA `sm_86` kernels (`Q4_0`, `Q5_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q6_K`, `MXFP4`, `F16`, `F32`), RoPE, GQA, FP16 KV cache, greedy/top-p sampler.
   - Unit tests validating every quant dequantizer, CUDA vs FP32 reference matmul (`max_err < 1e-3`), RoPE, GQA attention, and SwiGLU.
   - Download `Qwen3-0.6B-Q4_K_M` (0.40 GB) & `Qwen2.5-1.5B-Instruct-Q4_K_M` (1.12 GB), verify coherent text output, and hit **100–250+ T/s** in VRAM!
2. **Milestone 2 (MoE + 3-Tier Memory Engine + Speculative Decoding)**:
   - Implement `qwen3moe`, `lfm2moe`, and `gpt-oss` forward passes, Tier 0 VRAM hot-expert slab cache, Tier 1 RAM LRU + persistent AVX-512/VNNI thread pool (concurrent GPU+CPU split-expert dispatch!), Tier 2 Windows async overlapped `NO_BUFFERING` NVMe expert streamer, plus dense layer streaming for large dense models.
   - Implement lossless Draft-Model speculative decoding (`Qwen3-0.6B` -> `Qwen3-30B-A3B` / `Qwen3-1.7B`) AND zero-VRAM N-Gram prompt/suffix speculative decoding with batched target verification!
3. **Milestone 3 (CLI + Profiler + 20B–30B MoE Verification & Optimization)**:
   - Build clean CLI (`run`, `bench`, `profile`, `bench-hw`) reporting exact prompt eval T/s, decode T/s, peak VRAM/RAM, Tier 0/1/2 cache hit %, speculative acceptance rate, and measured bandwidth utilization % vs hardware roofline.
   - Download and run a real 20B–30B MoE GGUF (`Qwen3-30B-A3B-Q2_K` 11.26 GB — and/or `LFM2-24B-A2B-Q4_0` / `gpt-oss-20b-MXFP4`), verify zero OOM crashes, real coherent outputs, profile every microsecond bottleneck, iteratively optimize kernels + caching + speculation, and write `BENCHMARK_REPORT.md` with honest Before vs After vs Hardware Roofline proof.
