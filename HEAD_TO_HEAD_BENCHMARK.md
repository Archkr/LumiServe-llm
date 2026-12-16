# Head-to-Head Benchmark: `ferrous-llm` vs. `llama.cpp b13363` vs. `Ollama v0.40.14`

**Date**: 2026-12-16  
**Hardware**: Windows 11 Laptop — **NVIDIA RTX 3050 Laptop (4 GiB VRAM)**, **1×16 GiB Single-Channel DDR4-2667 RAM**, **Intel Core i5-11260H (6C/12T AVX-512 VNNI)**, **KIOXIA 512 GB NVMe SSD** (AC power, `~8.3–10.1 GiB` free RAM during matched runs).

---

## 1. Tested Engines (All Same Machine, Same Session, Same Exact `.gguf` Files)

| Engine | Version & Backend | Notes |
| :--- | :--- | :--- |
| **`ferrous-llm` (Ours)** | Pure from-scratch **Rust** (`18,318` LOC, **0** third-party Cargo crates) + custom `sm_86` CUDA PTX (`4,795` LOC) + AVX-512 VNNI + Win32 Overlapped Direct I/O (`2.53 MB` binary) | Per-expert 3-tier dynamic hot-cache (VRAM + RAM LRU + async NVMe) + zero-trap spin sync + indirect CUDA Graphs + SSD-Direct Engram + built-in MTP spec decode. |
| **`llama.cpp`** | Official **`b13363`** Windows **CUDA 13.5** + **AVX-512 Icelake** CPU (`ggml-cuda.dll` + `ggml-cpu-icelake.dll`) | Given its **strongest fair configuration** on every model: FlashAttention (`-fa 1`), `-t 6`, `-c 1024`, `--temp 0`, sweeping BOTH automatic `-fitt 256 -fitc 1024` AND explicit hand-tuned `-ngl 99 -ncmoe N`. Best result reported! |
| **`Ollama`** | Installed **`v0.40.14`** (`llamacpp` runner, `OLLAMA_FLASH_ATTENTION=1`, `num_ctx=1024`, `num_thread=6`, `temperature=0`) | Registered exact same `.gguf` files via zero-copy NTFS hardlinks on `F:` (`0` bytes duplicated). |

---

## 2. Exact Same-Session Head-to-Head Results (AC Power, `8.3–10.1 GiB` Free RAM)

**Prompt**: `"Explain what a Mixture of Experts neural network is in 3 concise sentences."` (`--ctx 1024`, `--threads 6`, `--temp 0`; plus Python coding prompt for `Qwen4-35B-A3B`).

| Model (Real GGUF) | Size | **`llama.cpp b13363`**<br>*(Best Tuned CUDA + AVX-512)* | **`Ollama v0.40.14`**<br>*(CUDA + FlashAttn)* | **`ferrous-llm` (Ours)**<br>*(From-Scratch Rust + CUDA)* | **Our Speedup** |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **LFM2.5-8B-A1B (`Q6_K`)**<br>*8.5B MoE, 1B–2.5B active* | `6.96 GB` | Cold (`-fit`): `2.93 T/s`<br>Warm (`-fitt 256`): `9.69–11.24 T/s`<br>Warm (`-ngl 99 -ncmoe 16`): **`10.91 T/s`**<br>*(Peak across all configs: **`11.24 T/s`**)* | Load `36.0s` (`69/31%` CPU/GPU)<br>Run 1: **`18.07 T/s`** *(TTFT `10.4s`)*<br>Run 2–3 Warm: **`14.43–15.10 T/s`** | Load **`6.5s`** *(100% prewarm)*<br>Cold Run 1: **`25.21 T/s`** *(TTFT `1.4s`)*<br>Warm Run 3: **`53.72 T/s`** (`steady 54.63`)<br>*(Clean peak: **`56.05–57.66 T/s`**)* | **`4.8×`** vs `llama.cpp`<br>**`3.0×–3.7×`** vs `Ollama`<br>**`5.5×`** faster load vs Ollama |
| **Qwen3-30B-A3B (`Q2_K`)**<br>*30.5B MoE, 3B active* | `11.26 GB` | Cold (`-fit`): `1.62 T/s`<br>Warm (`-fitt 256`): `6.74 T/s`<br>Warm (`-ngl 99 -ncmoe 42`): **`7.16 T/s`**<br>*(Best tuned config: **`7.16 T/s`**)* | Load `36.6s` (`79/21%` CPU/GPU)<br>Cold Run 1: **`4.86 T/s`** *(TTFT `36.4s`!)*<br>Warm Run 2: **`15.03 T/s`** | Load **`14.3s`** *(100% prewarm)*<br>Cold Run 1: **`21.90 T/s`** *(TTFT `1.97s`)*<br>Warm Run 2: **`42.10 T/s`** (`steady 42.88`)<br>*(Clean peak: **`44.69–46.39 T/s`**)* | **`5.9×`** vs `llama.cpp`<br>**`2.8×`** warm / **`4.5×`** cold vs `Ollama`<br>**`18.5×`** faster cold TTFT! |
| **Qwen3-30B-A3B (`Q6_K`)**<br>*30.5B MoE, 3B active* | **`25.09 GB`** | Cold (`-fit`): `1.08 T/s` *(TTFT `39.3s`, ate `7.8 GB` mmap -> `0.48 GB` free RAM!)*<br>Warm (`-ngl 99 -ncmoe 44`): `1.27 T/s`<br>Warm (`-ngl 99 -ncmoe 48`): **`1.59 T/s`** | **CRASHED ON LOAD (OOM)**<br>*`failed to allocate CUDA_Host buffer of size 4293918720`* | Load **`1.25s`** (`0` OS page bloat!)<br>Cold Run 1: **`5.09 T/s`** *(TTFT `15.0s`)*<br>Warm Run 2: **`8.58 T/s`** (`steady 8.67`)<br>*(Clean SSD peak: **`9.24–10.03 T/s`**)* | **`5.4×`** vs `llama.cpp` (`7.9×` vs `-fit`)<br>**Runs cleanly where Ollama OOMs!** |
| **Qwen4-35B-A3B (`UD-Q6_K`)**<br>*35B MoE + 21.76 GB Engram* | **`50.95 GB`** | **Cannot load cross-drive split**<br>*(requires all `50.95 GB` in one folder & mmap-thrashes 16 GB RAM)* | **Cannot load (OOM)**<br>*(already OOMs at `25 GB`)* | Load **`2.86s`** (**`0 MiB`** VRAM/RAM for 21.76 GB Engram!)<br>Prose (`MTP K=2`): Cold `6.94` \| Warm **`10.62 T/s`**<br>Code (`MTP K=3`): Cold `7.38` \| Warm **`9.86–11.05 T/s`**<br>Counting (`DFlash2 K=7`): Warm **`17.37 T/s`** | **Only engine running real `50.95 GB` Q6 at `10+ T/s` on 4 GB VRAM / 16 GB RAM!** |

---

## 3. Why `ferrous-llm` Is `3×` to `6×` Faster on a 4 GB VRAM / 16 GB RAM Laptop

This is **not** because `llama.cpp` has slow kernels (`llama.cpp` is an incredible general-purpose engine with decades of engineering!). It is a **fundamental architectural difference** specifically for **sparse MoE models on low-VRAM / 16 GB laptops**:

1. **Per-Expert Dynamic Hot-Cache vs. Whole-Layer Offload**:
   - `llama.cpp` and `Ollama` offload **whole layers** (`-ngl` / `-ncmoe`) to VRAM. On a 4 GB RTX 3050, only ~20–30% of layers fit in VRAM, forcing 70–80% of all expert math onto slow single-channel DDR4 (or disk!).
   - `ferrous-llm` keeps **100% of attention/trunk layers in VRAM** AND dynamically caches the **hottest individual experts across ALL layers** in the remaining VRAM — hitting **`83–85%` VRAM hit rate** on `LFM2.5-8B` and `Qwen3-30B-Q2_K`, and **`55.7%` VRAM hit rate** on `25 GB` `Qwen3-30B-Q6_K` using only **8.7%** of its experts!
2. **Explicit Bounded Direct I/O vs. OS `mmap` Page Thrashing**:
   - When a 25 GB or 51 GB model exceeds 16 GB RAM, `mmap` lets Windows fill RAM with cold pages until `FreeRAM` drops to `< 0.5 GB` (`llama.cpp` dropped to `1.08–1.59 T/s`; `Ollama` crashed with OOM).
   - `ferrous-llm` bypasses the OS page cache completely (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`), streams cold experts at QD=6–15 overlapped behind AVX-512 compute, predicts Layer `l+1` cold misses via a GPU shadow-router, and streams `Qwen4`'s `21.76 GB` Engram at **`0 MiB` RAM / `0 MiB` VRAM**.
3. **Zero-Trap Windows WDDM Sync + Indirect CUDA Graphs + Built-In MTP Spec Decode**:
   - Eliminates `48×` per-layer Windows WDDM `cuStreamSynchronize` stalls, fuses CPU delta adds into CUDA Graphs, keeps the RTX 3050 locked in P0 boost clocks with a `0.60 ms` micro-heartbeat, and runs `Qwen4`'s built-in MTP head with `0.08 ms` zero-MoE KV catchup (`2.3–3.8 tok/step`).
