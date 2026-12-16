# Contributing to FerrousLLM

Thank you for your interest in contributing to **FerrousLLM**! Whether you want to submit a GPU benchmark report, add a new model architecture, optimize a CUDA/AVX kernel, or help port the engine to Linux, contributions are welcome.

---

## Core Design Rules

Before opening a Pull Request, please keep these core project principles in mind:

1. **Zero External Cargo Crates:** `Cargo.toml` intentionally has **0** third-party crate dependencies (`std` + Win32/CUDA driver FFI only). Please do not add external Rust crates.
2. **Verify Math Against FP32 Reference:** Any new quantization format, CUDA kernel, SIMD kernel, or attention/MoE op must include a unit test validating numerical accuracy against an FP32 reference implementation.
3. **Never Compromise Memory Safety Headroom:** FerrousLLM is built to run safely on constrained consumer laptops (4 GB VRAM + 16 GB RAM). Changes must never cause runaway OS swap thrashing or OOM crashes — always enforce safe VRAM/RAM reserves.
4. **Honest Benchmarks Only:** Never fake, extrapolate, or cherry-pick numbers. Include cold-start/TTFT, steady-state decode T/s, peak VRAM/RAM, and hardware specs.

---

## High-Impact Areas Looking for Contributions

- **New Model Architectures:** Gemma 2/3, Phi-3/4, DeepSeek-V3 (MLA), Qwen3.5/3.8 hybrid-dense, Vision/Multimodal models.
- **Additional GGUF Quantizations:** I-quants (`IQ1`, `IQ2`, `IQ3`, `IQ4_XS` / `IQ4_NL`) and legacy `Q4_1` / `Q5_1`.
- **Cross-Platform Support:** Linux port (`libcuda.so` + `O_DIRECT` / `io_uring` async Direct I/O) and CPU-only fallback mode.
- **Hardware Benchmarks:** Real-world `bench` reports on RTX 20xx, 30xx, 40xx, and 50xx GPUs using our [GPU Benchmark Issue Template](.github/ISSUE_TEMPLATE/gpu_benchmark.md).

---

## Local Development Setup (Windows x64)

### Prerequisites
- [Rust](https://rustup.rs/) (`rustc >= 1.85`, edition 2024)
- Visual Studio C++ Build Tools (MSVC)
- [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (`nvcc` in `CUDA_PATH` or `PATH`)

### Build & Run Tests

```powershell
# Build optimized release binary (universal sm_75 PTX by default)
cargo build --release

# Optional: compile specifically for your local GPU architecture
# $env:FERROUS_CUDA_ARCH = "sm_86"   # RTX 30xx
# $env:FERROUS_CUDA_ARCH = "sm_89"   # RTX 40xx
# $env:FERROUS_CUDA_ARCH = "sm_120"  # RTX 50xx
# cargo build --release

# Run the full GPU + CPU mathematical verification suite (9 unit tests)
cargo test --release -- --nocapture
```

---

## Pull Request Checklist

1. Ensure `cargo build --release` succeeds with **0 warnings and 0 errors**.
2. Ensure `cargo test --release -- --nocapture` passes **100% of unit tests**.
3. If modifying inference performance or memory scheduling, include **Before vs. After** live `bench` output on at least one real GGUF model.
4. Keep commits focused, clean, and free of large model files or temporary logs.
