---
name: GPU Benchmark Report
about: Share verified LumiServe-llm speed results from your GPU (RTX 20xx / 30xx / 40xx / 50xx on Windows or Linux)
title: "[Benchmark]: <GPU Model> - <Model Name>"
labels: benchmark
---

## Hardware Specs
- **OS:** (e.g. Windows 11 x64 / Arch Linux x64)
- **GPU & VRAM:** (e.g. RTX 4070 Laptop 8 GB / RTX 5080 16 GB)
- **NVIDIA Driver Version:** (from `nvidia-smi`)
- **CPU & Threads Used:** (e.g. Ryzen 7 7840HS, `--threads 8`)
- **System RAM:** (e.g. 32 GB DDR5)
- **Storage:** (e.g. PCIe Gen4 NVMe SSD)
- **Build:** (`sm_75` default or compiled locally with `LUMISERVE_CUDA_ARCH=...`)

## Command Run
```bash
./target/release/lumiserve-llm bench --model ./models/<model.gguf> --max-tokens 64 --ctx 1024 --runs 3 --chat
```

## Raw `LUMISERVE-LLM TELEMETRY` Output
```text
Paste the full unedited [load], [mem], [moe], [bench run], and LUMISERVE-LLM TELEMETRY block here
```
