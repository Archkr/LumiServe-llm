---
name: GPU Benchmark Report
about: Share verified FerrousLLM speed results from your GPU (RTX 20xx / 30xx / 40xx / 50xx)
title: "[Benchmark]: <GPU Model> — <Model Name>"
labels: benchmark
---

## Hardware Specs
- **GPU & VRAM:** (e.g. RTX 4060 Laptop 8 GB / RTX 5080 16 GB)
- **NVIDIA Driver Version:** (from `nvidia-smi`)
- **CPU & Threads Used:** (e.g. Ryzen 7 7840HS, `--threads 8`)
- **System RAM:** (e.g. 32 GB DDR5)
- **Storage:** (e.g. PCIe Gen4 NVMe SSD)
- **Build:** (`v0.3.0` prebuilt PTX 8.0 `.exe` or compiled locally with `FERROUS_CUDA_ARCH=...`)

## Command Run
```powershell
.\ferrous-llm-v0.3.0-win-x64.exe bench --model .\models\<model.gguf> --max-tokens 64 --ctx 1024 --runs 3 --chat --threads 6
```

## Raw `FERROUS-LLM TELEMETRY` Output
```text
Paste the full unedited [load], [mem], [moe], [bench run], and FERROUS-LLM TELEMETRY block here
```
