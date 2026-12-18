---
name: Bug Report
about: Report a crash, wrong output, or unexpected error in LumiServe-llm
title: "[Bug]: "
labels: bug
---

## Describe the Bug
A clear and concise description of what happened.

## Hardware & Environment
- **OS:** (e.g. Windows 11 24H2 x64 / Ubuntu 24.04 x64)
- **GPU & VRAM:** (e.g. RTX 3050 4 GB / RTX 4070 8 GB / RTX 5070 12 GB)
- **NVIDIA Driver Version:** (output of `nvidia-smi`)
- **CPU & System RAM:** (e.g. Intel i7-13700H, 32 GB RAM)
- **LumiServe-llm Version:** (commit hash or release tag)

## Model & Exact Command Run
- **Model File & Quantization:** (e.g. `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf`)
- **Command:**
```bash
./target/release/lumiserve-llm serve --model ...
```

## Full Terminal Output / Error Log
```text
Paste the startup [load]/[mem]/[moe] lines and full error message here
```
