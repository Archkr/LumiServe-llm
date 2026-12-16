# Security Policy

## Local-First Design

**FerrousLLM** is a 100% offline, local inference engine:
- It makes **zero outbound network requests** and sends **zero telemetry**.
- Model `.gguf` files are opened **read-only** (`GENERIC_READ` / `FILE_FLAG_NO_BUFFERING`) and are never modified on disk.
- No external third-party Cargo crates are linked into the binary.

---

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.3.x` (Latest) | Yes |
| `< 0.3.0` | No |

---

## Reporting a Vulnerability

Because FerrousLLM parses untrusted binary `.gguf` files and uses `unsafe` Rust for CUDA FFI, SIMD intrinsics, and Win32 Direct I/O, we take memory-safety and parser bugs seriously (e.g., out-of-bounds reads/writes, integer overflows in GGUF tensor/metadata parsing, or path traversal bugs).

**Please do not report security vulnerabilities in public GitHub Issues.**

Instead, please report them privately using GitHub's built-in **Private Vulnerability Reporting**:
- Open a private advisory at: **[Report a vulnerability](https://github.com/rohitrppatil9188/ferrous-llm/security/advisories/new)**

Please include:
1. A description of the vulnerability and potential impact.
2. Steps to reproduce (or a minimal malformed GGUF / CLI reproducer).
3. Your OS, GPU, NVIDIA driver version, and FerrousLLM version (`v0.3.0` or commit hash).

We will acknowledge reports as quickly as possible and coordinate a fix before public disclosure.
