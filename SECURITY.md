# Security Policy

## Local-First Design

**LumiServe-llm** is a 100% offline, local inference engine and HTTP/SSE server:
- It makes **zero outbound network requests** and sends **zero telemetry**.
- The HTTP server (`serve`) binds to `127.0.0.1` by default so it is only reachable locally unless you explicitly pass `--host`.
- Model `.gguf` files are opened **read-only** (`FILE_FLAG_NO_BUFFERING` on Windows, `O_RDONLY | O_DIRECT` / `mmap` on Linux) and are never modified on disk.
- No external third-party Cargo crates are linked into the binary.

---

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.3.x` (Latest) | Yes |
| `< 0.3.0` | No |

---

## Reporting a Vulnerability

Because LumiServe-llm parses untrusted binary `.gguf` files, parses HTTP/JSON requests in `serve`, and uses `unsafe` Rust for CUDA FFI, SIMD intrinsics, and OS Direct I/O, we take memory-safety and parser bugs seriously (such as out-of-bounds reads/writes, integer overflows in GGUF tensor/metadata parsing, or request handling DoS issues).

**Please do not report security vulnerabilities in public GitHub Issues.**

Instead, please report them privately using GitHub's built-in **Private Vulnerability Reporting**:
- Open a private advisory at: **[Report a vulnerability](https://github.com/Archkr/LumiServe-llm/security/advisories/new)**

Please include:
1. A description of the vulnerability and potential impact.
2. Steps to reproduce (or a minimal malformed GGUF / HTTP / CLI reproducer).
3. Your OS (Windows or Linux), GPU, NVIDIA driver version, and LumiServe-llm version or commit hash.

We will acknowledge reports as quickly as possible and coordinate a fix before public disclosure.
