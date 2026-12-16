import concurrent.futures
import ctypes
import hashlib
import json
import msvcrt
import os
import pathlib
import ssl
import sys
import time
import urllib.request

def set_sparse_windows(f, enable=True):
    if os.name != "nt":
        return
    try:
        handle = msvcrt.get_osfhandle(f.fileno())
        FSCTL_SET_SPARSE = 0x000900C4
        flag = ctypes.c_byte(1 if enable else 0)
        br = ctypes.c_ulong(0)
        ctypes.windll.kernel32.DeviceIoControl(
            ctypes.c_void_p(handle),
            FSCTL_SET_SPARSE,
            ctypes.byref(flag),
            1,
            None,
            0,
            ctypes.byref(br),
            None,
        )
    except Exception:
        pass

def set_eof_instant_windows(f, size):
    if os.name != "nt":
        f.truncate(size)
        return
    handle = msvcrt.get_osfhandle(f.fileno())
    new_pos = ctypes.c_longlong(0)
    ok = ctypes.windll.kernel32.SetFilePointerEx(
        ctypes.c_void_p(handle),
        ctypes.c_longlong(size),
        ctypes.byref(new_pos),
        0,  # FILE_BEGIN
    )
    if not ok or not ctypes.windll.kernel32.SetEndOfFile(ctypes.c_void_p(handle)):
        f.truncate(size)

if len(sys.argv) < 3:
    print("Usage: download_hf_gguf.py <repo> <filename> [dest_dir]")
    sys.exit(1)

repo = sys.argv[1]
fname = sys.argv[2]
dest_dir = pathlib.Path(sys.argv[3]) if len(sys.argv) >= 4 else pathlib.Path("./models")
dest_dir.mkdir(parents=True, exist_ok=True)

ctx = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE"))
url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
local_name = pathlib.PurePosixPath(fname).name
dest = dest_dir / local_name
part = dest.with_suffix(".part")
state_file = dest.with_suffix(".done_chunks.json")
state_tmp = dest.with_suffix(".done_chunks.json.tmp")

parent = str(pathlib.PurePosixPath(fname).parent)
api_url = (
    f"https://huggingface.co/api/models/{repo}/tree/main"
    if parent in ("", ".")
    else f"https://huggingface.co/api/models/{repo}/tree/main/{parent}"
)
with urllib.request.urlopen(
    urllib.request.Request(api_url, headers={"User-Agent": "ferrous-llm"}),
    context=ctx,
    timeout=30,
) as r:
    items = json.loads(r.read().decode())
meta = next(it for it in items if it.get("path") == fname)
total = int(meta["size"])
expected_sha = meta["lfs"]["oid"]
print(f"Target: {fname} ({total / 1e9:.2f} GB) | LFS SHA-256: {expected_sha}", flush=True)

if dest.exists() and dest.stat().st_size == total:
    print(f"Already downloaded: {dest}", flush=True)
    raise SystemExit(0)

chunk_size = 16 * 1024 * 1024  # 16 MiB chunks (faster resume & progress)
ranges = []
off = 0
while off < total:
    end = min(off + chunk_size - 1, total - 1)
    ranges.append((len(ranges), off, end))
    off = end + 1

done_set = set()
if part.exists() and part.stat().st_size == total and state_file.exists():
    done_set = set(json.loads(state_file.read_text()))
    print(f"Resuming: {len(done_set)}/{len(ranges)} chunks already complete!", flush=True)
else:
    with open(part, "wb") as f:
        set_sparse_windows(f, True)
        set_eof_instant_windows(f, total)
    state_file.write_text("[]")

todo = [r for r in ranges if r[0] not in done_set]
print(f"Downloading {len(todo)}/{len(ranges)} chunks via 8 parallel streams...", flush=True)

done_bytes = sum(ranges[i][2] - ranges[i][1] + 1 for i in done_set)
t0 = time.time()
session_bytes = 0


def save_state():
    state_tmp.write_text(json.dumps(sorted(done_set)))
    state_tmp.replace(state_file)


def fetch_chunk(item):
    idx, s, e = item
    for attempt in range(6):
        try:
            rreq = urllib.request.Request(
                url, headers={"Range": f"bytes={s}-{e}", "User-Agent": "ferrous-llm"}
            )
            with urllib.request.urlopen(rreq, context=ctx, timeout=180) as resp:
                data = resp.read()
            if len(data) != (e - s + 1):
                raise IOError(f"Short read {len(data)} != {e - s + 1}")
            with open(part, "r+b") as f:
                f.seek(s)
                f.write(data)
            return idx, len(data)
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 * (attempt + 1))


with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    futs = [ex.submit(fetch_chunk, item) for item in todo]
    for k, fut in enumerate(concurrent.futures.as_completed(futs), 1):
        idx, n = fut.result()
        done_set.add(idx)
        done_bytes += n
        session_bytes += n
        if k % 8 == 0 or k == len(todo):
            save_state()
            dt = time.time() - t0
            mb_s = session_bytes / 1e6 / max(dt, 0.1)
            eta = (total - done_bytes) / max(session_bytes / max(dt, 0.1), 1.0)
            print(
                f"  [{len(done_set)}/{len(ranges)}] {done_bytes / 1e9:.2f}/{total / 1e9:.2f} GB ({mb_s:.1f} MB/s, ETA {eta / 60:.1f} min)",
                flush=True,
            )

print("Verifying exact SHA-256...", flush=True)
h = hashlib.sha256()
with open(part, "rb") as f:
    while True:
        buf = f.read(16 * 1024 * 1024)
        if not buf:
            break
        h.update(buf)
got = h.hexdigest()
print(f"SHA-256: {got}", flush=True)
if got.lower() != expected_sha.lower():
    raise RuntimeError(f"SHA-256 MISMATCH! expected {expected_sha}, got {got}")
with open(part, "r+b") as f:
    set_sparse_windows(f, False)
part.replace(dest)
if state_file.exists():
    state_file.unlink()
print(f"COMPLETE & VERIFIED: {dest} ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)
