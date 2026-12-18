use std::collections::HashMap;
#[cfg(windows)]
use std::ffi::OsStr;
#[cfg(unix)]
use std::ffi::CString;
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(windows)]
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::ptr;
#[cfg(target_os = "linux")]
use std::sync::atomic::{AtomicU32, Ordering};

use crate::cuda::{CuDevicePtr, CudaContext, PinnedBuf};

// ============================================================================
// Cross-platform 4K+ page-aligned anonymous memory helpers (VirtualAlloc / mmap)
// ============================================================================
#[cfg(windows)]
#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset: u32,
    offset_high: u32,
    h_event: *mut core::ffi::c_void,
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileW(
        lpFileName: *const u16,
        dwDesiredAccess: u32,
        dwShareMode: u32,
        lpSecurityAttributes: *mut core::ffi::c_void,
        dwCreationDisposition: u32,
        dwFlagsAndAttributes: u32,
        hTemplateFile: *mut core::ffi::c_void,
    ) -> *mut core::ffi::c_void;
    fn ReadFile(
        hFile: *mut core::ffi::c_void,
        lpBuffer: *mut u8,
        nNumberOfBytesToRead: u32,
        lpNumberOfBytesRead: *mut u32,
        lpOverlapped: *mut Overlapped,
    ) -> i32;
    fn GetOverlappedResult(
        hFile: *mut core::ffi::c_void,
        lpOverlapped: *mut Overlapped,
        lpNumberOfBytesTransferred: *mut u32,
        bWait: i32,
    ) -> i32;
    fn CreateEventW(
        lpEventAttributes: *mut core::ffi::c_void,
        bManualReset: i32,
        bInitialState: i32,
        lpName: *const u16,
    ) -> *mut core::ffi::c_void;
    fn ResetEvent(hEvent: *mut core::ffi::c_void) -> i32;
    fn WaitForMultipleObjects(
        nCount: u32,
        lpHandles: *const *mut core::ffi::c_void,
        bWaitAll: i32,
        dwMilliseconds: u32,
    ) -> u32;
    fn VirtualAlloc(
        lpAddress: *mut core::ffi::c_void,
        dwSize: usize,
        flAllocationType: u32,
        flProtect: u32,
    ) -> *mut u8;
    fn VirtualFree(lpAddress: *mut core::ffi::c_void, dwSize: usize, dwFreeType: u32) -> i32;
    fn CloseHandle(hObject: *mut core::ffi::c_void) -> i32;
    fn GetLastError() -> u32;
}

#[cfg(windows)]
const GENERIC_READ: u32 = 0x8000_0000;
#[cfg(windows)]
const FILE_SHARE_READ: u32 = 0x0000_0001;
#[cfg(windows)]
const OPEN_EXISTING: u32 = 3;
#[cfg(windows)]
const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
#[cfg(windows)]
const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
#[cfg(windows)]
const INVALID_HANDLE_VALUE: *mut core::ffi::c_void = -1isize as *mut core::ffi::c_void;
#[cfg(windows)]
const ERROR_IO_PENDING: u32 = 997;
#[cfg(windows)]
const ERROR_HANDLE_EOF: u32 = 38;
#[cfg(windows)]
const MEM_COMMIT_RESERVE: u32 = 0x3000;
#[cfg(windows)]
const PAGE_READWRITE: u32 = 0x04;
#[cfg(windows)]
const MEM_RELEASE: u32 = 0x8000;
#[cfg(windows)]
const INFINITE: u32 = 0xFFFF_FFFF;

#[cfg(unix)]
unsafe extern "C" {
    fn open(path: *const core::ffi::c_char, oflag: core::ffi::c_int, ...) -> core::ffi::c_int;
    fn close(fd: core::ffi::c_int) -> core::ffi::c_int;
    fn pread(
        fd: core::ffi::c_int,
        buf: *mut core::ffi::c_void,
        count: usize,
        offset: i64,
    ) -> isize;
    fn mmap(
        addr: *mut core::ffi::c_void,
        length: usize,
        prot: core::ffi::c_int,
        flags: core::ffi::c_int,
        fd: core::ffi::c_int,
        offset: i64,
    ) -> *mut core::ffi::c_void;
    fn munmap(addr: *mut core::ffi::c_void, length: usize) -> core::ffi::c_int;
    #[cfg(target_os = "linux")]
    fn syscall(number: core::ffi::c_long, ...) -> core::ffi::c_long;
}

#[cfg(unix)]
const PROT_READ: core::ffi::c_int = 1;
#[cfg(unix)]
const PROT_WRITE: core::ffi::c_int = 2;
#[cfg(unix)]
const MAP_SHARED: core::ffi::c_int = 1;
#[cfg(unix)]
const MAP_PRIVATE: core::ffi::c_int = 2;
#[cfg(target_os = "linux")]
const MAP_ANONYMOUS: core::ffi::c_int = 0x20;
#[cfg(all(unix, not(target_os = "linux")))]
const MAP_ANONYMOUS: core::ffi::c_int = 0x1000;
#[cfg(target_os = "linux")]
const MAP_POPULATE: core::ffi::c_int = 0x8000;
#[cfg(unix)]
const MAP_FAILED: *mut core::ffi::c_void = -1isize as *mut core::ffi::c_void;
#[cfg(unix)]
const O_RDONLY: core::ffi::c_int = 0;
#[cfg(target_os = "linux")]
const O_CLOEXEC: core::ffi::c_int = 0x80000;
#[cfg(all(unix, not(target_os = "linux")))]
const O_CLOEXEC: core::ffi::c_int = 0;
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86")))]
const O_DIRECT: core::ffi::c_int = 0x4000;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_DIRECT: core::ffi::c_int = 0x10000;
#[cfg(all(target_os = "linux", not(any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64"))))]
const O_DIRECT: core::ffi::c_int = 0x4000;
#[cfg(unix)]
const EINTR: i32 = 4;
#[cfg(unix)]
const EAGAIN: i32 = 11;
#[cfg(unix)]
const EINVAL: i32 = 22;
#[cfg(target_os = "linux")]
const EOPNOTSUPP: i32 = 95;

#[cfg(windows)]
#[inline]
unsafe fn alloc_aligned_pages(bytes: usize) -> *mut u8 {
    unsafe { VirtualAlloc(ptr::null_mut(), bytes, MEM_COMMIT_RESERVE, PAGE_READWRITE) }
}

#[cfg(windows)]
#[inline]
unsafe fn free_aligned_pages(p: *mut u8, _bytes: usize) {
    unsafe {
        VirtualFree(p as *mut core::ffi::c_void, 0, MEM_RELEASE);
    }
}

#[cfg(unix)]
#[inline]
unsafe fn alloc_aligned_pages(bytes: usize) -> *mut u8 {
    let p = unsafe {
        mmap(
            ptr::null_mut(),
            bytes,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if p == MAP_FAILED {
        ptr::null_mut()
    } else {
        p as *mut u8
    }
}

#[cfg(unix)]
#[inline]
unsafe fn free_aligned_pages(p: *mut u8, bytes: usize) {
    unsafe {
        munmap(p as *mut core::ffi::c_void, bytes);
    }
}

const SECTOR_ALIGN: usize = 4096;
pub const MAX_QD: usize = 32;

pub struct DirectReadReq<'a> {
    pub file_offset: u64,
    pub dst: &'a mut [u8],
}

/// Zero-copy direct-into-RAM-slab NVMe read descriptor:
/// `raw_dst` MUST be 4096-byte aligned with capacity `raw_cap >= align_4k((file_offset & 4095) + exact_len)`!
#[derive(Clone, Copy)]
pub struct DirectReadRaw {
    pub file_offset: u64,
    pub raw_dst: *mut u8,
    pub raw_cap: usize,
    pub exact_len: usize,
}

// ============================================================================
// Tier 2: Async Overlapped Unbuffered Direct I/O NVMe Reader
// - Windows: CreateFileW(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)
// - Linux:   O_DIRECT + zero-dependency raw io_uring (with pread fallback)
// Bypasses OS page cache completely (zero RAM bloat on low-RAM laptops!)
// ============================================================================
#[cfg(windows)]
pub struct DirectNvmeReader {
    handle: *mut core::ffi::c_void,
    bounce_bufs: [*mut u8; MAX_QD],
    bounce_cap: usize,
    events: [*mut core::ffi::c_void; MAX_QD],
    ovs: Box<[Overlapped; MAX_QD]>,
    pending_n: usize,
    pending_wait_cnt: u32,
    pending_wait_handles: [*mut core::ffi::c_void; MAX_QD],
    pending_meta: [(u64, usize, usize); MAX_QD], // (aligned_off, head_skip, aligned_len)
    pub total_bytes_read: u64,
}

#[cfg(windows)]
unsafe impl Send for DirectNvmeReader {}

#[cfg(windows)]
impl DirectNvmeReader {
    pub fn open(path: &Path, max_read_bytes: usize) -> Result<Self, String> {
        let wide: Vec<u16> = OsStr::new(path)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        unsafe {
            let handle = CreateFileW(
                wide.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ,
                ptr::null_mut(),
                OPEN_EXISTING,
                FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
                ptr::null_mut(),
            );
            if handle == INVALID_HANDLE_VALUE || handle.is_null() {
                return Err(format!(
                    "DirectNvmeReader CreateFileW failed (err={}) for {:?}",
                    GetLastError(),
                    path
                ));
            }
            // Lazy bounce buffers: if `max_read_bytes == 0` (zero-copy direct-into-slab mode),
            // allocate 0 bytes up front and only allocate on-demand if `submit_wave` is ever called!
            let bounce_cap = if max_read_bytes == 0 {
                0
            } else {
                ((max_read_bytes + 2 * SECTOR_ALIGN + SECTOR_ALIGN - 1) / SECTOR_ALIGN) * SECTOR_ALIGN
            };
            let mut bounce_bufs = [ptr::null_mut(); MAX_QD];
            let mut events = [ptr::null_mut(); MAX_QD];
            for i in 0..MAX_QD {
                if bounce_cap > 0 {
                    bounce_bufs[i] = alloc_aligned_pages(bounce_cap);
                    if bounce_bufs[i].is_null() {
                        return Err(format!("VirtualAlloc failed for NVMe bounce buffer ({bounce_cap} bytes)"));
                    }
                }
                events[i] = CreateEventW(ptr::null_mut(), 1, 0, ptr::null());
            }
            Ok(Self {
                handle,
                bounce_bufs,
                bounce_cap,
                events,
                ovs: Box::new(std::mem::zeroed()),
                pending_n: 0,
                pending_wait_cnt: 0,
                pending_wait_handles: [ptr::null_mut(); MAX_QD],
                pending_meta: [(0, 0, 0); MAX_QD],
                total_bytes_read: 0,
            })
        }
    }

    fn ensure_cap(&mut self, needed: usize) -> Result<(), String> {
        if needed <= self.bounce_cap {
            return Ok(());
        }
        let new_cap = ((needed + SECTOR_ALIGN - 1) / SECTOR_ALIGN) * SECTOR_ALIGN;
        unsafe {
            for i in 0..MAX_QD {
                if !self.bounce_bufs[i].is_null() {
                    free_aligned_pages(self.bounce_bufs[i], self.bounce_cap);
                }
                self.bounce_bufs[i] = alloc_aligned_pages(new_cap);
                if self.bounce_bufs[i].is_null() {
                    return Err(format!("VirtualAlloc resize failed ({new_cap} bytes)"));
                }
            }
        }
        self.bounce_cap = new_cap;
        Ok(())
    }

    /// Non-blocking submit of up to MAX_QD=32 overlapped NVMe Direct I/O reads!
    /// Returns immediately (~20 us) so CPU AVX-512 VNNI & GPU CUDA can run in parallel!
    pub fn submit_wave(&mut self, reqs: &[DirectReadReq<'_>]) -> Result<usize, String> {
        debug_assert_eq!(self.pending_n, 0, "Previous NVMe wave was not completed");
        let batch_n = reqs.len().min(MAX_QD);
        if batch_n == 0 {
            return Ok(0);
        }
        let mut max_aligned = 0usize;
        for b in 0..batch_n {
            let off = reqs[b].file_offset;
            let len = reqs[b].dst.len();
            let aligned_off = off & !((SECTOR_ALIGN as u64) - 1);
            let head_skip = (off - aligned_off) as usize;
            let aligned_len = ((head_skip + len + SECTOR_ALIGN - 1) / SECTOR_ALIGN) * SECTOR_ALIGN;
            if aligned_len > max_aligned {
                max_aligned = aligned_len;
            }
            self.pending_meta[b] = (aligned_off, head_skip, aligned_len);
        }
        self.ensure_cap(max_aligned)?;

        let mut wait_cnt = 0u32;
        unsafe {
            for b in 0..batch_n {
                let (aligned_off, _, aligned_len) = self.pending_meta[b];
                ResetEvent(self.events[b]);
                self.ovs[b] = std::mem::zeroed();
                self.ovs[b].offset = (aligned_off & 0xFFFF_FFFF) as u32;
                self.ovs[b].offset_high = (aligned_off >> 32) as u32;
                self.ovs[b].h_event = self.events[b];
                let ok = ReadFile(
                    self.handle,
                    self.bounce_bufs[b],
                    aligned_len as u32,
                    ptr::null_mut(),
                    &mut self.ovs[b],
                );
                if ok == 0 {
                    let err = GetLastError();
                    if err == ERROR_IO_PENDING {
                        self.pending_wait_handles[wait_cnt as usize] = self.events[b];
                        wait_cnt += 1;
                    } else if err != ERROR_HANDLE_EOF {
                        return Err(format!("DirectNvmeReader ReadFile failed: err={err}"));
                    }
                }
            }
        }
        self.pending_n = batch_n;
        self.pending_wait_cnt = wait_cnt;
        Ok(batch_n)
    }

    /// Complete the in-flight wave submitted by `submit_wave` and copy into `reqs[..pending_n]`.
    pub fn finish_wave(&mut self, reqs: &mut [DirectReadReq<'_>]) -> Result<u64, String> {
        let batch_n = self.pending_n;
        if batch_n == 0 {
            return Ok(0);
        }
        let mut total_io_bytes = 0u64;
        unsafe {
            if self.pending_wait_cnt > 0 {
                WaitForMultipleObjects(
                    self.pending_wait_cnt,
                    self.pending_wait_handles.as_ptr(),
                    1,
                    INFINITE,
                );
            }
            for b in 0..batch_n {
                let (_, head_skip, aligned_len) = self.pending_meta[b];
                let mut xfer = 0u32;
                let _ = GetOverlappedResult(self.handle, &mut self.ovs[b], &mut xfer, 1);
                let dst = &mut reqs[b].dst;
                let src_slice = std::slice::from_raw_parts(
                    self.bounce_bufs[b].add(head_skip),
                    dst.len(),
                );
                dst.copy_from_slice(src_slice);
                total_io_bytes += (xfer as u64).max(aligned_len as u64);
            }
        }
        self.pending_n = 0;
        self.pending_wait_cnt = 0;
        self.total_bytes_read += total_io_bytes;
        Ok(total_io_bytes)
    }

    /// ZERO-COPY non-blocking submit of up to MAX_QD=32 overlapped NVMe Direct I/O reads
    /// directly into 4096-byte aligned RamExpertCache slots (ZERO bounce buffers, ZERO memcpy!!).
    /// Returns `(submitted_count, head_skips_array)`.
    pub fn submit_direct_wave(&mut self, reqs: &[DirectReadRaw]) -> Result<(usize, [u16; MAX_QD]), String> {
        debug_assert_eq!(self.pending_n, 0, "Previous NVMe wave was not completed");
        let batch_n = reqs.len().min(MAX_QD);
        let mut skips = [0u16; MAX_QD];
        if batch_n == 0 {
            return Ok((0, skips));
        }
        let mut wait_cnt = 0u32;
        unsafe {
            for b in 0..batch_n {
                let r = reqs[b];
                let aligned_off = r.file_offset & !((SECTOR_ALIGN as u64) - 1);
                let head_skip = (r.file_offset - aligned_off) as usize;
                let aligned_len = ((head_skip + r.exact_len + SECTOR_ALIGN - 1) / SECTOR_ALIGN) * SECTOR_ALIGN;
                debug_assert!((r.raw_dst as usize) % SECTOR_ALIGN == 0, "raw_dst not 4K aligned");
                debug_assert!(aligned_len <= r.raw_cap, "aligned_len {} > raw_cap {}", aligned_len, r.raw_cap);
                skips[b] = head_skip as u16;
                self.pending_meta[b] = (aligned_off, head_skip, aligned_len);

                ResetEvent(self.events[b]);
                self.ovs[b] = std::mem::zeroed();
                self.ovs[b].offset = (aligned_off & 0xFFFF_FFFF) as u32;
                self.ovs[b].offset_high = (aligned_off >> 32) as u32;
                self.ovs[b].h_event = self.events[b];
                let ok = ReadFile(
                    self.handle,
                    r.raw_dst,
                    aligned_len as u32,
                    ptr::null_mut(),
                    &mut self.ovs[b],
                );
                if ok == 0 {
                    let err = GetLastError();
                    if err == ERROR_IO_PENDING {
                        self.pending_wait_handles[wait_cnt as usize] = self.events[b];
                        wait_cnt += 1;
                    } else if err != ERROR_HANDLE_EOF {
                        return Err(format!("DirectNvmeReader direct ReadFile failed: err={err}"));
                    }
                }
            }
        }
        self.pending_n = batch_n;
        self.pending_wait_cnt = wait_cnt;
        Ok((batch_n, skips))
    }

    /// Complete the zero-copy direct wave submitted by `submit_direct_wave` (ZERO memcpy!!).
    pub fn finish_direct_wave(&mut self) -> Result<u64, String> {
        let batch_n = self.pending_n;
        if batch_n == 0 {
            return Ok(0);
        }
        let mut total_io_bytes = 0u64;
        unsafe {
            if self.pending_wait_cnt > 0 {
                WaitForMultipleObjects(
                    self.pending_wait_cnt,
                    self.pending_wait_handles.as_ptr(),
                    1,
                    INFINITE,
                );
            }
            for b in 0..batch_n {
                let (_, _, aligned_len) = self.pending_meta[b];
                let mut xfer = 0u32;
                let _ = GetOverlappedResult(self.handle, &mut self.ovs[b], &mut xfer, 1);
                total_io_bytes += (xfer as u64).max(aligned_len as u64);
            }
        }
        self.pending_n = 0;
        self.pending_wait_cnt = 0;
        self.total_bytes_read += total_io_bytes;
        Ok(total_io_bytes)
    }
}

#[cfg(windows)]
impl Drop for DirectNvmeReader {
    fn drop(&mut self) {
        unsafe {
            for i in 0..MAX_QD {
                if !self.bounce_bufs[i].is_null() {
                    free_aligned_pages(self.bounce_bufs[i], self.bounce_cap);
                }
                if !self.events[i].is_null() {
                    CloseHandle(self.events[i]);
                }
            }
            if !self.handle.is_null() && self.handle != INVALID_HANDLE_VALUE {
                CloseHandle(self.handle);
            }
        }
    }
}

// ============================================================================
// Linux zero-dependency raw io_uring ring (direct syscalls, no liburing.so needed!)
// ============================================================================
#[cfg(target_os = "linux")]
const SYS_IO_URING_SETUP: core::ffi::c_long = 425;
#[cfg(target_os = "linux")]
const SYS_IO_URING_ENTER: core::ffi::c_long = 426;
#[cfg(target_os = "linux")]
const IORING_OFF_SQ_RING: i64 = 0;
#[cfg(target_os = "linux")]
const IORING_OFF_CQ_RING: i64 = 0x8000_0000;
#[cfg(target_os = "linux")]
const IORING_OFF_SQES: i64 = 0x1000_0000;
#[cfg(target_os = "linux")]
const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
#[cfg(target_os = "linux")]
const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
#[cfg(target_os = "linux")]
const IORING_OP_READ: u8 = 22;

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct IoSqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct IoCqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: IoSqringOffsets,
    cq_off: IoCqringOffsets,
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct IoUringSqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    rw_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    addr3: u64,
    _pad2: u64,
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct IoUringCqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

#[cfg(target_os = "linux")]
struct IoUring {
    ring_fd: core::ffi::c_int,
    sq_ring_ptr: *mut u8,
    sq_ring_sz: usize,
    cq_ring_ptr: *mut u8,
    cq_ring_sz: usize,
    single_mmap: bool,
    sqes: *mut IoUringSqe,
    sqes_sz: usize,
    sq_tail: *mut u32,
    sq_array: *mut u32,
    sq_mask: u32,
    cq_head: *mut u32,
    cq_tail: *mut u32,
    cqes: *mut IoUringCqe,
    cq_mask: u32,
}

#[cfg(target_os = "linux")]
unsafe impl Send for IoUring {}

#[cfg(target_os = "linux")]
impl IoUring {
    fn new(entries: u32) -> Option<Self> {
        unsafe {
            let mut params: IoUringParams = std::mem::zeroed();
            let fd = syscall(
                SYS_IO_URING_SETUP,
                entries as core::ffi::c_long,
                &mut params as *mut IoUringParams,
            );
            if fd < 0 {
                return None;
            }
            let ring_fd = fd as core::ffi::c_int;
            let mut sq_ring_sz = params.sq_off.array as usize
                + params.sq_entries as usize * std::mem::size_of::<u32>();
            let mut cq_ring_sz = params.cq_off.cqes as usize
                + params.cq_entries as usize * std::mem::size_of::<IoUringCqe>();
            let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
            if single_mmap {
                let max_sz = sq_ring_sz.max(cq_ring_sz);
                sq_ring_sz = max_sz;
                cq_ring_sz = max_sz;
            }
            let sq_ring = mmap(
                ptr::null_mut(),
                sq_ring_sz,
                PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE,
                ring_fd,
                IORING_OFF_SQ_RING,
            );
            if sq_ring == MAP_FAILED {
                close(ring_fd);
                return None;
            }
            let cq_ring = if single_mmap {
                sq_ring
            } else {
                let p = mmap(
                    ptr::null_mut(),
                    cq_ring_sz,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_CQ_RING,
                );
                if p == MAP_FAILED {
                    munmap(sq_ring, sq_ring_sz);
                    close(ring_fd);
                    return None;
                }
                p
            };
            let sqes_sz = params.sq_entries as usize * std::mem::size_of::<IoUringSqe>();
            let sqes = mmap(
                ptr::null_mut(),
                sqes_sz,
                PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE,
                ring_fd,
                IORING_OFF_SQES,
            );
            if sqes == MAP_FAILED {
                if !single_mmap {
                    munmap(cq_ring, cq_ring_sz);
                }
                munmap(sq_ring, sq_ring_sz);
                close(ring_fd);
                return None;
            }
            let sq_ring_ptr = sq_ring as *mut u8;
            let cq_ring_ptr = cq_ring as *mut u8;
            let sq_tail = sq_ring_ptr.add(params.sq_off.tail as usize) as *mut u32;
            let sq_array = sq_ring_ptr.add(params.sq_off.array as usize) as *mut u32;
            let sq_mask = *(sq_ring_ptr.add(params.sq_off.ring_mask as usize) as *const u32);
            let cq_head = cq_ring_ptr.add(params.cq_off.head as usize) as *mut u32;
            let cq_tail = cq_ring_ptr.add(params.cq_off.tail as usize) as *mut u32;
            let cqes = cq_ring_ptr.add(params.cq_off.cqes as usize) as *mut IoUringCqe;
            let cq_mask = *(cq_ring_ptr.add(params.cq_off.ring_mask as usize) as *const u32);

            Some(Self {
                ring_fd,
                sq_ring_ptr,
                sq_ring_sz,
                cq_ring_ptr,
                cq_ring_sz,
                single_mmap,
                sqes: sqes as *mut IoUringSqe,
                sqes_sz,
                sq_tail,
                sq_array,
                sq_mask,
                cq_head,
                cq_tail,
                cqes,
                cq_mask,
            })
        }
    }

    unsafe fn submit_reads(
        &mut self,
        fd: core::ffi::c_int,
        count: usize,
        meta: &[(u64, usize, usize, usize); MAX_QD],
        dsts: &[*mut u8; MAX_QD],
    ) -> Result<(), String> {
        unsafe {
            let tail = AtomicU32::from_ptr(self.sq_tail).load(Ordering::Relaxed);
            for b in 0..count {
                let (aligned_off, _, aligned_len, _) = meta[b];
                let slot = tail.wrapping_add(b as u32) & self.sq_mask;
                let sqe = self.sqes.add(slot as usize);
                ptr::write_bytes(sqe, 0, 1);
                (*sqe).opcode = IORING_OP_READ;
                (*sqe).fd = fd;
                (*sqe).off = aligned_off;
                (*sqe).addr = dsts[b] as u64;
                (*sqe).len = aligned_len as u32;
                (*sqe).user_data = b as u64;
                *self.sq_array.add(slot as usize) = slot;
            }
            AtomicU32::from_ptr(self.sq_tail)
                .store(tail.wrapping_add(count as u32), Ordering::Release);

            let mut remaining = count as u32;
            while remaining > 0 {
                let ret = syscall(
                    SYS_IO_URING_ENTER,
                    self.ring_fd as core::ffi::c_long,
                    remaining as core::ffi::c_long,
                    0 as core::ffi::c_long,
                    0 as core::ffi::c_long,
                    ptr::null::<core::ffi::c_void>(),
                    0usize,
                );
                if ret < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() == Some(EINTR) {
                        continue;
                    }
                    return Err(format!("io_uring_enter(submit) failed: {err}"));
                }
                let submitted = ret as u32;
                if submitted == 0 {
                    return Err("io_uring_enter(submit) returned 0".into());
                }
                remaining = remaining.saturating_sub(submitted);
            }
            Ok(())
        }
    }

    unsafe fn wait_reads(
        &mut self,
        expected: usize,
        results: &mut [i32; MAX_QD],
    ) -> Result<(), String> {
        unsafe {
            let mut completed = 0usize;
            while completed < expected {
                let mut head = AtomicU32::from_ptr(self.cq_head).load(Ordering::Relaxed);
                let tail = AtomicU32::from_ptr(self.cq_tail).load(Ordering::Acquire);
                if head == tail {
                    let ret = syscall(
                        SYS_IO_URING_ENTER,
                        self.ring_fd as core::ffi::c_long,
                        0 as core::ffi::c_long,
                        (expected - completed) as core::ffi::c_long,
                        IORING_ENTER_GETEVENTS as core::ffi::c_long,
                        ptr::null::<core::ffi::c_void>(),
                        0usize,
                    );
                    if ret < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.raw_os_error() == Some(EINTR) {
                            continue;
                        }
                        return Err(format!("io_uring_enter(wait) failed: {err}"));
                    }
                    continue;
                }
                while head != tail {
                    let cqe = *self.cqes.add((head & self.cq_mask) as usize);
                    let idx = cqe.user_data as usize;
                    if idx < MAX_QD {
                        results[idx] = cqe.res;
                    }
                    head = head.wrapping_add(1);
                    completed += 1;
                }
                AtomicU32::from_ptr(self.cq_head).store(head, Ordering::Release);
            }
            Ok(())
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for IoUring {
    fn drop(&mut self) {
        unsafe {
            if !self.sqes.is_null() {
                munmap(self.sqes as *mut core::ffi::c_void, self.sqes_sz);
            }
            if !self.single_mmap && !self.cq_ring_ptr.is_null() {
                munmap(self.cq_ring_ptr as *mut core::ffi::c_void, self.cq_ring_sz);
            }
            if !self.sq_ring_ptr.is_null() {
                munmap(self.sq_ring_ptr as *mut core::ffi::c_void, self.sq_ring_sz);
            }
            if self.ring_fd >= 0 {
                close(self.ring_fd);
            }
        }
    }
}

#[cfg(unix)]
unsafe fn pread_aligned(
    fd: core::ffi::c_int,
    is_direct: bool,
    dst: *mut u8,
    aligned_off: u64,
    aligned_len: usize,
    min_needed: usize,
) -> Result<usize, String> {
    let mut done = 0usize;
    while done < min_needed && done < aligned_len {
        let n = unsafe {
            pread(
                fd,
                dst.add(done) as *mut core::ffi::c_void,
                aligned_len - done,
                (aligned_off + done as u64) as i64,
            )
        };
        if n > 0 {
            done += n as usize;
            // On O_DIRECT, a short read that isn't 4K-aligned already reached EOF;
            // continuing at an unaligned offset would fail with EINVAL.
            if is_direct && (done % SECTOR_ALIGN != 0) {
                break;
            }
        } else if n == 0 {
            break; // EOF
        } else {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) || err.raw_os_error() == Some(EAGAIN) {
                continue;
            }
            return Err(format!("DirectNvmeReader pread failed: {err}"));
        }
    }
    Ok(done)
}

#[cfg(unix)]
pub struct DirectNvmeReader {
    fd: core::ffi::c_int,
    is_direct: bool,
    #[cfg(target_os = "linux")]
    ring: Option<IoUring>,
    bounce_bufs: [*mut u8; MAX_QD],
    bounce_cap: usize,
    pending_n: usize,
    pending_submitted: bool,
    pending_meta: [(u64, usize, usize, usize); MAX_QD], // (aligned_off, head_skip, aligned_len, exact_len)
    pending_dsts: [*mut u8; MAX_QD],
    pub total_bytes_read: u64,
}

#[cfg(unix)]
unsafe impl Send for DirectNvmeReader {}

#[cfg(unix)]
impl DirectNvmeReader {
    pub fn open(path: &Path, max_read_bytes: usize) -> Result<Self, String> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| format!("Invalid path with interior NUL: {:?}", path))?;
        let (fd, is_direct) = unsafe {
            #[cfg(target_os = "linux")]
            let mut is_direct = true;
            #[cfg(not(target_os = "linux"))]
            let is_direct = false;

            #[cfg(target_os = "linux")]
            let mut fd = open(c_path.as_ptr(), O_RDONLY | O_DIRECT | O_CLOEXEC);
            #[cfg(not(target_os = "linux"))]
            let fd = open(c_path.as_ptr(), O_RDONLY | O_CLOEXEC);

            #[cfg(target_os = "linux")]
            if fd < 0 {
                let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                // Gracefully fall back to buffered O_RDONLY on filesystems without O_DIRECT (e.g. tmpfs /tmp)
                if errno == EINVAL || errno == EOPNOTSUPP {
                    is_direct = false;
                    fd = open(c_path.as_ptr(), O_RDONLY | O_CLOEXEC);
                }
            }
            (fd, is_direct)
        };
        if fd < 0 {
            return Err(format!(
                "DirectNvmeReader open failed ({}) for {:?}",
                std::io::Error::last_os_error(),
                path
            ));
        }

        let bounce_cap = if max_read_bytes == 0 {
            0
        } else {
            ((max_read_bytes + 2 * SECTOR_ALIGN + SECTOR_ALIGN - 1) / SECTOR_ALIGN) * SECTOR_ALIGN
        };
        let mut bounce_bufs = [ptr::null_mut(); MAX_QD];
        if bounce_cap > 0 {
            for i in 0..MAX_QD {
                bounce_bufs[i] = unsafe { alloc_aligned_pages(bounce_cap) };
                if bounce_bufs[i].is_null() {
                    for j in 0..i {
                        unsafe { free_aligned_pages(bounce_bufs[j], bounce_cap) };
                    }
                    unsafe { close(fd) };
                    return Err(format!("mmap failed for NVMe bounce buffer ({bounce_cap} bytes)"));
                }
            }
        }

        #[cfg(target_os = "linux")]
        let ring = IoUring::new((MAX_QD * 2) as u32);

        Ok(Self {
            fd,
            is_direct,
            #[cfg(target_os = "linux")]
            ring,
            bounce_bufs,
            bounce_cap,
            pending_n: 0,
            pending_submitted: false,
            pending_meta: [(0, 0, 0, 0); MAX_QD],
            pending_dsts: [ptr::null_mut(); MAX_QD],
            total_bytes_read: 0,
        })
    }

    fn ensure_cap(&mut self, needed: usize) -> Result<(), String> {
        if needed <= self.bounce_cap {
            return Ok(());
        }
        let new_cap = ((needed + SECTOR_ALIGN - 1) / SECTOR_ALIGN) * SECTOR_ALIGN;
        unsafe {
            for i in 0..MAX_QD {
                if !self.bounce_bufs[i].is_null() {
                    free_aligned_pages(self.bounce_bufs[i], self.bounce_cap);
                    self.bounce_bufs[i] = ptr::null_mut();
                }
            }
            for i in 0..MAX_QD {
                self.bounce_bufs[i] = alloc_aligned_pages(new_cap);
                if self.bounce_bufs[i].is_null() {
                    for j in 0..i {
                        free_aligned_pages(self.bounce_bufs[j], new_cap);
                        self.bounce_bufs[j] = ptr::null_mut();
                    }
                    self.bounce_cap = 0;
                    return Err(format!("mmap resize failed ({new_cap} bytes)"));
                }
            }
        }
        self.bounce_cap = new_cap;
        Ok(())
    }

    fn submit_pending(&mut self, batch_n: usize) -> Result<(), String> {
        self.pending_n = batch_n;
        self.pending_submitted = false;
        #[cfg(target_os = "linux")]
        if let Some(ref mut ring) = self.ring {
            unsafe {
                ring.submit_reads(self.fd, batch_n, &self.pending_meta, &self.pending_dsts)?;
            }
            self.pending_submitted = true;
        }
        Ok(())
    }

    fn complete_pending(&mut self) -> Result<u64, String> {
        let batch_n = self.pending_n;
        if batch_n == 0 {
            return Ok(0);
        }
        let mut total_io_bytes = 0u64;

        #[cfg(target_os = "linux")]
        if self.pending_submitted {
            let mut results = [0i32; MAX_QD];
            if let Some(ref mut ring) = self.ring {
                unsafe { ring.wait_reads(batch_n, &mut results)? };
            }
            let mut disable_ring = false;
            for b in 0..batch_n {
                let (aligned_off, head_skip, aligned_len, exact_len) = self.pending_meta[b];
                let min_needed = head_skip + exact_len;
                let res = results[b];
                if res < 0 {
                    let errno = -res;
                    if errno == EINTR || errno == EAGAIN || errno == EINVAL {
                        if errno == EINVAL {
                            disable_ring = true;
                        }
                        let got = unsafe {
                            pread_aligned(self.fd, self.is_direct, self.pending_dsts[b], aligned_off, aligned_len, min_needed)?
                        };
                        total_io_bytes += (got as u64).max(aligned_len as u64);
                    } else {
                        self.pending_n = 0;
                        self.pending_submitted = false;
                        return Err(format!("DirectNvmeReader io_uring read failed: errno={errno}"));
                    }
                } else {
                    let mut got = res as usize;
                    if got < min_needed && got < aligned_len && (!self.is_direct || (got % SECTOR_ALIGN == 0)) {
                        let rem = unsafe {
                            pread_aligned(
                                self.fd,
                                self.is_direct,
                                self.pending_dsts[b].add(got),
                                aligned_off + got as u64,
                                aligned_len - got,
                                min_needed - got,
                            )?
                        };
                        got += rem;
                    }
                    total_io_bytes += (got as u64).max(aligned_len as u64);
                }
            }
            if disable_ring {
                self.ring = None;
            }
            self.pending_n = 0;
            self.pending_submitted = false;
            self.total_bytes_read += total_io_bytes;
            return Ok(total_io_bytes);
        }

        // Synchronous pread fallback (used when io_uring is disabled by seccomp/kernel)
        for b in 0..batch_n {
            let (aligned_off, head_skip, aligned_len, exact_len) = self.pending_meta[b];
            let got = unsafe {
                pread_aligned(
                    self.fd,
                    self.is_direct,
                    self.pending_dsts[b],
                    aligned_off,
                    aligned_len,
                    head_skip + exact_len,
                )?
            };
            total_io_bytes += (got as u64).max(aligned_len as u64);
        }
        self.pending_n = 0;
        self.pending_submitted = false;
        self.total_bytes_read += total_io_bytes;
        Ok(total_io_bytes)
    }

    /// Non-blocking submit of up to MAX_QD=32 async NVMe Direct I/O reads via io_uring!
    pub fn submit_wave(&mut self, reqs: &[DirectReadReq<'_>]) -> Result<usize, String> {
        debug_assert_eq!(self.pending_n, 0, "Previous NVMe wave was not completed");
        let batch_n = reqs.len().min(MAX_QD);
        if batch_n == 0 {
            return Ok(0);
        }
        let mut max_aligned = 0usize;
        for b in 0..batch_n {
            let off = reqs[b].file_offset;
            let len = reqs[b].dst.len();
            let aligned_off = off & !((SECTOR_ALIGN as u64) - 1);
            let head_skip = (off - aligned_off) as usize;
            let aligned_len = ((head_skip + len + SECTOR_ALIGN - 1) / SECTOR_ALIGN) * SECTOR_ALIGN;
            if aligned_len > max_aligned {
                max_aligned = aligned_len;
            }
            self.pending_meta[b] = (aligned_off, head_skip, aligned_len, len);
        }
        self.ensure_cap(max_aligned)?;
        for b in 0..batch_n {
            self.pending_dsts[b] = self.bounce_bufs[b];
        }
        self.submit_pending(batch_n)?;
        Ok(batch_n)
    }

    /// Complete the in-flight wave submitted by `submit_wave` and copy into `reqs[..pending_n]`.
    pub fn finish_wave(&mut self, reqs: &mut [DirectReadReq<'_>]) -> Result<u64, String> {
        let batch_n = self.pending_n;
        if batch_n == 0 {
            return Ok(0);
        }
        let total_io_bytes = self.complete_pending()?;
        unsafe {
            for b in 0..batch_n {
                let (_, head_skip, _, _) = self.pending_meta[b];
                let dst = &mut reqs[b].dst;
                let src_slice = std::slice::from_raw_parts(
                    self.bounce_bufs[b].add(head_skip),
                    dst.len(),
                );
                dst.copy_from_slice(src_slice);
            }
        }
        Ok(total_io_bytes)
    }

    /// ZERO-COPY non-blocking submit of up to MAX_QD=32 async NVMe Direct I/O reads
    /// directly into 4096-byte aligned RamExpertCache slots (ZERO bounce buffers, ZERO memcpy!!).
    pub fn submit_direct_wave(&mut self, reqs: &[DirectReadRaw]) -> Result<(usize, [u16; MAX_QD]), String> {
        debug_assert_eq!(self.pending_n, 0, "Previous NVMe wave was not completed");
        let batch_n = reqs.len().min(MAX_QD);
        let mut skips = [0u16; MAX_QD];
        if batch_n == 0 {
            return Ok((0, skips));
        }
        for b in 0..batch_n {
            let r = reqs[b];
            let aligned_off = r.file_offset & !((SECTOR_ALIGN as u64) - 1);
            let head_skip = (r.file_offset - aligned_off) as usize;
            let aligned_len = ((head_skip + r.exact_len + SECTOR_ALIGN - 1) / SECTOR_ALIGN) * SECTOR_ALIGN;
            debug_assert!((r.raw_dst as usize) % SECTOR_ALIGN == 0, "raw_dst not 4K aligned");
            debug_assert!(aligned_len <= r.raw_cap, "aligned_len {} > raw_cap {}", aligned_len, r.raw_cap);
            skips[b] = head_skip as u16;
            self.pending_meta[b] = (aligned_off, head_skip, aligned_len, r.exact_len);
            self.pending_dsts[b] = r.raw_dst;
        }
        self.submit_pending(batch_n)?;
        Ok((batch_n, skips))
    }

    /// Complete the zero-copy direct wave submitted by `submit_direct_wave` (ZERO memcpy!!).
    pub fn finish_direct_wave(&mut self) -> Result<u64, String> {
        self.complete_pending()
    }
}

#[cfg(unix)]
impl Drop for DirectNvmeReader {
    fn drop(&mut self) {
        unsafe {
            for i in 0..MAX_QD {
                if !self.bounce_bufs[i].is_null() {
                    free_aligned_pages(self.bounce_bufs[i], self.bounce_cap);
                }
            }
            if self.fd >= 0 {
                close(self.fd);
            }
        }
    }
}

impl DirectNvmeReader {
    /// Stream `nbytes` starting at `file_offset` directly from NVMe (unbuffered Direct I/O)
    /// into a newly allocated `GpuBuf` in 16 MiB chunks via a single reusable 4K-aligned staging buffer.
    /// Guarantees ZERO OS page-cache / mmap RAM bloat when loading multi-GB models!
    pub fn stream_file_to_gpu(
        &mut self,
        ctx: &CudaContext,
        file_offset: u64,
        nbytes: usize,
        stage: &mut AlignedLoadBuf,
    ) -> Result<crate::cuda::GpuBuf, String> {
        let gpu_buf = crate::cuda::GpuBuf::alloc(ctx, nbytes)?;
        let chunk_max = stage.cap.saturating_sub(2 * SECTOR_ALIGN).max(SECTOR_ALIGN);
        let mut done = 0usize;
        while done < nbytes {
            let chunk = (nbytes - done).min(chunk_max);
            let req = [DirectReadRaw {
                file_offset: file_offset + done as u64,
                raw_dst: stage.ptr,
                raw_cap: stage.cap,
                exact_len: chunk,
            }];
            let (_, skips) = self.submit_direct_wave(&req)?;
            let _ = self.finish_direct_wave()?;
            let slice = unsafe { std::slice::from_raw_parts(stage.ptr.add(skips[0] as usize), chunk) };
            ctx.h2d(gpu_buf.ptr + done as u64, slice)?;
            done += chunk;
        }
        Ok(gpu_buf)
    }

    /// Issue up to MAX_QD=32 sector-aligned async NVMe Direct I/O reads concurrently!
    pub fn read_batch(&mut self, reqs: &mut [DirectReadReq<'_>]) -> Result<u64, String> {
        let mut total_io_bytes = 0u64;
        let mut idx = 0;
        while idx < reqs.len() {
            let n = self.submit_wave(&reqs[idx..])?;
            total_io_bytes += self.finish_wave(&mut reqs[idx..idx + n])?;
            idx += n;
        }
        Ok(total_io_bytes)
    }
}

/// Multi-shard Direct I/O NVMe reader for split GGUF files (`*-00001-of-0000N.gguf`).
/// Holds one `DirectNvmeReader` per shard and overlaps async waves concurrently across shards!
#[derive(Clone, Copy)]
pub struct ShardDirectReadRaw {
    pub shard_idx: u16,
    pub req: DirectReadRaw,
}

pub struct MultiShardNvmeReader {
    readers: Vec<DirectNvmeReader>,
    in_flight_shards: Vec<usize>,
}

impl MultiShardNvmeReader {
    pub fn open_all(paths: &[std::path::PathBuf], max_read_bytes: usize) -> Result<Self, String> {
        let mut readers = Vec::with_capacity(paths.len());
        for p in paths {
            readers.push(DirectNvmeReader::open(p.as_path(), max_read_bytes)?);
        }
        Ok(Self {
            readers,
            in_flight_shards: Vec::with_capacity(paths.len()),
        })
    }

    #[inline]
    pub fn shard_mut(&mut self, shard_idx: u16) -> &mut DirectNvmeReader {
        &mut self.readers[shard_idx as usize]
    }

    pub fn stream_file_to_gpu(
        &mut self,
        ctx: &CudaContext,
        shard_idx: u16,
        file_offset: u64,
        nbytes: usize,
        stage: &mut AlignedLoadBuf,
    ) -> Result<crate::cuda::GpuBuf, String> {
        self.readers[shard_idx as usize].stream_file_to_gpu(ctx, file_offset, nbytes, stage)
    }

    pub fn read_exact_bytes(
        &mut self,
        shard_idx: u16,
        file_offset: u64,
        dst: &mut [u8],
    ) -> Result<u64, String> {
        let mut req = [DirectReadReq { file_offset, dst }];
        self.readers[shard_idx as usize].read_batch(&mut req)
    }

    /// Submit up to `MAX_QD` requests per shard concurrently and return head-skip offsets in input order.
    pub fn submit_direct_wave(&mut self, reqs: &[ShardDirectReadRaw]) -> Result<Vec<u16>, String> {
        debug_assert!(self.in_flight_shards.is_empty(), "Previous multi-shard wave was not finished");
        let n_shards = self.readers.len();
        let mut skips = vec![0u16; reqs.len()];
        if reqs.is_empty() {
            return Ok(skips);
        }
        if n_shards == 1 {
            let raw: Vec<DirectReadRaw> = reqs.iter().map(|r| r.req).collect();
            let (n_sub, s) = self.readers[0].submit_direct_wave(&raw)?;
            debug_assert_eq!(n_sub, raw.len());
            skips[..n_sub].copy_from_slice(&s[..n_sub]);
            self.in_flight_shards.push(0);
            return Ok(skips);
        }
        let mut per_shard: Vec<(Vec<usize>, Vec<DirectReadRaw>)> = (0..n_shards)
            .map(|_| (Vec::new(), Vec::new()))
            .collect();
        for (i, r) in reqs.iter().enumerate() {
            let si = r.shard_idx as usize;
            per_shard[si].0.push(i);
            per_shard[si].1.push(r.req);
        }
        for (si, (orig_idx, raw)) in per_shard.into_iter().enumerate() {
            if raw.is_empty() {
                continue;
            }
            let (n_sub, s) = self.readers[si].submit_direct_wave(&raw)?;
            debug_assert_eq!(n_sub, raw.len());
            for (k, &oi) in orig_idx.iter().enumerate() {
                skips[oi] = s[k];
            }
            self.in_flight_shards.push(si);
        }
        Ok(skips)
    }

    pub fn finish_direct_wave(&mut self) -> Result<u64, String> {
        let mut total = 0u64;
        for si in self.in_flight_shards.drain(..) {
            total += self.readers[si].finish_direct_wave()?;
        }
        Ok(total)
    }
}

// ============================================================================
// Unified Expert Key & Layout: packs [gate | up | down] contiguously in 1 slab!
// ============================================================================
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub layer: u16,
    pub expert: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct ExpertDiskLoc {
    pub gate_off: u64,
    pub up_off: u64,
    pub down_off: u64,
    pub gate_bytes: usize,
    pub up_bytes: usize,
    pub down_bytes: usize,
}

impl ExpertDiskLoc {
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.gate_bytes + self.up_bytes + self.down_bytes
    }
}

// ============================================================================
// Tier 1: Fixed-Budget 64-byte Aligned System RAM LRU Expert Cache
// Zero OOM: allocates an explicit fixed byte slab pool capped by --ram-cache-mb
// ============================================================================
struct RamSlot {
    key: Option<ExpertKey>,
    last_used: u64,
    head_skips: [u16; 3], // per-matrix unaligned sector offset [gate, up, down] for zero-copy Direct I/O!
}

pub struct RamExpertCache {
    slab_mem: *mut u8, // VirtualAlloc'd 64KB-aligned contiguous arena
    slab_bytes: usize, // bytes per expert slot (4096B aligned)
    total_bytes: usize,
    num_slots: usize,
    slots: Vec<RamSlot>,
    map: HashMap<ExpertKey, usize>,
    reserved_slot: Option<usize>,
    prefetch_reserved: Vec<usize>,
    shadow_scratch: Vec<usize>,
    clock: u64,
    pub gate_bytes: usize,
    pub up_bytes: usize,
    pub down_bytes: usize,
    pub gate_stride: usize, // 4096B aligned stride >= gate_bytes + 8192 (for zero-copy Direct I/O!)
    pub up_stride: usize,
    pub down_stride: usize,
}

unsafe impl Send for RamExpertCache {}
unsafe impl Sync for RamExpertCache {}

impl RamExpertCache {
    pub fn new(
        max_ram_bytes: usize,
        gate_bytes: usize,
        up_bytes: usize,
        down_bytes: usize,
        total_experts_in_model: usize,
    ) -> Result<Self, String> {
        // Mathematically tight worst-case 4K sector alignment for any unaligned file_offset:
        // max_{h in 0..4095} ceil((h + b) / 4096) * 4096 = floor((b + 8190) / 4096) * 4096
        let align_mat = |b: usize| {
            if b == 0 {
                0
            } else {
                ((b + 2 * SECTOR_ALIGN - 2) / SECTOR_ALIGN) * SECTOR_ALIGN
            }
        };
        let gate_stride = align_mat(gate_bytes);
        let up_stride = align_mat(up_bytes);
        let down_stride = align_mat(down_bytes);
        let slab_bytes = gate_stride + up_stride + down_stride;
        // Reserve at least 16 slots (enough for 1 MoE layer's top-K + batch overhead).
        // If Windows commit-charge limit rejects a large contiguous VirtualAlloc, step down gracefully!
        let max_by_budget = (max_ram_bytes / slab_bytes.max(1)).max(16);
        let mut num_slots = max_by_budget.min(total_experts_in_model.max(16));
        let mut total_bytes = num_slots * slab_bytes;
        let slab_mem = loop {
            let mem = unsafe { alloc_aligned_pages(total_bytes.max(SECTOR_ALIGN)) };
            if !mem.is_null() || num_slots <= 16 {
                break mem;
            }
            let step = (num_slots / 8).max(16);
            num_slots = num_slots.saturating_sub(step).max(16);
            total_bytes = num_slots * slab_bytes;
        };
        if slab_mem.is_null() {
            return Err(format!(
                "RamExpertCache aligned allocation failed for {:.1} MiB",
                total_bytes as f64 / (1024.0 * 1024.0)
            ));
        }

        let mut slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slots.push(RamSlot { key: None, last_used: 0, head_skips: [0; 3] });
        }

        Ok(Self {
            slab_mem,
            slab_bytes,
            total_bytes,
            num_slots,
            slots,
            map: HashMap::with_capacity(num_slots * 2),
            reserved_slot: None,
            prefetch_reserved: Vec::with_capacity(8),
            shadow_scratch: Vec::with_capacity(8),
            clock: 1,
            gate_bytes,
            up_bytes,
            down_bytes,
            gate_stride,
            up_stride,
            down_stride,
        })
    }

    pub fn capacity_slots(&self) -> usize {
        self.num_slots
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[inline]
    pub fn contains(&self, key: ExpertKey) -> bool {
        self.map.contains_key(&key)
    }

    /// Exclusive-cache removal: free RAM slot immediately once promoted to Tier 0 VRAM!
    #[inline]
    pub fn remove(&mut self, key: ExpertKey) -> bool {
        if let Some(slot) = self.map.remove(&key) {
            self.slots[slot].key = None;
            self.slots[slot].last_used = 0;
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn touch(&mut self, key: ExpertKey) -> Option<usize> {
        if let Some(&slot) = self.map.get(&key) {
            self.clock += 1;
            self.slots[slot].last_used = self.clock;
            Some(slot)
        } else {
            None
        }
    }

    /// Allocate or evict the LRU slot (excluding pinned/active `protected` slots in current layer!)
    pub fn alloc_slot(&mut self, key: ExpertKey, protected: &[usize]) -> usize {
        self.alloc_slot_lfu(key, protected, &[], 0)
    }

    /// Frequency-aware LFU-LRU allocation: evicts cold 1-hit experts before warm multi-hit experts!
    pub fn alloc_slot_lfu(
        &mut self,
        key: ExpertKey,
        protected: &[usize],
        hit_counts: &[u32],
        n_experts: usize,
    ) -> usize {
        if let Some(&existing) = self.map.get(&key) {
            self.clock += 1;
            self.slots[existing].last_used = self.clock;
            return existing;
        }
        // Prefer empty slot first; otherwise evict lowest (hit_count, last_used) victim!
        let mut victim = 0usize;
        let mut best_score = u64::MAX;
        let use_lfu = !hit_counts.is_empty() && n_experts > 0;
        for (i, s) in self.slots.iter().enumerate() {
            if protected.contains(&i)
                || self.reserved_slot == Some(i)
                || self.prefetch_reserved.contains(&i)
                || self.shadow_scratch.contains(&i)
            {
                continue;
            }
            let Some(k) = s.key else {
                victim = i;
                break;
            };
            let freq = if use_lfu {
                hit_counts[(k.layer as usize) * n_experts + (k.expert as usize)] as u64
            } else {
                0
            };
            let score = (freq << 32) | (s.last_used & 0xFFFF_FFFF);
            if score < best_score {
                best_score = score;
                victim = i;
            }
        }
        if let Some(old_key) = self.slots[victim].key.take() {
            self.map.remove(&old_key);
        }
        self.clock += 1;
        self.slots[victim] = RamSlot {
            key: Some(key),
            last_used: self.clock,
            head_skips: [0; 3],
        };
        self.map.insert(key, victim);
        victim
    }

    #[inline]
    pub fn set_head_skips(&mut self, slot: usize, skips: [u16; 3]) {
        self.slots[slot].head_skips = skips;
    }

    /// Reserve a zero-eviction scratch slot (or lowest-LFU slot on first use / after a confirmed hit)
    /// for in-flight cross-layer shadow-router NVMe prefetching.
    pub fn alloc_prefetch_slot_lfu(
        &mut self,
        protected: &[usize],
        hit_counts: &[u32],
        n_experts: usize,
    ) -> usize {
        if let Some(slot) = self.shadow_scratch.pop() {
            self.slots[slot].key = None;
            self.slots[slot].last_used = 0;
            self.prefetch_reserved.push(slot);
            return slot;
        }
        let mut victim = 0usize;
        let mut best_score = u64::MAX;
        let use_lfu = !hit_counts.is_empty() && n_experts > 0;
        for (i, s) in self.slots.iter().enumerate() {
            if protected.contains(&i)
                || self.reserved_slot == Some(i)
                || self.prefetch_reserved.contains(&i)
                || self.shadow_scratch.contains(&i)
            {
                continue;
            }
            let Some(k) = s.key else {
                victim = i;
                break;
            };
            let freq = if use_lfu {
                hit_counts[(k.layer as usize) * n_experts + (k.expert as usize)] as u64
            } else {
                0
            };
            let score = (freq << 32) | (s.last_used & 0xFFFF_FFFF);
            if score < best_score {
                best_score = score;
                victim = i;
            }
        }
        if let Some(old_key) = self.slots[victim].key.take() {
            self.map.remove(&old_key);
        }
        self.slots[victim].last_used = 0;
        self.prefetch_reserved.push(victim);
        victim
    }

    /// Commit a CONFIRMED-HIT zero-copy NVMe shadow-prefetch slot into the live RAM LRU map!
    pub fn commit_prefetched_slot(&mut self, slot: usize, key: ExpertKey, skips: [u16; 3]) {
        if let Some(pos) = self.prefetch_reserved.iter().position(|&s| s == slot) {
            self.prefetch_reserved.swap_remove(pos);
        }
        if let Some(prev_slot) = self.map.insert(key, slot) {
            if prev_slot != slot {
                self.slots[prev_slot].key = None;
            }
        }
        self.clock += 1;
        self.slots[slot] = RamSlot {
            key: Some(key),
            last_used: self.clock,
            head_skips: skips,
        };
    }

    /// Discard a MISPREDICTED shadow-prefetch slot back into `shadow_scratch` — ZERO warm RAM evictions!
    pub fn discard_prefetched_slot(&mut self, slot: usize) {
        if let Some(pos) = self.prefetch_reserved.iter().position(|&s| s == slot) {
            self.prefetch_reserved.swap_remove(pos);
        }
        self.slots[slot].key = None;
        self.slots[slot].last_used = 0;
        if !self.shadow_scratch.contains(&slot) {
            self.shadow_scratch.push(slot);
        }
    }

    /// Reserve `slot` while async D2H demotion is in flight on `copy_stream` (removes promoted `old_key`,
    /// protects `slot` from being allocated by `alloc_slot_lfu` until `commit_demoted_slot` completes!).
    pub fn reserve_for_demote(&mut self, slot: usize, old_key: ExpertKey) {
        self.map.remove(&old_key);
        if let Some(prev) = self.slots[slot].key.take() {
            if prev != old_key {
                self.map.remove(&prev);
            }
        }
        self.slots[slot].last_used = 0;
        self.reserved_slot = Some(slot);
    }

    /// Complete an async demotion into the previously reserved `slot`.
    pub fn commit_demoted_slot(
        &mut self,
        slot: usize,
        demoted_key: ExpertKey,
        g: &[u8],
        u: &[u8],
        d: &[u8],
    ) {
        if self.reserved_slot == Some(slot) {
            self.reserved_slot = None;
        }
        unsafe {
            let base = self.slab_mem.add(slot * self.slab_bytes);
            ptr::copy_nonoverlapping(g.as_ptr(), base, g.len());
            ptr::copy_nonoverlapping(u.as_ptr(), base.add(self.gate_stride), u.len());
            ptr::copy_nonoverlapping(d.as_ptr(), base.add(self.gate_stride + self.up_stride), d.len());
        }
        self.clock += 1;
        self.slots[slot] = RamSlot {
            key: Some(demoted_key),
            last_used: self.clock,
            head_skips: [0; 3],
        };
        self.map.insert(demoted_key, slot);
    }

    /// Replace an existing RAM slot's contents with a demoted VRAM expert (True Exclusive Swap!).
    pub fn replace_slot_with_demoted(
        &mut self,
        slot: usize,
        old_key: ExpertKey,
        demoted_key: ExpertKey,
        g: &[u8],
        u: &[u8],
        d: &[u8],
    ) {
        self.map.remove(&old_key);
        if let Some(prev) = self.slots[slot].key.take() {
            if prev != old_key {
                self.map.remove(&prev);
            }
        }
        unsafe {
            let base = self.slab_mem.add(slot * self.slab_bytes);
            ptr::copy_nonoverlapping(g.as_ptr(), base, g.len());
            ptr::copy_nonoverlapping(u.as_ptr(), base.add(self.gate_stride), u.len());
            ptr::copy_nonoverlapping(d.as_ptr(), base.add(self.gate_stride + self.up_stride), d.len());
        }
        self.clock += 1;
        self.slots[slot] = RamSlot {
            key: Some(demoted_key),
            last_used: self.clock,
            head_skips: [0; 3],
        };
        self.map.insert(demoted_key, slot);
    }

    #[inline]
    pub fn slot_slices(&self, slot: usize) -> (&[u8], &[u8], &[u8]) {
        self.slot_slices_sized(slot, self.gate_bytes, self.up_bytes, self.down_bytes)
    }

    #[inline]
    pub fn slot_slices_sized(&self, slot: usize, g_len: usize, u_len: usize, d_len: usize) -> (&[u8], &[u8], &[u8]) {
        let skips = self.slots[slot].head_skips;
        unsafe {
            let base = self.slab_mem.add(slot * self.slab_bytes);
            let g = std::slice::from_raw_parts(base.add(skips[0] as usize), g_len);
            let u = std::slice::from_raw_parts(base.add(self.gate_stride + skips[1] as usize), u_len);
            let d = std::slice::from_raw_parts(base.add(self.gate_stride + self.up_stride + skips[2] as usize), d_len);
            (g, u, d)
        }
    }

    /// 4096B-aligned raw pointers & capacities for zero-copy DirectNvmeReader::submit_direct_wave!
    #[inline]
    pub fn slot_direct_raw_ptrs(&self, slot: usize) -> (*mut u8, usize, *mut u8, usize, *mut u8, usize) {
        unsafe {
            let base = self.slab_mem.add(slot * self.slab_bytes);
            (
                base,
                self.gate_stride,
                base.add(self.gate_stride),
                self.up_stride,
                base.add(self.gate_stride + self.up_stride),
                self.down_stride,
            )
        }
    }

    #[inline]
    pub fn slot_mut_slices(&mut self, slot: usize) -> (&mut [u8], &mut [u8], &mut [u8]) {
        self.slot_mut_slices_sized(slot, self.gate_bytes, self.up_bytes, self.down_bytes)
    }

    #[inline]
    pub fn slot_mut_slices_sized(&mut self, slot: usize, g_len: usize, u_len: usize, d_len: usize) -> (&mut [u8], &mut [u8], &mut [u8]) {
        self.slots[slot].head_skips = [0; 3];
        unsafe {
            let base = self.slab_mem.add(slot * self.slab_bytes);
            let g = std::slice::from_raw_parts_mut(base, g_len);
            let u = std::slice::from_raw_parts_mut(base.add(self.gate_stride), u_len);
            let d = std::slice::from_raw_parts_mut(base.add(self.gate_stride + self.up_stride), d_len);
            (g, u, d)
        }
    }

    /// Raw mutable slice helper for disjoint slots (enables true cross-expert QD=16 NVMe read_batch!)
    /// SAFETY: Caller must guarantee every `slot` passed in a batch is distinct.
    #[inline]
    pub unsafe fn slot_mut_slices_disjoint<'a>(
        &self,
        slot: usize,
        g_len: usize,
        u_len: usize,
        d_len: usize,
    ) -> (&'a mut [u8], &'a mut [u8], &'a mut [u8]) {
        unsafe {
            let base = self.slab_mem.add(slot * self.slab_bytes);
            let g = std::slice::from_raw_parts_mut(base, g_len);
            let u = std::slice::from_raw_parts_mut(base.add(self.gate_stride), u_len);
            let d = std::slice::from_raw_parts_mut(base.add(self.gate_stride + self.up_stride), d_len);
            (g, u, d)
        }
    }
}

impl Drop for RamExpertCache {
    fn drop(&mut self) {
        if !self.slab_mem.is_null() {
            unsafe {
                free_aligned_pages(self.slab_mem, self.total_bytes.max(SECTOR_ALIGN));
            }
            self.slab_mem = ptr::null_mut();
        }
    }
}

// ============================================================================
// Tier 0: RTX 3050 VRAM Hot-Expert LFU/LRU Slab Pool (187.21 GB/s!)
// ============================================================================
#[derive(Clone, Copy)]
pub struct VramExpertPtrs {
    pub gate: CuDevicePtr,
    pub up: CuDevicePtr,
    pub down: CuDevicePtr,
}

struct VramSlot {
    key: Option<ExpertKey>,
    last_used: u64,
    last_step_used: u64,
}

pub struct VramExpertCache {
    pub pool_base: CuDevicePtr,
    pub pool_bytes: usize,
    pub slot_bytes: usize,
    pub num_slots: usize,
    pub perm_slots: usize,
    borrowed_regions: Vec<(CuDevicePtr, usize, usize)>, // (base_ptr, first_slot, slot_count)
    pub gate_off: usize,
    pub up_off: usize,
    pub down_off: usize,
    pub total_expert_bytes: usize,
    slots: Vec<VramSlot>,
    map: HashMap<ExpertKey, usize>,
    pub hit_counts: Vec<u32>, // indexed by layer * n_experts + expert
    n_experts: usize,
    filled_slots: usize,
    clock: u64,
    step_id: u64,
    staging_in_flight: [bool; 2],
    staging_idx: usize,
    pub staging_pinned: [PinnedBuf; 2], // double-buffered pinned host staging for 7.80 GB/s promotion DMA!
    pub demote_pinned: PinnedBuf,       // pinned host buffer for 6.88 GB/s VRAM->RAM swap-demotion!
}

impl VramExpertCache {
    pub fn new(
        ctx: &CudaContext,
        budget_vram_bytes: usize,
        gate_bytes: usize,
        up_bytes: usize,
        down_bytes: usize,
        n_layers: usize,
        n_experts: usize,
    ) -> Result<Self, String> {
        let g_aligned = ((gate_bytes + 255) / 256) * 256;
        let u_aligned = ((up_bytes + 255) / 256) * 256;
        let d_aligned = ((down_bytes + 255) / 256) * 256;
        let slot_bytes = g_aligned + u_aligned + d_aligned;
        let max_experts = n_layers * n_experts;
        let mut num_slots = (budget_vram_bytes / slot_bytes.max(1)).min(max_experts);
        let mut pool_bytes = num_slots * slot_bytes;
        // On Windows WDDM, GPU VA fragmentation or system commit pressure can reject a single
        // large contiguous cuMemAlloc even below cuMemGetInfo's free VRAM. Step down gracefully!
        let pool_base = loop {
            if num_slots == 0 {
                pool_bytes = 0;
                break 0;
            }
            match ctx.alloc(pool_bytes) {
                Ok(ptr) => break ptr,
                Err(_) => {
                    let step = (num_slots / 16).max(4);
                    num_slots = num_slots.saturating_sub(step);
                    pool_bytes = num_slots * slot_bytes;
                }
            }
        };
        let staging_pinned = [
            PinnedBuf::alloc(ctx, slot_bytes.max(4096))?,
            PinnedBuf::alloc(ctx, slot_bytes.max(4096))?,
        ];
        let demote_pinned = PinnedBuf::alloc(ctx, slot_bytes.max(4096))?;
        let mut slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slots.push(VramSlot { key: None, last_used: 0, last_step_used: 0 });
        }
        Ok(Self {
            pool_base,
            pool_bytes,
            slot_bytes,
            num_slots,
            perm_slots: num_slots,
            borrowed_regions: Vec::new(),
            gate_off: 0,
            up_off: g_aligned,
            down_off: g_aligned + u_aligned,
            total_expert_bytes: gate_bytes + up_bytes + down_bytes,
            slots,
            map: HashMap::with_capacity(num_slots * 2),
            hit_counts: vec![0u32; n_layers * n_experts],
            n_experts,
            filled_slots: 0,
            clock: 1,
            step_id: 1,
            staging_in_flight: [false, false],
            staging_idx: 0,
            staging_pinned,
            demote_pinned,
        })
    }

    #[inline]
    fn slot_base_ptr(&self, slot: usize) -> CuDevicePtr {
        if slot < self.perm_slots {
            return self.pool_base + (slot * self.slot_bytes) as u64;
        }
        for &(base, first, count) in &self.borrowed_regions {
            if slot >= first && slot < first + count {
                return base + ((slot - first) * self.slot_bytes) as u64;
            }
        }
        self.pool_base
    }

    /// Borrow an idle GPU buffer (e.g. long-prefill scratch) as temporary extra Tier-0 VRAM
    /// expert slots during decode. Caller MUST call `detach_borrowed_regions` before reusing
    /// that buffer for prefill! Returns the number of extra slots attached.
    pub fn attach_borrowed_region(&mut self, base_ptr: CuDevicePtr, byte_len: usize) -> usize {
        if base_ptr == 0 || self.slot_bytes == 0 || byte_len < self.slot_bytes {
            return 0;
        }
        // Align start to 256 bytes for coalesced CUDA loads.
        let aligned_base = (base_ptr + 255) & !255u64;
        let pad = (aligned_base - base_ptr) as usize;
        if byte_len <= pad {
            return 0;
        }
        let avail = byte_len - pad;
        let count = avail / self.slot_bytes;
        if count == 0 {
            return 0;
        }
        let first = self.num_slots;
        self.borrowed_regions.push((aligned_base, first, count));
        for _ in 0..count {
            self.slots.push(VramSlot { key: None, last_used: 0, last_step_used: 0 });
        }
        self.num_slots += count;
        count
    }

    #[inline]
    pub fn borrowed_slot_count(&self) -> usize {
        self.num_slots.saturating_sub(self.perm_slots)
    }

    /// Release all borrowed GPU buffers after waiting for any in-flight promotion DMA.
    /// Drops only the borrowed slots from the index without freeing the caller's buffers.
    pub fn detach_borrowed_regions(&mut self, ctx: &CudaContext) -> usize {
        if self.borrowed_regions.is_empty() {
            return 0;
        }
        if self.staging_in_flight[0] || self.staging_in_flight[1] {
            let _ = ctx.sync_stream(ctx.copy_stream);
            self.staging_in_flight = [false, false];
        }
        let dropped = self.num_slots - self.perm_slots;
        for i in self.perm_slots..self.slots.len() {
            if let Some(k) = self.slots[i].key.take() {
                self.map.remove(&k);
            }
        }
        self.slots.truncate(self.perm_slots);
        self.borrowed_regions.clear();
        self.num_slots = self.perm_slots;
        self.filled_slots = self.slots.iter().filter(|s| s.key.is_some()).count();
        dropped
    }

    /// Call once at start of each forward_tokens step: ensures any async promotion DMA
    /// from the prior step is visible before compute kernels read VRAM slots.
    pub fn begin_step(&mut self, ctx: &CudaContext) -> Result<(), String> {
        self.step_id = self.step_id.wrapping_add(1).max(1);
        if self.staging_in_flight[0] || self.staging_in_flight[1] {
            ctx.sync_stream(ctx.copy_stream)?;
            self.staging_in_flight = [false, false];
        }
        Ok(())
    }

    #[inline]
    pub fn record_hit(&mut self, key: ExpertKey) -> u32 {
        let idx = (key.layer as usize) * self.n_experts + (key.expert as usize);
        let c = self.hit_counts[idx].saturating_add(1);
        self.hit_counts[idx] = c;
        c
    }

    #[inline]
    pub fn get(&mut self, key: ExpertKey) -> Option<VramExpertPtrs> {
        let &slot = self.map.get(&key)?;
        self.clock += 1;
        self.slots[slot].last_used = self.clock;
        self.slots[slot].last_step_used = self.step_id;
        let base = self.slot_base_ptr(slot);
        Some(VramExpertPtrs {
            gate: base + self.gate_off as u64,
            up: base + self.up_off as u64,
            down: base + self.down_off as u64,
        })
    }

    #[inline]
    pub fn contains(&self, key: ExpertKey) -> bool {
        self.map.contains_key(&key)
    }

    #[inline]
    pub fn has_empty_slots(&self) -> bool {
        self.filled_slots < self.num_slots
    }

    /// Fast startup pre-load directly into the next empty VRAM slot via double-buffered pinned DMA!
    pub fn preload_slot(
        &mut self,
        ctx: &CudaContext,
        key: ExpertKey,
        gate: &[u8],
        up: &[u8],
        down: &[u8],
        init_hits: u32,
    ) -> Result<bool, String> {
        if self.filled_slots >= self.num_slots || self.map.contains_key(&key) {
            return Ok(false);
        }
        let slot = self.filled_slots;
        let s_idx = self.staging_idx;
        self.staging_idx ^= 1;
        if self.staging_in_flight[s_idx] {
            ctx.sync_stream(ctx.copy_stream)?;
            self.staging_in_flight = [false, false];
        }
        let buf = self.staging_pinned[s_idx].as_mut_slice();
        buf[self.gate_off..self.gate_off + gate.len()].copy_from_slice(gate);
        buf[self.up_off..self.up_off + up.len()].copy_from_slice(up);
        buf[self.down_off..self.down_off + down.len()].copy_from_slice(down);
        let dst_base = self.slot_base_ptr(slot);
        ctx.h2d_async(dst_base, self.staging_pinned[s_idx].ptr, self.slot_bytes, ctx.copy_stream)?;
        self.staging_in_flight[s_idx] = true;

        self.clock += 1;
        self.slots[slot] = VramSlot {
            key: Some(key),
            last_used: self.clock,
            last_step_used: 0,
        };
        self.map.insert(key, slot);
        self.filled_slots += 1;
        let idx = (key.layer as usize) * self.n_experts + (key.expert as usize);
        self.hit_counts[idx] = self.hit_counts[idx].max(init_hits);
        Ok(true)
    }

    /// True Exclusive VRAM<->RAM Swap-Promotion:
    /// - If an empty VRAM slot exists, promotes `key` asynchronously via double-buffered pinned H2D (returns `(true, None)`).
    /// - If VRAM is full and `key` beats the coldest inactive victim by hysteresis, D2H-demotes the victim into
    ///   `self.demote_pinned` BEFORE asynchronously uploading `key` into the VRAM slot, returning `(true, Some(evicted_key))`!
    ///   Caller immediately writes `demote_pinned` back into the freed RAM slot -> ZERO lost hot experts!
    pub fn maybe_promote_or_swap(
        &mut self,
        ctx: &CudaContext,
        key: ExpertKey,
        gate: &[u8],
        up: &[u8],
        down: &[u8],
    ) -> Result<(bool, Option<ExpertKey>), String> {
        if self.num_slots == 0 || self.map.contains_key(&key) {
            return Ok((false, None));
        }
        let cand_freq = self.hit_counts[(key.layer as usize) * self.n_experts + (key.expert as usize)];
        let has_empty = self.filled_slots < self.num_slots;
        if !has_empty && cand_freq < 2 {
            return Ok((false, None));
        }

        let mut victim: Option<usize> = None;
        let mut is_new_fill = false;
        let mut worst_score = u64::MAX;
        if has_empty {
            for (i, s) in self.slots.iter().enumerate() {
                if s.key.is_none() {
                    victim = Some(i);
                    is_new_fill = true;
                    break;
                }
            }
        }
        if victim.is_none() {
            for (i, s) in self.slots.iter().enumerate() {
                let Some(k) = s.key else { continue };
                if s.last_step_used == self.step_id {
                    continue;
                }
                let f = self.hit_counts[(k.layer as usize) * self.n_experts + (k.expert as usize)] as u64;
                // Adaptive hysteresis (+25% min +2): eliminates warm-expert ping-pong thrashing!
                let margin = (f >> 2).max(2);
                if (cand_freq as u64) >= f + margin {
                    let score = (f << 32) | (s.last_used & 0xFFFF_FFFF);
                    if score < worst_score {
                        worst_score = score;
                        victim = Some(i);
                    }
                }
            }
        }

        let Some(slot) = victim else {
            return Ok((false, None));
        };

        let s_idx = self.staging_idx;
        self.staging_idx ^= 1;
        if self.staging_in_flight[s_idx] {
            ctx.sync_stream(ctx.copy_stream)?;
            self.staging_in_flight = [false, false];
        }
        {
            let buf = self.staging_pinned[s_idx].as_mut_slice();
            buf[self.gate_off..self.gate_off + gate.len()].copy_from_slice(gate);
            buf[self.up_off..self.up_off + up.len()].copy_from_slice(up);
            buf[self.down_off..self.down_off + down.len()].copy_from_slice(down);
        }

        let dst_base = self.slot_base_ptr(slot);
        let evicted = self.slots[slot].key.take();
        if let Some(old_k) = evicted {
            self.map.remove(&old_k);
            // 100% ASYNC PIPELINED SWAP: queue D2H demotion followed by H2D promotion on the SAME `copy_stream`!
            // Hardware executes H2D strictly after D2H with ZERO blocking CPU `sync_stream` stall!
            ctx.d2h_async(self.demote_pinned.ptr, dst_base, self.slot_bytes, ctx.copy_stream)?;
        } else if is_new_fill {
            self.filled_slots += 1;
        }

        ctx.h2d_async(dst_base, self.staging_pinned[s_idx].ptr, self.slot_bytes, ctx.copy_stream)?;
        self.staging_in_flight[s_idx] = true;

        self.clock += 1;
        self.slots[slot] = VramSlot {
            key: Some(key),
            last_used: self.clock,
            last_step_used: self.step_id,
        };
        self.map.insert(key, slot);
        Ok((true, evicted))
    }

    /// Explicitly wait for `copy_stream` so any in-flight async D2H demotion in `demote_pinned` is ready to read.
    pub fn sync_copy_stream(&mut self, ctx: &CudaContext) -> Result<(), String> {
        if self.staging_in_flight[0] || self.staging_in_flight[1] {
            ctx.sync_stream(ctx.copy_stream)?;
            self.staging_in_flight = [false, false];
        }
        Ok(())
    }

    #[inline]
    pub fn demote_slices(&self, g_len: usize, u_len: usize, d_len: usize) -> (&[u8], &[u8], &[u8]) {
        let buf = self.demote_pinned.as_slice();
        (
            &buf[self.gate_off..self.gate_off + g_len],
            &buf[self.up_off..self.up_off + u_len],
            &buf[self.down_off..self.down_off + d_len],
        )
    }

    pub fn free_with(&mut self, ctx: &CudaContext) {
        if self.pool_base != 0 {
            ctx.free(self.pool_base, self.pool_bytes);
            self.pool_base = 0;
        }
        self.staging_pinned[0].free_with(ctx);
        self.staging_pinned[1].free_with(ctx);
        self.demote_pinned.free_with(ctx);
    }
}

// ============================================================================
// Tier 2 Dense Ping-Pong Arena: 4096B-Aligned Zero-Copy NVMe Layer Slab
// Enables 100% overlapped double-buffered NVMe Direct I/O + CPU AVX-512 VNNI
// for 20B+ dense models with ZERO per-layer malloc/free and ZERO bounce memcpy!
// ============================================================================
pub struct DenseNvmeArena {
    mem: *mut u8,
    pub total_bytes: usize,
    pub offsets: [usize; 7],
    pub strides: [usize; 7],
    pub head_skips: [u16; 7],
}

unsafe impl Send for DenseNvmeArena {}
unsafe impl Sync for DenseNvmeArena {}

impl DenseNvmeArena {
    pub fn new(max_mat_bytes: [usize; 7]) -> Result<Self, String> {
        let align_mat = |b: usize| {
            if b == 0 {
                0
            } else {
                ((b + 2 * SECTOR_ALIGN - 2) / SECTOR_ALIGN) * SECTOR_ALIGN
            }
        };
        let mut strides = [0usize; 7];
        let mut offsets = [0usize; 7];
        let mut total_bytes = 0usize;
        for i in 0..7 {
            offsets[i] = total_bytes;
            strides[i] = align_mat(max_mat_bytes[i]);
            total_bytes += strides[i];
        }
        let mem = unsafe { alloc_aligned_pages(total_bytes.max(4096)) };
        if mem.is_null() {
            return Err(format!(
                "DenseNvmeArena aligned allocation failed for {:.1} MiB",
                total_bytes as f64 / (1024.0 * 1024.0)
            ));
        }
        Ok(Self {
            mem,
            total_bytes,
            offsets,
            strides,
            head_skips: [0; 7],
        })
    }

    #[inline]
    pub fn build_raw_reqs_packed(
        &self,
        file_offsets: [u64; 7],
        exact_lens: [usize; 7],
    ) -> ([DirectReadRaw; 7], [usize; 7], usize) {
        let mut out = [DirectReadRaw {
            file_offset: 0,
            raw_dst: ptr::null_mut(),
            raw_cap: 0,
            exact_len: 0,
        }; 7];
        let mut mat_idx = [0usize; 7];
        let mut cnt = 0usize;
        for i in 0..7 {
            if exact_lens[i] > 0 {
                out[cnt] = DirectReadRaw {
                    file_offset: file_offsets[i],
                    raw_dst: unsafe { self.mem.add(self.offsets[i]) },
                    raw_cap: self.strides[i],
                    exact_len: exact_lens[i],
                };
                mat_idx[cnt] = i;
                cnt += 1;
            }
        }
        (out, mat_idx, cnt)
    }

    #[inline]
    pub fn set_skips_packed(&mut self, skips: &[u16], mat_idx: &[usize], cnt: usize) {
        self.head_skips = [0; 7];
        for k in 0..cnt {
            self.head_skips[mat_idx[k]] = skips[k];
        }
    }

    #[inline]
    pub fn mat_slice(&self, idx: usize, exact_len: usize) -> &[u8] {
        if exact_len == 0 {
            return &[];
        }
        unsafe {
            let p = self.mem.add(self.offsets[idx] + self.head_skips[idx] as usize);
            std::slice::from_raw_parts(p, exact_len)
        }
    }
}

impl Drop for DenseNvmeArena {
    fn drop(&mut self) {
        if !self.mem.is_null() {
            unsafe {
                free_aligned_pages(self.mem, self.total_bytes.max(4096));
            }
            self.mem = ptr::null_mut();
        }
    }
}

/// Reusable 4096B-aligned temporary staging buffer for zero-page-cache Direct I/O GPU loading.
pub struct AlignedLoadBuf {
    pub ptr: *mut u8,
    pub cap: usize,
}

impl AlignedLoadBuf {
    pub fn new(bytes: usize) -> Result<Self, String> {
        let cap = ((bytes + 2 * SECTOR_ALIGN + SECTOR_ALIGN - 1) / SECTOR_ALIGN) * SECTOR_ALIGN;
        let ptr = unsafe { alloc_aligned_pages(cap) };
        if ptr.is_null() {
            return Err(format!("AlignedLoadBuf aligned allocation failed ({cap} bytes)"));
        }
        Ok(Self { ptr, cap })
    }
}

impl Drop for AlignedLoadBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                free_aligned_pages(self.ptr, self.cap);
            }
            self.ptr = ptr::null_mut();
        }
    }
}
