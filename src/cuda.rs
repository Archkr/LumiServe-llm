use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuGraph = *mut c_void;
pub type CuGraphExec = *mut c_void;
pub type CuDevicePtr = u64;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
    fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
}

#[cfg(unix)]
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(windows)]
unsafe fn open_cuda_driver() -> Result<*mut c_void, String> {
    let lib = unsafe { LoadLibraryA(b"nvcuda.dll\0".as_ptr() as *const c_char) };
    if lib.is_null() {
        return Err("Could not load nvcuda.dll — an NVIDIA GPU (GTX 16xx / RTX 20xx–50xx) with a Windows NVIDIA driver installed is required.".into());
    }
    Ok(lib)
}

#[cfg(unix)]
unsafe fn open_cuda_driver() -> Result<*mut c_void, String> {
    const RTLD_NOW: c_int = 2;
    for name in [b"libcuda.so.1\0".as_slice(), b"libcuda.so\0".as_slice()] {
        let lib = unsafe { dlopen(name.as_ptr() as *const c_char, RTLD_NOW) };
        if !lib.is_null() {
            return Ok(lib);
        }
    }
    Err("Could not load libcuda.so.1 or libcuda.so — an NVIDIA GPU (GTX 16xx / RTX 20xx–50xx) with the NVIDIA Linux driver installed is required.".into())
}

#[cfg(windows)]
#[inline]
unsafe fn load_cuda_symbol(lib: *mut c_void, cname: *const c_char) -> *mut c_void {
    unsafe { GetProcAddress(lib, cname) }
}

#[cfg(unix)]
#[inline]
unsafe fn load_cuda_symbol(lib: *mut c_void, cname: *const c_char) -> *mut c_void {
    unsafe { dlsym(lib, cname) }
}

macro_rules! load_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        let cname = concat!($name, "\0");
        let p = unsafe { load_cuda_symbol($lib, cname.as_ptr() as *const c_char) };
        if p.is_null() {
            return Err(format!("Failed to load CUDA symbol: {}", $name));
        }
        unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
    }};
}

#[allow(non_snake_case)]
pub struct CudaApi {
    pub cuInit: unsafe extern "system" fn(c_uint) -> CuResult,
    pub cuDeviceGetCount: unsafe extern "system" fn(*mut c_int) -> CuResult,
    pub cuDeviceGet: unsafe extern "system" fn(*mut CuDevice, c_int) -> CuResult,
    pub cuDeviceGetName: unsafe extern "system" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    pub cuDeviceTotalMem_v2: unsafe extern "system" fn(*mut usize, CuDevice) -> CuResult,
    pub cuDeviceGetAttribute: unsafe extern "system" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    pub cuCtxCreate_v2: unsafe extern "system" fn(*mut CuContext, c_uint, CuDevice) -> CuResult,
    pub cuCtxSetCurrent: unsafe extern "system" fn(CuContext) -> CuResult,
    pub cuCtxSynchronize: unsafe extern "system" fn() -> CuResult,
    pub cuMemGetInfo_v2: unsafe extern "system" fn(*mut usize, *mut usize) -> CuResult,
    pub cuMemAlloc_v2: unsafe extern "system" fn(*mut CuDevicePtr, usize) -> CuResult,
    pub cuMemFree_v2: unsafe extern "system" fn(CuDevicePtr) -> CuResult,
    pub cuMemAllocHost_v2: unsafe extern "system" fn(*mut *mut c_void, usize) -> CuResult,
    pub cuMemHostAlloc: unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> CuResult,
    pub cuMemHostGetDevicePointer_v2: unsafe extern "system" fn(*mut CuDevicePtr, *mut c_void, c_uint) -> CuResult,
    pub cuMemFreeHost: unsafe extern "system" fn(*mut c_void) -> CuResult,
    pub cuMemcpyHtoD_v2: unsafe extern "system" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    pub cuMemcpyDtoH_v2: unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    pub cuMemcpyDtoD_v2: unsafe extern "system" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult,
    pub cuMemcpyDtoDAsync_v2: unsafe extern "system" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult,
    pub cuMemcpyHtoDAsync_v2: unsafe extern "system" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    pub cuMemcpyDtoHAsync_v2: unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    pub cuMemsetD8Async: unsafe extern "system" fn(CuDevicePtr, u8, usize, CuStream) -> CuResult,
    pub cuStreamCreate: unsafe extern "system" fn(*mut CuStream, c_uint) -> CuResult,
    pub cuStreamDestroy_v2: unsafe extern "system" fn(CuStream) -> CuResult,
    pub cuStreamSynchronize: unsafe extern "system" fn(CuStream) -> CuResult,
    pub cuStreamQuery: unsafe extern "system" fn(CuStream) -> CuResult,
    pub cuEventCreate: unsafe extern "system" fn(*mut CuEvent, c_uint) -> CuResult,
    pub cuEventDestroy_v2: unsafe extern "system" fn(CuEvent) -> CuResult,
    pub cuEventRecord: unsafe extern "system" fn(CuEvent, CuStream) -> CuResult,
    pub cuEventSynchronize: unsafe extern "system" fn(CuEvent) -> CuResult,
    pub cuEventElapsedTime: unsafe extern "system" fn(*mut f32, CuEvent, CuEvent) -> CuResult,
    pub cuModuleLoadDataEx: unsafe extern "system" fn(*mut CuModule, *const c_void, c_uint, *mut c_int, *mut *mut c_void) -> CuResult,
    pub cuModuleUnload: unsafe extern "system" fn(CuModule) -> CuResult,
    pub cuModuleGetFunction: unsafe extern "system" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    pub cuStreamBeginCapture_v2: unsafe extern "system" fn(CuStream, c_uint) -> CuResult,
    pub cuStreamEndCapture: unsafe extern "system" fn(CuStream, *mut CuGraph) -> CuResult,
    pub cuGraphInstantiateWithFlags: unsafe extern "system" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult,
    pub cuGraphLaunch: unsafe extern "system" fn(CuGraphExec, CuStream) -> CuResult,
    pub cuGraphDestroy: unsafe extern "system" fn(CuGraph) -> CuResult,
    pub cuGraphExecDestroy: unsafe extern "system" fn(CuGraphExec) -> CuResult,
    pub cuLaunchKernel: unsafe extern "system" fn(
        CuFunction,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint, CuStream,
        *mut *mut c_void, *mut *mut c_void,
    ) -> CuResult,
}

unsafe impl Send for CudaApi {}
unsafe impl Sync for CudaApi {}

impl CudaApi {
    pub fn load() -> Result<Self, String> {
        let lib = unsafe { open_cuda_driver()? };
        Ok(Self {
            cuInit: load_sym!(lib, "cuInit", _),
            cuDeviceGetCount: load_sym!(lib, "cuDeviceGetCount", _),
            cuDeviceGet: load_sym!(lib, "cuDeviceGet", _),
            cuDeviceGetName: load_sym!(lib, "cuDeviceGetName", _),
            cuDeviceTotalMem_v2: load_sym!(lib, "cuDeviceTotalMem_v2", _),
            cuDeviceGetAttribute: load_sym!(lib, "cuDeviceGetAttribute", _),
            cuCtxCreate_v2: load_sym!(lib, "cuCtxCreate_v2", _),
            cuCtxSetCurrent: load_sym!(lib, "cuCtxSetCurrent", _),
            cuCtxSynchronize: load_sym!(lib, "cuCtxSynchronize", _),
            cuMemGetInfo_v2: load_sym!(lib, "cuMemGetInfo_v2", _),
            cuMemAlloc_v2: load_sym!(lib, "cuMemAlloc_v2", _),
            cuMemFree_v2: load_sym!(lib, "cuMemFree_v2", _),
            cuMemAllocHost_v2: load_sym!(lib, "cuMemAllocHost_v2", _),
            cuMemHostAlloc: load_sym!(lib, "cuMemHostAlloc", _),
            cuMemHostGetDevicePointer_v2: load_sym!(lib, "cuMemHostGetDevicePointer_v2", _),
            cuMemFreeHost: load_sym!(lib, "cuMemFreeHost", _),
            cuMemcpyHtoD_v2: load_sym!(lib, "cuMemcpyHtoD_v2", _),
            cuMemcpyDtoH_v2: load_sym!(lib, "cuMemcpyDtoH_v2", _),
            cuMemcpyDtoD_v2: load_sym!(lib, "cuMemcpyDtoD_v2", _),
            cuMemcpyDtoDAsync_v2: load_sym!(lib, "cuMemcpyDtoDAsync_v2", _),
            cuMemcpyHtoDAsync_v2: load_sym!(lib, "cuMemcpyHtoDAsync_v2", _),
            cuMemcpyDtoHAsync_v2: load_sym!(lib, "cuMemcpyDtoHAsync_v2", _),
            cuMemsetD8Async: load_sym!(lib, "cuMemsetD8Async", _),
            cuStreamCreate: load_sym!(lib, "cuStreamCreate", _),
            cuStreamDestroy_v2: load_sym!(lib, "cuStreamDestroy_v2", _),
            cuStreamSynchronize: load_sym!(lib, "cuStreamSynchronize", _),
            cuStreamQuery: load_sym!(lib, "cuStreamQuery", _),
            cuEventCreate: load_sym!(lib, "cuEventCreate", _),
            cuEventDestroy_v2: load_sym!(lib, "cuEventDestroy_v2", _),
            cuEventRecord: load_sym!(lib, "cuEventRecord", _),
            cuEventSynchronize: load_sym!(lib, "cuEventSynchronize", _),
            cuEventElapsedTime: load_sym!(lib, "cuEventElapsedTime", _),
            cuModuleLoadDataEx: load_sym!(lib, "cuModuleLoadDataEx", _),
            cuModuleUnload: load_sym!(lib, "cuModuleUnload", _),
            cuModuleGetFunction: load_sym!(lib, "cuModuleGetFunction", _),
            cuStreamBeginCapture_v2: load_sym!(lib, "cuStreamBeginCapture_v2", _),
            cuStreamEndCapture: load_sym!(lib, "cuStreamEndCapture", _),
            cuGraphInstantiateWithFlags: load_sym!(lib, "cuGraphInstantiateWithFlags", _),
            cuGraphLaunch: load_sym!(lib, "cuGraphLaunch", _),
            cuGraphDestroy: load_sym!(lib, "cuGraphDestroy", _),
            cuGraphExecDestroy: load_sym!(lib, "cuGraphExecDestroy", _),
            cuLaunchKernel: load_sym!(lib, "cuLaunchKernel", _),
        })
    }
}

#[inline]
pub fn cu_check(rc: CuResult, op: &str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("CUDA error {rc} in {op}"))
    }
}

pub struct CudaContext {
    pub api: CudaApi,
    pub device: CuDevice,
    pub ctx: CuContext,
    pub device_name: String,
    pub total_vram: usize,
    pub sm_count: i32,
    pub compute_stream: CuStream,
    pub copy_stream: CuStream,
    pub allocated_vram: AtomicUsize,
    pub peak_vram: AtomicUsize,
}

unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    pub fn new(device_ordinal: i32) -> Result<Self, String> {
        let api = CudaApi::load()?;
        unsafe {
            cu_check((api.cuInit)(0), "cuInit")?;
            let mut count = 0;
            cu_check((api.cuDeviceGetCount)(&mut count), "cuDeviceGetCount")?;
            if device_ordinal >= count {
                return Err(format!("CUDA device {device_ordinal} not found (count={count})"));
            }
            let mut device = 0;
            cu_check((api.cuDeviceGet)(&mut device, device_ordinal), "cuDeviceGet")?;
            let mut name_buf = [0u8; 256];
            cu_check(
                (api.cuDeviceGetName)(name_buf.as_mut_ptr() as *mut c_char, 256, device),
                "cuDeviceGetName",
            )?;
            let device_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                .to_string_lossy()
                .into_owned();
            let mut total_vram = 0usize;
            cu_check((api.cuDeviceTotalMem_v2)(&mut total_vram, device), "cuDeviceTotalMem")?;
            let mut sm_count = 0i32;
            let _ = (api.cuDeviceGetAttribute)(&mut sm_count, 16, device);

            let mut ctx: CuContext = ptr::null_mut();
            // CU_CTX_SCHED_AUTO (0) | CU_CTX_MAP_HOST (8): zero-copy mapped host memory without CPU spin power theft!
            cu_check((api.cuCtxCreate_v2)(&mut ctx, 8, device), "cuCtxCreate_v2")?;

            let mut compute_stream: CuStream = ptr::null_mut();
            let mut copy_stream: CuStream = ptr::null_mut();
            cu_check((api.cuStreamCreate)(&mut compute_stream, 1), "cuStreamCreate(compute)")?;
            cu_check((api.cuStreamCreate)(&mut copy_stream, 1), "cuStreamCreate(copy)")?;

            Ok(Self {
                api,
                device,
                ctx,
                device_name,
                total_vram,
                sm_count,
                compute_stream,
                copy_stream,
                allocated_vram: AtomicUsize::new(0),
                peak_vram: AtomicUsize::new(0),
            })
        }
    }

    pub fn make_current(&self) -> Result<(), String> {
        unsafe { cu_check((self.api.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent") }
    }

    pub fn mem_info(&self) -> Result<(usize, usize), String> {
        let mut free = 0usize;
        let mut total = 0usize;
        unsafe {
            cu_check((self.api.cuMemGetInfo_v2)(&mut free, &mut total), "cuMemGetInfo")?;
        }
        Ok((free, total))
    }

    pub fn allocated_bytes(&self) -> usize {
        self.allocated_vram.load(Ordering::Relaxed)
    }

    pub fn peak_allocated_bytes(&self) -> usize {
        self.peak_vram.load(Ordering::Relaxed)
    }

    pub fn alloc(&self, bytes: usize) -> Result<CuDevicePtr, String> {
        let alloc_bytes = bytes.max(16);
        let mut ptr: CuDevicePtr = 0;
        unsafe {
            cu_check((self.api.cuMemAlloc_v2)(&mut ptr, alloc_bytes), "cuMemAlloc")?;
        }
        let cur = self.allocated_vram.fetch_add(alloc_bytes, Ordering::Relaxed) + alloc_bytes;
        self.peak_vram.fetch_max(cur, Ordering::Relaxed);
        Ok(ptr)
    }

    pub fn free(&self, ptr: CuDevicePtr, bytes: usize) {
        if ptr != 0 {
            unsafe {
                let _ = (self.api.cuMemFree_v2)(ptr);
            }
            self.allocated_vram.fetch_sub(bytes.max(16), Ordering::Relaxed);
        }
    }

    pub fn alloc_pinned(&self, bytes: usize) -> Result<*mut u8, String> {
        let mut p: *mut c_void = ptr::null_mut();
        unsafe {
            cu_check((self.api.cuMemAllocHost_v2)(&mut p, bytes.max(64)), "cuMemAllocHost")?;
        }
        Ok(p as *mut u8)
    }

    /// Allocate zero-copy mapped pinned host memory accessible by BOTH CPU (`*mut u8`) and GPU (`CuDevicePtr`)!
    /// Eliminates WDDM `cuStreamSynchronize` traps and tiny H2D/D2H transfers inside CUDA Graphs!
    pub fn alloc_mapped_pinned(&self, bytes: usize) -> Result<(*mut u8, CuDevicePtr), String> {
        let mut p: *mut c_void = ptr::null_mut();
        let mut dev: CuDevicePtr = 0;
        // CU_MEMHOSTALLOC_PORTABLE (0x01) | CU_MEMHOSTALLOC_DEVICEMAP (0x02) = 0x03
        unsafe {
            cu_check((self.api.cuMemHostAlloc)(&mut p, bytes.max(64), 0x03), "cuMemHostAlloc")?;
            cu_check(
                (self.api.cuMemHostGetDevicePointer_v2)(&mut dev, p, 0),
                "cuMemHostGetDevicePointer",
            )?;
            ptr::write_bytes(p as *mut u8, 0, bytes.max(64));
        }
        Ok((p as *mut u8, dev))
    }

    pub fn free_pinned(&self, p: *mut u8) {
        if !p.is_null() {
            unsafe {
                let _ = (self.api.cuMemFreeHost)(p as *mut c_void);
            }
        }
    }

    pub fn h2d(&self, dst: CuDevicePtr, src: &[u8]) -> Result<(), String> {
        unsafe {
            cu_check(
                (self.api.cuMemcpyHtoDAsync_v2)(
                    dst,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    self.compute_stream,
                ),
                "cuMemcpyHtoDAsync(sync)",
            )?;
            cu_check(
                (self.api.cuStreamSynchronize)(self.compute_stream),
                "cuStreamSynchronize(h2d)",
            )
        }
    }

    pub fn h2d_async(&self, dst: CuDevicePtr, src: *const u8, bytes: usize, stream: CuStream) -> Result<(), String> {
        unsafe {
            cu_check(
                (self.api.cuMemcpyHtoDAsync_v2)(dst, src as *const c_void, bytes, stream),
                "cuMemcpyHtoDAsync",
            )
        }
    }

    pub fn d2h(&self, dst: &mut [u8], src: CuDevicePtr) -> Result<(), String> {
        unsafe {
            cu_check(
                (self.api.cuMemcpyDtoH_v2)(dst.as_mut_ptr() as *mut c_void, src, dst.len()),
                "cuMemcpyDtoH",
            )
        }
    }

    pub fn d2h_async(&self, dst: *mut u8, src: CuDevicePtr, bytes: usize, stream: CuStream) -> Result<(), String> {
        unsafe {
            cu_check(
                (self.api.cuMemcpyDtoHAsync_v2)(dst as *mut c_void, src, bytes, stream),
                "cuMemcpyDtoHAsync",
            )
        }
    }

    pub fn d2d(&self, dst: CuDevicePtr, src: CuDevicePtr, bytes: usize) -> Result<(), String> {
        unsafe {
            cu_check((self.api.cuMemcpyDtoD_v2)(dst, src, bytes), "cuMemcpyDtoD")
        }
    }

    pub fn d2d_async(&self, dst: CuDevicePtr, src: CuDevicePtr, bytes: usize, stream: CuStream) -> Result<(), String> {
        unsafe {
            cu_check((self.api.cuMemcpyDtoDAsync_v2)(dst, src, bytes, stream), "cuMemcpyDtoDAsync")
        }
    }

    pub fn memset_zero(&self, dst: CuDevicePtr, bytes: usize) -> Result<(), String> {
        self.memset_zero_async(dst, bytes, self.compute_stream)?;
        self.sync_stream(self.compute_stream)
    }

    pub fn memset_zero_async(&self, dst: CuDevicePtr, bytes: usize, stream: CuStream) -> Result<(), String> {
        unsafe {
            cu_check((self.api.cuMemsetD8Async)(dst, 0, bytes, stream), "cuMemsetD8Async")
        }
    }

    pub fn sync_stream(&self, stream: CuStream) -> Result<(), String> {
        unsafe { cu_check((self.api.cuStreamSynchronize)(stream), "cuStreamSynchronize") }
    }

    pub fn sync(&self) -> Result<(), String> {
        unsafe { cu_check((self.api.cuCtxSynchronize)(), "cuCtxSynchronize") }
    }

    pub fn load_ptx(&self, ptx_nul_terminated: &[u8]) -> Result<CuModule, String> {
        let mut module: CuModule = ptr::null_mut();
        let mut err_buf = vec![0u8; 8192];
        let mut err_size: usize = err_buf.len();
        // CU_JIT_ERROR_LOG_BUFFER = 5, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6
        let mut opts: [c_int; 2] = [5, 6];
        let mut opt_vals: [*mut c_void; 2] = [
            err_buf.as_mut_ptr() as *mut c_void,
            err_size as *mut c_void,
        ];
        let rc = unsafe {
            (self.api.cuModuleLoadDataEx)(
                &mut module,
                ptx_nul_terminated.as_ptr() as *const c_void,
                2,
                opts.as_mut_ptr(),
                opt_vals.as_mut_ptr(),
            )
        };
        if rc != 0 {
            err_size = opt_vals[1] as usize;
            let msg = String::from_utf8_lossy(&err_buf[..err_size.min(err_buf.len())]);
            if rc == 222 {
                return Err(format!(
                    "cuModuleLoadDataEx failed (rc=222, UNSUPPORTED_PTX_VERSION): your NVIDIA GPU driver is too old for the embedded CUDA PTX kernels. Please update your NVIDIA driver (GeForce 528+ / CUDA 12.0+ recommended) or build from source with `cargo build --release`. Driver log: {msg}"
                ));
            }
            return Err(format!("cuModuleLoadDataEx failed (rc={rc}): {msg}"));
        }
        Ok(module)
    }

    pub fn get_fn(&self, module: CuModule, name: &str) -> Result<CuFunction, String> {
        let cname = CString::new(name).unwrap();
        let mut f: CuFunction = ptr::null_mut();
        unsafe {
            cu_check(
                (self.api.cuModuleGetFunction)(&mut f, module, cname.as_ptr()),
                &format!("cuModuleGetFunction({name})"),
            )?;
        }
        Ok(f)
    }

    #[inline]
    pub fn launch(
        &self,
        func: CuFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem: u32,
        stream: CuStream,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        unsafe {
            cu_check(
                (self.api.cuLaunchKernel)(
                    func,
                    grid.0, grid.1, grid.2,
                    block.0, block.1, block.2,
                    shared_mem,
                    stream,
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel",
            )
        }
    }

    pub fn create_event(&self) -> Result<CuEvent, String> {
        let mut ev: CuEvent = ptr::null_mut();
        unsafe { cu_check((self.api.cuEventCreate)(&mut ev, 0), "cuEventCreate")?; }
        Ok(ev)
    }

    pub fn record_event(&self, ev: CuEvent, stream: CuStream) -> Result<(), String> {
        unsafe { cu_check((self.api.cuEventRecord)(ev, stream), "cuEventRecord") }
    }

    pub fn elapsed_ms(&self, start: CuEvent, end: CuEvent) -> Result<f32, String> {
        let mut ms = 0.0f32;
        unsafe {
            cu_check((self.api.cuEventSynchronize)(end), "cuEventSynchronize")?;
            cu_check((self.api.cuEventElapsedTime)(&mut ms, start, end), "cuEventElapsedTime")?;
        }
        Ok(ms)
    }

    pub fn stream_begin_capture(&self, stream: CuStream) -> Result<(), String> {
        // CU_STREAM_CAPTURE_MODE_RELAXED = 2
        unsafe { cu_check((self.api.cuStreamBeginCapture_v2)(stream, 2), "cuStreamBeginCapture_v2") }
    }

    pub fn stream_end_capture(&self, stream: CuStream) -> Result<CuGraph, String> {
        let mut g: CuGraph = ptr::null_mut();
        unsafe { cu_check((self.api.cuStreamEndCapture)(stream, &mut g), "cuStreamEndCapture")?; }
        Ok(g)
    }

    pub fn graph_instantiate(&self, graph: CuGraph) -> Result<CuGraphExec, String> {
        let mut exec: CuGraphExec = ptr::null_mut();
        unsafe {
            cu_check(
                (self.api.cuGraphInstantiateWithFlags)(&mut exec, graph, 0),
                "cuGraphInstantiateWithFlags",
            )?;
            let _ = (self.api.cuGraphDestroy)(graph);
        }
        Ok(exec)
    }

    pub fn graph_launch(&self, exec: CuGraphExec, stream: CuStream) -> Result<(), String> {
        unsafe { cu_check((self.api.cuGraphLaunch)(exec, stream), "cuGraphLaunch") }
    }

    /// Non-blocking WDDM doorbell flush (`cuStreamQuery`): forces immediate hardware submission
    /// of queued CUDA Graph work without blocking in kernel-mode `cuStreamSynchronize`!
    #[inline]
    pub fn stream_kick(&self, stream: CuStream) -> bool {
        unsafe { (self.api.cuStreamQuery)(stream) == 0 }
    }

    pub fn graph_exec_destroy(&self, exec: CuGraphExec) {
        if !exec.is_null() {
            unsafe {
                let _ = (self.api.cuGraphExecDestroy)(exec);
            }
        }
    }
}

pub struct GpuBuf {
    pub ptr: CuDevicePtr,
    pub bytes: usize,
}

impl GpuBuf {
    pub fn alloc(ctx: &CudaContext, bytes: usize) -> Result<Self, String> {
        let ptr = ctx.alloc(bytes)?;
        Ok(Self { ptr, bytes })
    }

    pub fn from_bytes(ctx: &CudaContext, data: &[u8]) -> Result<Self, String> {
        let buf = Self::alloc(ctx, data.len())?;
        ctx.h2d(buf.ptr, data)?;
        Ok(buf)
    }

    pub fn from_f32(ctx: &CudaContext, data: &[f32]) -> Result<Self, String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
        };
        Self::from_bytes(ctx, bytes)
    }

    pub fn free_with(&mut self, ctx: &CudaContext) {
        if self.ptr != 0 {
            ctx.free(self.ptr, self.bytes);
            self.ptr = 0;
            self.bytes = 0;
        }
    }
}

pub struct PinnedBuf {
    pub ptr: *mut u8,
    pub len: usize,
}

unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

impl PinnedBuf {
    pub fn alloc(ctx: &CudaContext, bytes: usize) -> Result<Self, String> {
        let ptr = ctx.alloc_pinned(bytes)?;
        Ok(Self { ptr, len: bytes })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_f32_slice(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const f32, self.len / 4) }
    }

    #[inline]
    pub fn as_f32_mut_slice(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut f32, self.len / 4) }
    }

    pub fn free_with(&mut self, ctx: &CudaContext) {
        if !self.ptr.is_null() {
            ctx.free_pinned(self.ptr);
            self.ptr = ptr::null_mut();
            self.len = 0;
        }
    }
}

/// Zero-copy GPU-mapped pinned host buffer (accessible by CPU pointer AND GPU device pointer!).
pub struct MappedPinnedBuf {
    pub ptr: *mut u8,
    pub dev_ptr: CuDevicePtr,
    pub len: usize,
}

unsafe impl Send for MappedPinnedBuf {}
unsafe impl Sync for MappedPinnedBuf {}

impl MappedPinnedBuf {
    pub fn alloc(ctx: &CudaContext, bytes: usize) -> Result<Self, String> {
        let (ptr, dev_ptr) = ctx.alloc_mapped_pinned(bytes)?;
        Ok(Self { ptr, dev_ptr, len: bytes })
    }

    #[inline]
    pub fn as_f32_slice(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const f32, self.len / 4) }
    }

    #[inline]
    pub fn as_f32_mut_slice(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut f32, self.len / 4) }
    }

    pub fn free_with(&mut self, ctx: &CudaContext) {
        if !self.ptr.is_null() {
            ctx.free_pinned(self.ptr);
            self.ptr = ptr::null_mut();
            self.dev_ptr = 0;
            self.len = 0;
        }
    }
}
