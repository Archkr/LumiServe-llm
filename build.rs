use std::env;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;

const CU_FILES: &[&str] = &[
    "quant_gemv.cu",
    "ops.cu",
    "attention.cu",
    "qwen4.cu",
    "nemochonk.cu",
    "vision.cu",
];

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
    fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
    fn SetDllDirectoryA(lpPathName: *const c_char) -> c_int;
}

#[cfg(unix)]
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

/// Compile `.cu` -> `.ptx` directly via NVIDIA's official NVRTC shared library (zero host compiler dependency!).
unsafe fn compile_with_nvrtc_handle(
    lib: *mut c_void,
    get_sym: unsafe fn(*mut c_void, *const c_char) -> *mut c_void,
    kernels_dir: &Path,
    out_dir: &Path,
    cuda_arch: &str,
) -> bool {
    type NvrtcProgram = *mut c_void;
    type FnCreate = unsafe extern "C" fn(
        *mut NvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int;
    type FnCompile = unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> c_int;
    type FnGetSize = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int;
    type FnGetBuf = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int;
    type FnDestroy = unsafe extern "C" fn(*mut NvrtcProgram) -> c_int;

    unsafe {
        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                let p = get_sym(lib, concat!($name, "\0").as_ptr() as *const c_char);
                if p.is_null() {
                    return false;
                }
                std::mem::transmute::<*mut c_void, $ty>(p)
            }};
        }
        let create: FnCreate = sym!("nvrtcCreateProgram", FnCreate);
        let compile: FnCompile = sym!("nvrtcCompileProgram", FnCompile);
        let get_log_size: FnGetSize = sym!("nvrtcGetProgramLogSize", FnGetSize);
        let get_log: FnGetBuf = sym!("nvrtcGetProgramLog", FnGetBuf);
        let get_ptx_size: FnGetSize = sym!("nvrtcGetPTXSize", FnGetSize);
        let get_ptx: FnGetBuf = sym!("nvrtcGetPTX", FnGetBuf);
        let destroy: FnDestroy = sym!("nvrtcDestroyProgram", FnDestroy);

        let common_src = std::fs::read_to_string(kernels_dir.join("common.cuh"))
            .expect("read kernels/common.cuh");
        let common_c = CString::new(common_src).unwrap();
        let common_name = CString::new("common.cuh").unwrap();
        let headers = [common_c.as_ptr()];
        let inc_names = [common_name.as_ptr()];

        let virt_arch = if let Some(rest) = cuda_arch.strip_prefix("sm_") {
            format!("compute_{rest}")
        } else {
            cuda_arch.to_string()
        };
        let opt_arch = CString::new(format!("--gpu-architecture={virt_arch}")).unwrap();
        let opt_fast = CString::new("--use_fast_math").unwrap();
        let opts = [opt_arch.as_ptr(), opt_fast.as_ptr()];

        for cu_name in CU_FILES {
            let src_path = kernels_dir.join(cu_name);
            if !src_path.exists() {
                continue;
            }
            let src = std::fs::read_to_string(&src_path).expect("read .cu file");
            let src_c = CString::new(src).unwrap();
            let name_c = CString::new(*cu_name).unwrap();

            let mut prog: NvrtcProgram = std::ptr::null_mut();
            let rc = create(
                &mut prog,
                src_c.as_ptr(),
                name_c.as_ptr(),
                1,
                headers.as_ptr(),
                inc_names.as_ptr(),
            );
            assert_eq!(rc, 0, "nvrtcCreateProgram({cu_name}) failed with rc={rc}");

            let crc = compile(prog, opts.len() as c_int, opts.as_ptr());
            if crc != 0 {
                let mut log_sz = 0usize;
                let _ = get_log_size(prog, &mut log_sz);
                let mut log_buf = vec![0u8; log_sz.max(1)];
                let _ = get_log(prog, log_buf.as_mut_ptr() as *mut c_char);
                let log_str = CStr::from_ptr(log_buf.as_ptr() as *const c_char).to_string_lossy();
                let _ = destroy(&mut prog);
                panic!("nvrtc failed compiling {cu_name} (rc={crc}):\n{log_str}");
            }

            let mut ptx_sz = 0usize;
            let rc_sz = get_ptx_size(prog, &mut ptx_sz);
            assert_eq!(rc_sz, 0, "nvrtcGetPTXSize({cu_name}) failed: {rc_sz}");
            let mut ptx_buf = vec![0u8; ptx_sz];
            let rc_ptx = get_ptx(prog, ptx_buf.as_mut_ptr() as *mut c_char);
            assert_eq!(rc_ptx, 0, "nvrtcGetPTX({cu_name}) failed: {rc_ptx}");
            let _ = destroy(&mut prog);

            // Strip trailing NUL byte (NVRTC includes it; gpu_ops.rs appends its own NUL cleanly)
            if ptx_buf.last() == Some(&0) {
                ptx_buf.pop();
            }
            let stem = cu_name.trim_end_matches(".cu");
            let ptx_out = out_dir.join(format!("{stem}.ptx"));
            std::fs::write(&ptx_out, &ptx_buf).expect("write .ptx");
        }
        true
    }
}

#[cfg(windows)]
fn compile_with_nvrtc(
    nvrtc_dir: &Path,
    nvrtc_dll: &Path,
    kernels_dir: &Path,
    out_dir: &Path,
    cuda_arch: &str,
) -> bool {
    unsafe fn win_get_sym(h: *mut c_void, name: *const c_char) -> *mut c_void {
        unsafe { GetProcAddress(h, name) }
    }
    unsafe {
        let dir_c = CString::new(nvrtc_dir.to_string_lossy().as_ref()).unwrap();
        let _ = SetDllDirectoryA(dir_c.as_ptr());
        let dll_c = CString::new(nvrtc_dll.to_string_lossy().as_ref()).unwrap();
        let lib = LoadLibraryA(dll_c.as_ptr());
        if lib.is_null() {
            return false;
        }
        compile_with_nvrtc_handle(lib, win_get_sym, kernels_dir, out_dir, cuda_arch)
    }
}

#[cfg(unix)]
fn compile_with_nvrtc_unix(
    nvrtc_name_or_path: &str,
    kernels_dir: &Path,
    out_dir: &Path,
    cuda_arch: &str,
) -> bool {
    unsafe fn unix_get_sym(h: *mut c_void, name: *const c_char) -> *mut c_void {
        unsafe { dlsym(h, name) }
    }
    const RTLD_NOW: c_int = 2;
    let Ok(cstr) = CString::new(nvrtc_name_or_path) else {
        return false;
    };
    unsafe {
        let lib = dlopen(cstr.as_ptr(), RTLD_NOW);
        if lib.is_null() {
            return false;
        }
        compile_with_nvrtc_handle(lib, unix_get_sym, kernels_dir, out_dir, cuda_arch)
    }
}

#[cfg(windows)]
fn build_kernels(manifest_dir: &Path, kernels_dir: &Path, out_dir: &Path, cuda_arch: &str) {
    // Fast, MSVC-independent path: if local .toolchain/cuda12/bin/nvrtc64_120_0.dll exists (and no CUDA_PATH override),
    // compile via official NVIDIA CUDA 12.0 NVRTC -> PTX 8.0 (runs on 2023+ GeForce 528 through 2026 RTX 50-series!).
    let explicit_cuda_path = env::var("CUDA_PATH").ok().filter(|s| !s.trim().is_empty());
    let local_nvrtc_dir = manifest_dir.join(".toolchain").join("cuda12").join("bin");
    let local_nvrtc_dll = local_nvrtc_dir.join("nvrtc64_120_0.dll");
    if explicit_cuda_path.is_none() && local_nvrtc_dll.exists() {
        if compile_with_nvrtc(&local_nvrtc_dir, &local_nvrtc_dll, kernels_dir, out_dir, cuda_arch) {
            return;
        }
    }

    // Standard nvcc path: CUDA_PATH env var, local .toolchain/cuda13, standard Windows CUDA install, or PATH nvcc
    let local_cuda13 = manifest_dir.join(".toolchain").join("cuda13");
    let cuda_root: Option<PathBuf> = if let Some(cp) = explicit_cuda_path {
        let p = PathBuf::from(cp);
        if p.join("bin").join("nvcc.exe").exists() { Some(p) } else { None }
    } else if local_cuda13.join("bin").join("nvcc.exe").exists() {
        Some(local_cuda13)
    } else {
        let std_root = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        std_root.exists().then(|| {
            let mut vers: Vec<PathBuf> = std::fs::read_dir(std_root)
                .ok()
                .into_iter()
                .flatten()
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| p.join("bin").join("nvcc.exe").exists())
                .collect();
            vers.sort();
            vers.pop()
        }).flatten()
    };
    let nvcc = cuda_root
        .as_ref()
        .map(|r| r.join("bin").join("nvcc.exe"))
        .unwrap_or_else(|| PathBuf::from("nvcc"));

    // Locate MSVC host compiler & Windows SDK headers for nvcc
    let mut path_entries: Vec<PathBuf> = Vec::new();
    let mut include_entries: Vec<PathBuf> = Vec::new();

    if let Some(ref root) = cuda_root {
        path_entries.push(root.join("bin"));
        path_entries.push(root.join("nvvm").join("bin"));
        include_entries.push(root.join("include"));
        include_entries.push(root.join("include").join("cccl"));
    }

    // Auto-discover latest MSVC under VS BuildTools / Community / Professional / Enterprise
    for vs_root in &[
        r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Tools\MSVC",
        r"C:\Program Files\Microsoft Visual Studio\18\BuildTools\VC\Tools\MSVC",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC",
    ] {
        let p = Path::new(vs_root);
        if p.exists() {
            if let Ok(entries) = std::fs::read_dir(p) {
                let mut vers: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
                vers.sort();
                if let Some(latest) = vers.last() {
                    path_entries.push(latest.join("bin").join("Hostx64").join("x64"));
                    include_entries.push(latest.join("include"));
                    break;
                }
            }
        }
    }

    let sdk_inc_root = Path::new(r"C:\Program Files (x86)\Windows Kits\10\Include");
    if sdk_inc_root.exists() {
        if let Ok(entries) = std::fs::read_dir(sdk_inc_root) {
            let mut vers: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
            vers.sort();
            if let Some(latest) = vers.last() {
                include_entries.push(latest.join("ucrt"));
                include_entries.push(latest.join("shared"));
                include_entries.push(latest.join("um"));
            }
        }
    }

    let old_path = env::var("PATH").unwrap_or_default();
    let new_path = path_entries
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .chain(std::iter::once(old_path))
        .collect::<Vec<_>>()
        .join(";");

    let old_inc = env::var("INCLUDE").unwrap_or_default();
    let new_inc = include_entries
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .chain(std::iter::once(old_inc))
        .collect::<Vec<_>>()
        .join(";");

    let arch_flag = format!("-arch={cuda_arch}");

    for cu_name in CU_FILES {
        let src = kernels_dir.join(cu_name);
        if !src.exists() {
            continue;
        }
        let stem = cu_name.trim_end_matches(".cu");
        let ptx_out = out_dir.join(format!("{stem}.ptx"));
        let status = Command::new(&nvcc)
            .env("PATH", &new_path)
            .env("INCLUDE", &new_inc)
            .arg("-ptx")
            .arg("-allow-unsupported-compiler")
            .arg(&arch_flag)
            .arg("-O3")
            .arg("--use_fast_math")
            .arg("-I")
            .arg(kernels_dir)
            .arg(&src)
            .arg("-o")
            .arg(&ptx_out)
            .status()
            .unwrap_or_else(|e| panic!("Failed to invoke nvcc ({nvcc:?}): {e}"));
        if !status.success() {
            panic!("nvcc failed compiling {cu_name} with status {status}");
        }
    }
}

#[cfg(unix)]
fn build_kernels(manifest_dir: &Path, kernels_dir: &Path, out_dir: &Path, cuda_arch: &str) {
    let explicit_cuda_path = env::var("CUDA_PATH")
        .or_else(|_| env::var("CUDA_HOME"))
        .ok()
        .filter(|s| !s.trim().is_empty());

    let prefer_nvrtc = env::var("LUMISERVE_USE_NVRTC")
        .or_else(|_| env::var("FERROUS_USE_NVRTC"))
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false);

    let local_nvrtc_so = manifest_dir
        .join(".toolchain")
        .join("cuda12")
        .join("lib64")
        .join("libnvrtc.so");

    let try_nvrtc = |root_hint: Option<&Path>| -> bool {
        let mut candidates: Vec<String> = Vec::new();
        if let Some(root) = root_hint {
            for rel in &["lib64/libnvrtc.so", "lib/libnvrtc.so", "targets/x86_64-linux/lib/libnvrtc.so"] {
                let p = root.join(rel);
                if p.exists() {
                    candidates.push(p.to_string_lossy().into_owned());
                }
            }
        }
        if local_nvrtc_so.exists() {
            candidates.push(local_nvrtc_so.to_string_lossy().into_owned());
        }
        for std_path in &[
            "/usr/local/cuda/lib64/libnvrtc.so",
            "/opt/cuda/lib64/libnvrtc.so",
            "libnvrtc.so",
            "libnvrtc.so.12",
            "libnvrtc.so.13",
        ] {
            candidates.push((*std_path).to_string());
        }
        for c in candidates {
            if compile_with_nvrtc_unix(&c, kernels_dir, out_dir, cuda_arch) {
                return true;
            }
        }
        false
    };

    if (explicit_cuda_path.is_none() && local_nvrtc_so.exists()) || prefer_nvrtc {
        let root_pb = explicit_cuda_path.as_deref().map(PathBuf::from);
        if try_nvrtc(root_pb.as_deref()) {
            return;
        }
    }

    // Locate CUDA root & nvcc on Linux (CUDA_PATH/CUDA_HOME, local .toolchain, /usr/local/cuda, /opt/cuda, /usr/bin, PATH)
    let cuda_root: Option<PathBuf> = if let Some(ref cp) = explicit_cuda_path {
        let p = PathBuf::from(cp);
        if p.join("bin").join("nvcc").exists() { Some(p) } else { None }
    } else {
        let mut found = None;
        for cand in &[
            manifest_dir.join(".toolchain").join("cuda13"),
            manifest_dir.join(".toolchain").join("cuda12"),
            PathBuf::from("/usr/local/cuda"),
            PathBuf::from("/opt/cuda"),
        ] {
            if cand.join("bin").join("nvcc").exists() {
                found = Some(cand.clone());
                break;
            }
        }
        if found.is_none() {
            let usr_local = Path::new("/usr/local");
            if let Ok(entries) = std::fs::read_dir(usr_local) {
                let mut vers: Vec<PathBuf> = entries
                    .filter_map(|e| e.ok().map(|x| x.path()))
                    .filter(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .map(|s| s.starts_with("cuda-"))
                            .unwrap_or(false)
                            && p.join("bin").join("nvcc").exists()
                    })
                    .collect();
                vers.sort();
                found = vers.pop();
            }
        }
        found
    };

    let nvcc = cuda_root
        .as_ref()
        .map(|r| r.join("bin").join("nvcc"))
        .or_else(|| {
            let p = PathBuf::from("/usr/bin/nvcc");
            p.exists().then_some(p)
        })
        .unwrap_or_else(|| PathBuf::from("nvcc"));

    let mut path_entries: Vec<PathBuf> = Vec::new();
    if let Some(ref root) = cuda_root {
        path_entries.push(root.join("bin"));
        path_entries.push(root.join("nvvm").join("bin"));
    }
    let old_path = env::var_os("PATH").unwrap_or_default();
    let new_path = env::join_paths(
        path_entries
            .into_iter()
            .chain(env::split_paths(&old_path)),
    )
    .unwrap_or(old_path);

    let arch_flag = format!("-arch={cuda_arch}");
    let host_compiler = env::var("LUMISERVE_CUDA_HOST_COMPILER")
        .or_else(|_| env::var("FERROUS_CUDA_HOST_COMPILER"))
        .ok()
        .filter(|s| !s.trim().is_empty());

    for cu_name in CU_FILES {
        let src = kernels_dir.join(cu_name);
        if !src.exists() {
            continue;
        }
        let stem = cu_name.trim_end_matches(".cu");
        let ptx_out = out_dir.join(format!("{stem}.ptx"));
        let mut cmd = Command::new(&nvcc);
        cmd.env("PATH", &new_path)
            .arg("-ptx")
            .arg("-allow-unsupported-compiler")
            .arg(&arch_flag)
            .arg("-O3")
            .arg("--use_fast_math")
            .arg("-I")
            .arg(kernels_dir);
        if let Some(ref cc) = host_compiler {
            cmd.arg("-ccbin").arg(cc);
        }
        cmd.arg(&src).arg("-o").arg(&ptx_out);

        match cmd.status() {
            Ok(status) if status.success() => {}
            Ok(status) => {
                panic!("nvcc failed compiling {cu_name} with status {status}");
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // Fallback to system libnvrtc.so if nvcc is not installed
                if try_nvrtc(cuda_root.as_deref()) {
                    return;
                }
                panic!(
                    "Failed to locate `nvcc` ({nvcc:?}) or `libnvrtc.so`: {e}. \
                     Install the NVIDIA CUDA Toolkit (e.g. `cuda` on Arch or `nvidia-cuda-toolkit` on Debian/Ubuntu) \
                     or set CUDA_PATH=/path/to/cuda."
                );
            }
            Err(e) => panic!("Failed to invoke nvcc ({nvcc:?}): {e}"),
        }
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let kernels_dir = manifest_dir.join("kernels");

    println!("cargo:rerun-if-changed=kernels/common.cuh");
    for cu_name in CU_FILES {
        println!("cargo:rerun-if-changed=kernels/{cu_name}");
    }
    println!("cargo:rerun-if-changed=build.rs");

    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=LUMISERVE_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=LUMISERVE_CUDA_HOST_COMPILER");
    println!("cargo:rerun-if-env-changed=LUMISERVE_USE_NVRTC");
    println!("cargo:rerun-if-env-changed=FERROUS_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=FERROUS_CUDA_HOST_COMPILER");
    println!("cargo:rerun-if-env-changed=FERROUS_USE_NVRTC");

    // Target sm_75 PTX by default so the single binary runs across GTX 16xx, RTX 20xx, 30xx, 40xx & 50xx!
    let cuda_arch = env::var("LUMISERVE_CUDA_ARCH")
        .or_else(|_| env::var("FERROUS_CUDA_ARCH"))
        .unwrap_or_else(|_| "sm_75".to_string());

    build_kernels(&manifest_dir, &kernels_dir, &out_dir, &cuda_arch);
}
