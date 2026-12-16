use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let kernels_dir = manifest_dir.join("kernels");

    println!("cargo:rerun-if-changed=kernels/common.cuh");
    println!("cargo:rerun-if-changed=kernels/quant_gemv.cu");
    println!("cargo:rerun-if-changed=kernels/ops.cu");
    println!("cargo:rerun-if-changed=kernels/attention.cu");
    println!("cargo:rerun-if-changed=kernels/qwen4.cu");
    println!("cargo:rerun-if-changed=build.rs");

    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=FERROUS_CUDA_ARCH");

    // Locate CUDA toolkit: local .toolchain/cuda13, CUDA_PATH env var, standard Windows install, or PATH nvcc
    let local_cuda = manifest_dir.join(".toolchain").join("cuda13");
    let cuda_root: Option<PathBuf> = if local_cuda.join("bin").join("nvcc.exe").exists() {
        Some(local_cuda)
    } else if let Ok(cp) = env::var("CUDA_PATH") {
        let p = PathBuf::from(cp);
        if p.join("bin").join("nvcc.exe").exists() { Some(p) } else { None }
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

    // Target sm_75 PTX by default so the single binary runs across GTX 16xx, RTX 20xx, 30xx, 40xx & 50xx!
    let cuda_arch = env::var("FERROUS_CUDA_ARCH").unwrap_or_else(|_| "sm_75".to_string());
    let arch_flag = format!("-arch={cuda_arch}");

    for cu_name in &["quant_gemv.cu", "ops.cu", "attention.cu", "qwen4.cu"] {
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
            .arg(&arch_flag)
            .arg("-O3")
            .arg("--use_fast_math")
            .arg("-I")
            .arg(&kernels_dir)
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
