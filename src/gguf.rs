use std::collections::HashMap;
#[cfg(windows)]
use std::ffi::OsStr;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(windows)]
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;

use crate::quant::GgmlType;

// Raw OS FFI for zero-dependency memory mapping & file size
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
    fn GetFileSizeEx(hFile: *mut core::ffi::c_void, lpFileSize: *mut i64) -> i32;
    fn CreateFileMappingW(
        hFile: *mut core::ffi::c_void,
        lpFileMappingAttributes: *mut core::ffi::c_void,
        flProtect: u32,
        dwMaximumSizeHigh: u32,
        dwMaximumSizeLow: u32,
        lpName: *const u16,
    ) -> *mut core::ffi::c_void;
    fn MapViewOfFile(
        hFileMappingObject: *mut core::ffi::c_void,
        dwDesiredAccess: u32,
        dwFileOffsetHigh: u32,
        dwFileOffsetLow: u32,
        dwNumberOfBytesToMap: usize,
    ) -> *mut u8;
    fn UnmapViewOfFile(lpBaseAddress: *const u8) -> i32;
    fn CloseHandle(hObject: *mut core::ffi::c_void) -> i32;
}

#[cfg(windows)]
const GENERIC_READ: u32 = 0x8000_0000;
#[cfg(windows)]
const FILE_SHARE_READ: u32 = 0x0000_0001;
#[cfg(windows)]
const OPEN_EXISTING: u32 = 3;
#[cfg(windows)]
const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
#[cfg(windows)]
const PAGE_READONLY: u32 = 0x02;
#[cfg(windows)]
const FILE_MAP_READ: u32 = 0x0004;
#[cfg(windows)]
const INVALID_HANDLE_VALUE: *mut core::ffi::c_void = -1isize as *mut core::ffi::c_void;

#[cfg(unix)]
unsafe extern "C" {
    fn mmap(
        addr: *mut core::ffi::c_void,
        length: usize,
        prot: core::ffi::c_int,
        flags: core::ffi::c_int,
        fd: core::ffi::c_int,
        offset: i64,
    ) -> *mut core::ffi::c_void;
    fn munmap(addr: *mut core::ffi::c_void, length: usize) -> core::ffi::c_int;
}

#[cfg(unix)]
const PROT_READ: core::ffi::c_int = 1;
#[cfg(unix)]
const MAP_PRIVATE: core::ffi::c_int = 2;
#[cfg(unix)]
const MAP_FAILED: *mut core::ffi::c_void = -1isize as *mut core::ffi::c_void;

pub struct MmapFile {
    #[cfg(windows)]
    file_handle: *mut core::ffi::c_void,
    #[cfg(windows)]
    map_handle: *mut core::ffi::c_void,
    ptr: *const u8,
    len: usize,
}

// Read-only memory mapping is safe to share across threads.
unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    #[cfg(windows)]
    pub fn open(path: &Path) -> Result<Self, String> {
        let wide: Vec<u16> = OsStr::new(path)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        unsafe {
            let file_handle = CreateFileW(
                wide.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ,
                ptr::null_mut(),
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                ptr::null_mut(),
            );
            if file_handle == INVALID_HANDLE_VALUE || file_handle.is_null() {
                return Err(format!("CreateFileW failed for {:?}", path));
            }
            let mut fsize: i64 = 0;
            if GetFileSizeEx(file_handle, &mut fsize) == 0 || fsize <= 0 {
                CloseHandle(file_handle);
                return Err(format!("GetFileSizeEx failed or empty file: {:?}", path));
            }
            let map_handle = CreateFileMappingW(
                file_handle,
                ptr::null_mut(),
                PAGE_READONLY,
                0,
                0,
                ptr::null(),
            );
            if map_handle.is_null() {
                CloseHandle(file_handle);
                return Err(format!("CreateFileMappingW failed for {:?}", path));
            }
            let ptr = MapViewOfFile(map_handle, FILE_MAP_READ, 0, 0, 0);
            if ptr.is_null() {
                CloseHandle(map_handle);
                CloseHandle(file_handle);
                return Err(format!("MapViewOfFile failed for {:?}", path));
            }
            Ok(Self {
                file_handle,
                map_handle,
                ptr,
                len: fsize as usize,
            })
        }
    }

    #[cfg(unix)]
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = std::fs::File::open(path)
            .map_err(|e| format!("Failed to open {:?}: {e}", path))?;
        let fsize = file
            .metadata()
            .map_err(|e| format!("Failed to stat {:?}: {e}", path))?
            .len();
        if fsize == 0 {
            return Err(format!("Empty file: {:?}", path));
        }
        let len = usize::try_from(fsize)
            .map_err(|_| format!("File too large to mmap ({fsize} bytes): {:?}", path))?;
        unsafe {
            let mapped = mmap(
                ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            );
            if mapped == MAP_FAILED || mapped.is_null() {
                return Err(format!(
                    "mmap failed for {:?}: {}",
                    path,
                    std::io::Error::last_os_error()
                ));
            }
            // Dropping `file` closes the fd; POSIX guarantees the mapping remains valid until `munmap`.
            Ok(Self {
                ptr: mapped as *const u8,
                len,
            })
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            if !self.ptr.is_null() {
                UnmapViewOfFile(self.ptr);
            }
            if !self.map_handle.is_null() {
                CloseHandle(self.map_handle);
            }
            if !self.file_handle.is_null() && self.file_handle != INVALID_HANDLE_VALUE {
                CloseHandle(self.file_handle);
            }
        }
        #[cfg(unix)]
        unsafe {
            if !self.ptr.is_null() && self.len > 0 {
                munmap(self.ptr as *mut core::ffi::c_void, self.len);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrU32(Vec<u32>),
    ArrI32(Vec<i32>),
    ArrU64(Vec<u64>),
    ArrBool(Vec<bool>),
    ArrF32(Vec<f32>),
    ArrStr(Vec<String>),
    ArrOther(usize),
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            GgufValue::U32(v) => Some(v),
            GgufValue::I32(v) if v >= 0 => Some(v as u32),
            GgufValue::U64(v) => Some(v as u32),
            GgufValue::I64(v) if v >= 0 => Some(v as u32),
            GgufValue::U16(v) => Some(v as u32),
            GgufValue::U8(v) => Some(v as u32),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            GgufValue::U64(v) => Some(v as usize),
            GgufValue::U32(v) => Some(v as usize),
            GgufValue::I32(v) if v >= 0 => Some(v as usize),
            GgufValue::I64(v) if v >= 0 => Some(v as usize),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            GgufValue::F32(v) => Some(v),
            GgufValue::F64(v) => Some(v as f32),
            GgufValue::U32(v) => Some(v as f32),
            GgufValue::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            GgufValue::Bool(b) => Some(b),
            GgufValue::U32(v) => Some(v != 0),
            GgufValue::U8(v) => Some(v != 0),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,       // dims[0] = ne0 (innermost / K), dims[1] = ne1 (rows / N), dims[2] = experts
    pub ggml_type: GgmlType,
    pub rel_offset: u64,      // offset from tensor_data_offset
    pub file_offset: u64,     // absolute byte offset in file
    pub nbytes: usize,
    pub shard_idx: u16,       // 0 for primary file, 1..N-1 for split GGUF shards
}

pub struct GgufFile {
    pub path: PathBuf,
    pub shard_paths: Vec<PathBuf>,
    pub mmap: MmapFile,
    pub version: u32,
    pub alignment: usize,
    pub tensor_data_offset: u64,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_list: Vec<String>,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err(format!("GGUF unexpected EOF at {} (need {})", self.pos, n));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }
    fn i8(&mut self) -> Result<i8, String> {
        Ok(self.u8()? as i8)
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        let len = self.u64()? as usize;
        let b = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
    fn value(&mut self, vtype: u32, key: &str) -> Result<GgufValue, String> {
        match vtype {
            0 => Ok(GgufValue::U8(self.u8()?)),
            1 => Ok(GgufValue::I8(self.i8()?)),
            2 => Ok(GgufValue::U16(self.u16()?)),
            3 => Ok(GgufValue::I16(self.i16()?)),
            4 => Ok(GgufValue::U32(self.u32()?)),
            5 => Ok(GgufValue::I32(self.i32()?)),
            6 => Ok(GgufValue::F32(self.f32()?)),
            7 => Ok(GgufValue::Bool(self.u8()? != 0)),
            8 => Ok(GgufValue::Str(self.string()?)),
            10 => Ok(GgufValue::U64(self.u64()?)),
            11 => Ok(GgufValue::I64(self.i64()?)),
            12 => Ok(GgufValue::F64(self.f64()?)),
            9 => {
                let etype = self.u32()?;
                let count = self.u64()? as usize;
                let keep_str = key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges";
                match etype {
                    4 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.u32()?);
                        }
                        Ok(GgufValue::ArrU32(v))
                    }
                    5 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.i32()?);
                        }
                        Ok(GgufValue::ArrI32(v))
                    }
                    6 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.f32()?);
                        }
                        Ok(GgufValue::ArrF32(v))
                    }
                    8 => {
                        if keep_str {
                            let mut v = Vec::with_capacity(count);
                            for _ in 0..count {
                                v.push(self.string()?);
                            }
                            Ok(GgufValue::ArrStr(v))
                        } else {
                            for _ in 0..count {
                                let len = self.u64()? as usize;
                                self.read_bytes(len)?;
                            }
                            Ok(GgufValue::ArrOther(count))
                        }
                    }
                    7 => {
                        let raw = self.read_bytes(count)?;
                        let v: Vec<bool> = raw.iter().map(|&b| b != 0).collect();
                        Ok(GgufValue::ArrBool(v))
                    }
                    0 | 1 => {
                        self.read_bytes(count)?;
                        Ok(GgufValue::ArrOther(count))
                    }
                    2 | 3 => {
                        self.read_bytes(count * 2)?;
                        Ok(GgufValue::ArrOther(count))
                    }
                    10 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.u64()?);
                        }
                        Ok(GgufValue::ArrU64(v))
                    }
                    11 | 12 => {
                        self.read_bytes(count * 8)?;
                        Ok(GgufValue::ArrOther(count))
                    }
                    _ => Err(format!("Unsupported GGUF array element type {etype} for {key}")),
                }
            }
            _ => Err(format!("Unsupported GGUF value type {vtype} for {key}")),
        }
    }
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let path_buf = path.as_ref().to_path_buf();
        let mmap = MmapFile::open(&path_buf)?;
        let data = mmap.as_slice();
        let mut cur = Cursor::new(data);

        let magic = cur.read_bytes(4)?;
        if magic != b"GGUF" {
            return Err(format!("Invalid GGUF magic: {:?}", magic));
        }
        let version = cur.u32()?;
        if version != 2 && version != 3 {
            return Err(format!("Unsupported GGUF version: {version}"));
        }
        let tensor_count = cur.u64()? as usize;
        let kv_count = cur.u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            let val = cur.value(vtype, &key)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .unwrap_or(32);

        let mut raw_tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.string()?;
            let n_dims = cur.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.u64()?);
            }
            let type_id = cur.u32()?;
            let ggml_type = GgmlType::from_u32(type_id)
                .ok_or_else(|| format!("Unsupported GGML type {type_id} for tensor {name}"))?;
            let rel_offset = cur.u64()?;
            raw_tensors.push((name, dims, ggml_type, rel_offset));
        }

        let rem = cur.pos % alignment;
        let tensor_data_offset = if rem == 0 {
            cur.pos as u64
        } else {
            (cur.pos + alignment - rem) as u64
        };

        let mut tensors = HashMap::with_capacity(tensor_count);
        let mut tensor_list = Vec::with_capacity(tensor_count);
        for (name, dims, ggml_type, rel_offset) in raw_tensors {
            let ne0 = dims.first().copied().unwrap_or(1) as usize;
            let n_rows: usize = dims.iter().skip(1).map(|&d| d as usize).product::<usize>().max(1);
            let nbytes = n_rows * ggml_type.row_bytes(ne0);
            let file_offset = tensor_data_offset + rel_offset;
            tensor_list.push(name.clone());
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    rel_offset,
                    file_offset,
                    nbytes,
                    shard_idx: 0,
                },
            );
        }

        let shard_paths = vec![path_buf.clone()];
        Ok(Self {
            path: path_buf,
            shard_paths,
            mmap,
            version,
            alignment,
            tensor_data_offset,
            metadata,
            tensors,
            tensor_list,
        })
    }

    /// Open a GGUF file and, if it is shard 0 of a multi-split GGUF (`split.count > 1` or
    /// `*-00001-of-0000N.gguf`), parse headers of all remaining shards `1..N` WITHOUT mmapping them.
    /// Every tensor carries its owning `shard_idx` for zero-page-cache Direct I/O!
    pub fn open_all_splits<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut g = Self::open(&path)?;
        let split_count = g.get_u32("split.count").unwrap_or(1) as usize;
        let split_no = g.get_u32("split.no").unwrap_or(0) as usize;
        if split_count <= 1 {
            return Ok(g);
        }
        if split_no != 0 {
            return Err(format!(
                "Expected first split shard (split.no=0), got split.no={split_no} of {split_count}. Pass *-00001-of-{split_count:05}.gguf"
            ));
        }
        let fname = g
            .path
            .file_name()
            .ok_or_else(|| "Invalid GGUF path".to_string())?
            .to_string_lossy()
            .into_owned();
        let needle = format!("-00001-of-{split_count:05}");
        if !fname.contains(&needle) {
            return Err(format!(
                "Multi-split GGUF ({split_count} shards) filename '{fname}' does not contain '{needle}'"
            ));
        }
        let parent = g.path.parent().unwrap_or_else(|| Path::new("."));
        for s in 1..split_count {
            let shard_name = fname.replace(&needle, &format!("-{:05}-of-{:05}", s + 1, split_count));
            let shard_path = parent.join(&shard_name);
            if !shard_path.exists() {
                return Err(format!(
                    "Missing GGUF split shard {}/{}: {}",
                    s + 1,
                    split_count,
                    shard_path.display()
                ));
            }
            let meta = GgufSplitMeta::open(&shard_path)?;
            g.shard_paths.push(shard_path);
            for (name, mut info) in meta.tensors {
                info.shard_idx = s as u16;
                if !g.tensors.contains_key(&name) {
                    g.tensor_list.push(name.clone());
                }
                g.tensors.insert(name, info);
            }
        }
        Ok(g)
    }

    pub fn arch(&self) -> &str {
        self.metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(|v| v.as_u32())
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(|v| v.as_f32())
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.metadata.get(key).and_then(|v| v.as_bool())
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }

    pub fn get_u32_arr(&self, key: &str) -> Option<Vec<u32>> {
        match self.metadata.get(key)? {
            GgufValue::ArrU32(v) => Some(v.clone()),
            GgufValue::ArrI32(v) => Some(v.iter().map(|&x| x as u32).collect()),
            GgufValue::ArrU64(v) => Some(v.iter().map(|&x| x as u32).collect()),
            _ => None,
        }
    }

    pub fn get_u32_or_arr(&self, key: &str, len: usize) -> Option<Vec<u32>> {
        if let Some(arr) = self.get_u32_arr(key) {
            return Some(arr);
        }
        self.get_u32(key).map(|v| vec![v; len])
    }

    pub fn get_u64_arr(&self, key: &str) -> Option<Vec<u64>> {
        match self.metadata.get(key)? {
            GgufValue::ArrU64(v) => Some(v.clone()),
            GgufValue::ArrU32(v) => Some(v.iter().map(|&x| x as u64).collect()),
            GgufValue::ArrI32(v) => Some(v.iter().map(|&x| x as u64).collect()),
            _ => None,
        }
    }

    pub fn get_bool_arr(&self, key: &str) -> Option<Vec<bool>> {
        match self.metadata.get(key)? {
            GgufValue::ArrBool(v) => Some(v.clone()),
            GgufValue::ArrU32(v) => Some(v.iter().map(|&x| x != 0).collect()),
            GgufValue::ArrI32(v) => Some(v.iter().map(|&x| x != 0).collect()),
            _ => None,
        }
    }

    pub fn get_f32_arr(&self, key: &str) -> Option<Vec<f32>> {
        match self.metadata.get(key)? {
            GgufValue::ArrF32(v) => Some(v.clone()),
            _ => None,
        }
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("Missing GGUF tensor: {name}"))
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Direct zero-copy slice into mmap (only call for VRAM-loading or CPU-resident tensors;
    /// for cold NVMe MoE experts, use TieredEngine Direct I/O to avoid OS page cache bloat!).
    pub fn tensor_bytes(&self, info: &TensorInfo) -> &[u8] {
        let start = info.file_offset as usize;
        &self.mmap.as_slice()[start..start + info.nbytes]
    }
}

/// Lightweight header-only GGUF reader for external split files (e.g., 21.76 GB Qwen4 PLE Engram Split 2
/// or multi-shard NemoChonk-95B GGUFs). Streams ONLY the GGUF header without mmapping gigabytes into VA/RAM!
pub struct GgufSplitMeta {
    pub path: PathBuf,
    pub tensor_data_offset: u64,
    pub tensors: HashMap<String, TensorInfo>,
}

struct StreamCursor<R: std::io::Read> {
    r: std::io::BufReader<R>,
    pos: usize,
}

impl<R: std::io::Read> StreamCursor<R> {
    fn new(inner: R) -> Self {
        Self { r: std::io::BufReader::with_capacity(256 * 1024, inner), pos: 0 }
    }
    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), String> {
        use std::io::Read;
        self.r.read_exact(buf).map_err(|e| format!("Split GGUF read error at {}: {e}", self.pos))?;
        self.pos += buf.len();
        Ok(())
    }
    fn skip(&mut self, mut n: usize) -> Result<(), String> {
        use std::io::Read;
        let mut scratch = [0u8; 4096];
        while n > 0 {
            let k = n.min(scratch.len());
            self.r.read_exact(&mut scratch[..k]).map_err(|e| format!("Split GGUF skip error at {}: {e}", self.pos))?;
            self.pos += k;
            n -= k;
        }
        Ok(())
    }
    fn u8(&mut self) -> Result<u8, String> { let mut b = [0u8; 1]; self.read_exact(&mut b)?; Ok(b[0]) }
    fn u16(&mut self) -> Result<u16, String> { let mut b = [0u8; 2]; self.read_exact(&mut b)?; Ok(u16::from_le_bytes(b)) }
    fn u32(&mut self) -> Result<u32, String> { let mut b = [0u8; 4]; self.read_exact(&mut b)?; Ok(u32::from_le_bytes(b)) }
    fn u64(&mut self) -> Result<u64, String> { let mut b = [0u8; 8]; self.read_exact(&mut b)?; Ok(u64::from_le_bytes(b)) }
    fn string(&mut self) -> Result<String, String> {
        let len = self.u64()? as usize;
        let mut buf = vec![0u8; len];
        self.read_exact(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }
    fn skip_or_read_alignment(&mut self, vtype: u32, is_align: bool) -> Result<Option<usize>, String> {
        match vtype {
            0 | 1 | 7 => { let v = self.u8()?; Ok(is_align.then_some(v as usize)) }
            2 | 3 => { let v = self.u16()?; Ok(is_align.then_some(v as usize)) }
            4 | 5 => { let v = self.u32()?; Ok(is_align.then_some(v as usize)) }
            6 => { self.skip(4)?; Ok(None) }
            8 => { let len = self.u64()? as usize; self.skip(len)?; Ok(None) }
            10 | 11 => { let v = self.u64()?; Ok(is_align.then_some(v as usize)) }
            12 => { self.skip(8)?; Ok(None) }
            9 => {
                let etype = self.u32()?;
                let count = self.u64()? as usize;
                match etype {
                    0 | 1 | 7 => self.skip(count)?,
                    2 | 3 => self.skip(count * 2)?,
                    4 | 5 | 6 => self.skip(count * 4)?,
                    10 | 11 | 12 => self.skip(count * 8)?,
                    8 => {
                        for _ in 0..count {
                            let len = self.u64()? as usize;
                            self.skip(len)?;
                        }
                    }
                    _ => return Err(format!("Unsupported split GGUF array element type {etype}")),
                }
                Ok(None)
            }
            _ => Err(format!("Unsupported split GGUF value type {vtype}")),
        }
    }
}

impl GgufSplitMeta {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let path_buf = path.as_ref().to_path_buf();
        let f = std::fs::File::open(&path_buf)
            .map_err(|e| format!("Failed to open split GGUF {:?}: {e}", path_buf))?;
        let mut cur = StreamCursor::new(f);

        let mut magic = [0u8; 4];
        cur.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            return Err(format!("Invalid split GGUF magic in {:?}", path_buf));
        }
        let version = cur.u32()?;
        if version != 2 && version != 3 {
            return Err(format!("Unsupported split GGUF version: {version}"));
        }
        let tensor_count = cur.u64()? as usize;
        let kv_count = cur.u64()? as usize;

        let mut alignment = 32usize;
        for _ in 0..kv_count {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            if let Some(a) = cur.skip_or_read_alignment(vtype, key == "general.alignment")? {
                alignment = a;
            }
        }

        let mut raw_tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.string()?;
            let n_dims = cur.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.u64()?);
            }
            let type_id = cur.u32()?;
            let ggml_type = GgmlType::from_u32(type_id)
                .ok_or_else(|| format!("Unsupported GGML type {type_id} in split for {name}"))?;
            let rel_offset = cur.u64()?;
            raw_tensors.push((name, dims, ggml_type, rel_offset));
        }

        let rem = cur.pos % alignment;
        let tensor_data_offset = if rem == 0 {
            cur.pos as u64
        } else {
            (cur.pos + alignment - rem) as u64
        };

        let mut tensors = HashMap::with_capacity(tensor_count);
        for (name, dims, ggml_type, rel_offset) in raw_tensors {
            let ne0 = dims.first().copied().unwrap_or(1) as usize;
            let n_rows: usize = dims.iter().skip(1).map(|&d| d as usize).product::<usize>().max(1);
            let nbytes = n_rows.saturating_mul(ggml_type.row_bytes(ne0));
            let file_offset = tensor_data_offset + rel_offset;
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    rel_offset,
                    file_offset,
                    nbytes,
                    shard_idx: 0,
                },
            );
        }

        Ok(Self {
            path: path_buf,
            tensor_data_offset,
            tensors,
        })
    }
}
