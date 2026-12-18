//! Zero-dependency Vision / Multimodal Encoder (`mmproj` GGUF) for LumiServe-llm.
//!
//! Supports:
//! - Qwen3-VL / Qwen4-VL (`clip.projector_type = "qwen3vl_merger"`)
//! - Mistral / Pixtral / NemoChonk (`clip.projector_type = "pixtral"`)
//! - Layer-streamed GPU execution (~0 MiB persistent VRAM; streams weights 1 layer at a time!)
//! - Zero-crate image decoding:
//!   - Windows: native in-process GDI+ (`gdiplus.dll`) for JPEG/PNG/BMP/GIF/TIFF + pure-Rust PNG/BMP/PPM
//!   - Linux: pure-Rust PNG/BMP/PPM + optional `ffmpeg` / `python3` / `magick` fallback for JPEG/WebP
//! - Anti-aliased Catmull-Rom bicubic resizing (matching PIL `Image.BICUBIC`)
//! - LRU encoded-image cache (instant 0 ms reuse across multi-turn vision conversations!)

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::cuda::{CudaContext, GpuBuf};
use crate::gguf::GgufFile;
use crate::gpu_ops::GpuKernels;
use crate::quant::{GgmlType, dequantize_row};
use crate::tokenizer::Tokenizer;

/// Internal Private-Use-Area sentinel placed in formatted chat text where each image belongs.
pub const IMAGE_SENTINEL: &str = "\u{E000}LUMISERVE_IMG\u{E001}";

// ============================================================================
// 1. Public Multimodal Data Structures
// ============================================================================

#[derive(Debug, Clone)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>, // RGB8 row-major, len == width * height * 3
}

#[derive(Debug, Clone)]
pub struct EncodedImage {
    pub embeddings: Vec<f32>, // [n_tokens * proj_dim]
    pub n_tokens: usize,
    pub proj_dim: usize,
    pub grid_h: usize,        // merged visual grid height (rows)
    pub grid_w: usize,        // merged visual grid width (cols)
    pub content_hash: u64,
    pub orig_w: usize,
    pub orig_h: usize,
    pub resized_w: usize,
    pub resized_h: usize,
}

#[derive(Debug, Clone)]
pub struct ImageSpan {
    /// Start index in `prompt_tokens` where the first visual token embedding is injected
    pub start_idx: usize,
    /// Number of visual tokens in this contiguous span
    pub n_tokens: usize,
    /// Offset (in visual tokens) into `image.embeddings`
    pub emb_offset: usize,
    /// Encoded visual embeddings (`[image.n_tokens * dim]`)
    pub image: Arc<EncodedImage>,
}

/// Complete multimodal prompt payload ready for Qwen4 or NemoChonk prefill.
#[derive(Debug, Clone)]
pub struct MultimodalPrompt {
    pub tokens: Vec<u32>,
    /// Visual embedding spans mapped onto `tokens` (sorted, non-overlapping).
    /// For Qwen4: spans cover `<|image_pad|>` tokens between `<|vision_start|>` and `<|vision_end|>`.
    /// For Pixtral/NemoChonk: spans cover `[IMG]` tokens (skipping `[IMG_BREAK]` and `[IMG_END]`).
    pub image_spans: Vec<ImageSpan>,
    /// Optional per-token 3D M-RoPE coordinates `[t, y, x]` (len == tokens.len() when present).
    pub pos_3d: Option<Vec<[i32; 3]>>,
    /// Offset between 1D M-RoPE position after prompt and `tokens.len()`:
    /// `rope_pos(kv_pos) = kv_pos + mrope_pos_delta` for all subsequent decode tokens.
    pub mrope_pos_delta: i32,
    /// Ordered image hashes embedded in this prompt (used to validate prefix KV/GDN cache reuse!)
    pub image_hashes: Vec<(usize, u64)>, // (start_idx, content_hash)
}

impl MultimodalPrompt {
    pub fn text_only(tokens: Vec<u32>) -> Self {
        Self {
            tokens,
            image_spans: Vec::new(),
            pos_3d: None,
            mrope_pos_delta: 0,
            image_hashes: Vec::new(),
        }
    }

    /// Look up visual embedding override for token index `abs_pos` (if it belongs to an image span).
    #[inline]
    pub fn embedding_at(&self, abs_pos: usize) -> Option<&[f32]> {
        for sp in &self.image_spans {
            if abs_pos >= sp.start_idx && abs_pos < sp.start_idx + sp.n_tokens {
                let local = sp.emb_offset + (abs_pos - sp.start_idx);
                let d = sp.image.proj_dim;
                return Some(&sp.image.embeddings[local * d..(local + 1) * d]);
            }
        }
        None
    }

    pub fn has_images(&self) -> bool {
        !self.image_spans.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionProjectorType {
    Qwen3VlMerger,
    Pixtral,
}

#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub projector: VisionProjectorType,
    pub n_layers: usize,
    pub dim: usize,
    pub ffn_dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub image_size: usize,
    pub spatial_merge_size: usize,
    pub proj_dim: usize,
    pub ln_eps: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub use_gelu: bool,
    pub rope_freq_base: f32,
}

// ============================================================================
// 2. Base64 & Source Loading
// ============================================================================

pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            _ => return Err(format!("Invalid base64 byte 0x{b:02x}")),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

/// Load raw image bytes from a `data:...;base64,...` URI, `file://...` URI, local path, or raw base64.
pub fn load_image_bytes(source: &str) -> Result<Vec<u8>, String> {
    let s = source.trim();
    if s.is_empty() {
        return Err("Empty image source".into());
    }
    if let Some(rest) = s.strip_prefix("data:") {
        let comma = rest
            .find(',')
            .ok_or_else(|| "Malformed data: URI (missing ',')".to_string())?;
        let header = &rest[..comma];
        let payload = &rest[comma + 1..];
        if header.to_ascii_lowercase().contains(";base64") {
            return decode_base64(payload);
        }
        return Err("Unsupported non-base64 data: URI".into());
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        return Err(
            "Remote http(s):// image URLs are not fetched directly; send base64 data:image/... URIs or local file paths"
                .into(),
        );
    }
    if let Some(rest) = s.strip_prefix("file://") {
        #[cfg(windows)]
        let path_str = if rest.starts_with('/') && rest.len() >= 3 && rest.as_bytes()[2] == b':' {
            &rest[1..]
        } else {
            rest
        };
        #[cfg(not(windows))]
        let path_str = rest;
        return std::fs::read(path_str)
            .map_err(|e| format!("Failed to read image '{path_str}': {e}"));
    }
    // Check if it looks like an existing file path first
    let p = Path::new(s);
    if p.exists() {
        return std::fs::read(p).map_err(|e| format!("Failed to read image '{}': {e}", p.display()));
    }
    // Raw base64 fallback (common in some API clients)
    if s.len() > 64
        && (s.starts_with("/9j/")
            || s.starts_with("iVBOR")
            || s.starts_with("Qk")
            || s.starts_with("R0lGOD")
            || s.starts_with("UklGR"))
    {
        return decode_base64(s);
    }
    Err(format!("Image file not found or unsupported URI: '{}'", &s[..s.len().min(96)]))
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

// ============================================================================
// 3. Zero-Dependency Image Decoding (Windows GDI+ + Pure-Rust PNG/BMP/PPM)
// ============================================================================

/// Decode PNG, JPEG, BMP, GIF, TIFF, or PPM bytes into an RGB8 image.
pub fn decode_image_bytes(bytes: &[u8]) -> Result<RgbImage, String> {
    if bytes.len() < 4 {
        return Err("Image data too short".into());
    }
    // Fast pure-Rust PPM (P6)
    if bytes.starts_with(b"P6") {
        return decode_ppm(bytes);
    }
    // Fast pure-Rust uncompressed BMP
    if bytes.starts_with(b"BM") {
        if let Ok(img) = decode_bmp(bytes) {
            return Ok(img);
        }
    }
    // Windows native in-process GDI+ handles JPEG (baseline/progressive/CMYK), PNG, BMP, GIF, TIFF!
    #[cfg(windows)]
    {
        if let Ok(img) = decode_with_gdiplus(bytes) {
            return Ok(img);
        }
    }
    // Pure-Rust PNG decoder (cross-platform: works natively on Linux & Windows!)
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        return decode_png_pure(bytes);
    }
    // Unix fallback for JPEG/WebP/GIF via system helper if present
    #[cfg(unix)]
    {
        if let Ok(img) = decode_unix_fallback(bytes) {
            return Ok(img);
        }
    }
    Err("Unsupported or corrupted image format (supported: PNG, JPEG, BMP, GIF, TIFF, PPM)".into())
}

fn decode_ppm(bytes: &[u8]) -> Result<RgbImage, String> {
    let mut i = 2usize;
    let mut vals = [0usize; 3];
    let mut vi = 0usize;
    while vi < 3 && i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if start == i {
            return Err("Invalid PPM header".into());
        }
        let s = std::str::from_utf8(&bytes[start..i]).map_err(|_| "Bad PPM header")?;
        vals[vi] = s.parse().map_err(|_| "Bad PPM number")?;
        vi += 1;
    }
    if vi < 3 || i >= bytes.len() || vals[2] != 255 {
        return Err("Unsupported PPM (expected P6 maxval=255)".into());
    }
    i += 1; // single whitespace byte after maxval
    let (w, h) = (vals[0], vals[1]);
    let need = w.checked_mul(h).and_then(|n| n.checked_mul(3)).ok_or("PPM overflow")?;
    if bytes.len() < i + need {
        return Err("Truncated PPM pixel data".into());
    }
    Ok(RgbImage { width: w, height: h, data: bytes[i..i + need].to_vec() })
}

fn decode_bmp(bytes: &[u8]) -> Result<RgbImage, String> {
    if bytes.len() < 54 || &bytes[0..2] != b"BM" {
        return Err("Invalid BMP".into());
    }
    let data_off = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let width = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
    let height_raw = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    let compression = u32::from_le_bytes(bytes[30..34].try_into().unwrap());
    if width <= 0 || height_raw == 0 || (bpp != 24 && bpp != 32) || compression != 0 {
        return Err("Unsupported BMP variant".into());
    }
    let w = width as usize;
    let h = height_raw.unsigned_abs() as usize;
    let top_down = height_raw < 0;
    let bytes_pp = (bpp / 8) as usize;
    let row_stride = ((w * bytes_pp + 3) / 4) * 4;
    if data_off + row_stride * h > bytes.len() {
        return Err("Truncated BMP".into());
    }
    let mut data = vec![0u8; w * h * 3];
    for y in 0..h {
        let src_y = if top_down { y } else { h - 1 - y };
        let row = &bytes[data_off + src_y * row_stride..data_off + (src_y + 1) * row_stride];
        for x in 0..w {
            let sp = x * bytes_pp;
            let dp = (y * w + x) * 3;
            let (b, g, r) = (row[sp], row[sp + 1], row[sp + 2]);
            if bytes_pp == 4 {
                let a = row[sp + 3] as u16;
                data[dp] = ((r as u16 * a + 255 * (255 - a) + 127) / 255) as u8;
                data[dp + 1] = ((g as u16 * a + 255 * (255 - a) + 127) / 255) as u8;
                data[dp + 2] = ((b as u16 * a + 255 * (255 - a) + 127) / 255) as u8;
            } else {
                data[dp] = r;
                data[dp + 1] = g;
                data[dp + 2] = b;
            }
        }
    }
    Ok(RgbImage { width: w, height: h, data })
}

#[cfg(windows)]
fn decode_with_gdiplus(bytes: &[u8]) -> Result<RgbImage, String> {
    use std::sync::OnceLock;

    #[repr(C)]
    struct GdiplusStartupInput {
        version: u32,
        debug_event_callback: *mut c_void,
        suppress_background_thread: i32,
        suppress_external_codecs: i32,
    }

    #[repr(C)]
    struct GpRect {
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    }

    #[repr(C)]
    struct BitmapData {
        width: u32,
        height: u32,
        stride: i32,
        pixel_format: i32,
        scan0: *mut u8,
        reserved: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalAlloc(u_flags: u32, dw_bytes: usize) -> *mut c_void;
        fn GlobalLock(h_mem: *mut c_void) -> *mut u8;
        fn GlobalUnlock(h_mem: *mut c_void) -> i32;
        fn GlobalFree(h_mem: *mut c_void) -> *mut c_void;
    }

    #[link(name = "ole32")]
    unsafe extern "system" {
        fn CreateStreamOnHGlobal(
            h_global: *mut c_void,
            f_delete_on_release: i32,
            ppstm: *mut *mut c_void,
        ) -> i32;
    }

    #[link(name = "gdiplus")]
    unsafe extern "system" {
        fn GdiplusStartup(
            token: *mut usize,
            input: *const GdiplusStartupInput,
            output: *mut c_void,
        ) -> i32;
        fn GdipCreateBitmapFromStream(stream: *mut c_void, bitmap: *mut *mut c_void) -> i32;
        fn GdipGetImageWidth(image: *mut c_void, width: *mut u32) -> i32;
        fn GdipGetImageHeight(image: *mut c_void, height: *mut u32) -> i32;
        fn GdipBitmapLockBits(
            bitmap: *mut c_void,
            rect: *const GpRect,
            flags: u32,
            format: i32,
            locked: *mut BitmapData,
        ) -> i32;
        fn GdipBitmapUnlockBits(bitmap: *mut c_void, locked: *mut BitmapData) -> i32;
        fn GdipDisposeImage(image: *mut c_void) -> i32;
    }

    static GDIPLUS_INIT: OnceLock<Result<usize, String>> = OnceLock::new();
    let init_res = GDIPLUS_INIT.get_or_init(|| unsafe {
        let mut token: usize = 0;
        let inp = GdiplusStartupInput {
            version: 1,
            debug_event_callback: std::ptr::null_mut(),
            suppress_background_thread: 0,
            suppress_external_codecs: 0,
        };
        let st = GdiplusStartup(&mut token, &inp, std::ptr::null_mut());
        if st == 0 { Ok(token) } else { Err(format!("GdiplusStartup failed: {st}")) }
    });
    if let Err(e) = init_res {
        return Err(e.clone());
    }

    const GMEM_MOVEABLE: u32 = 0x0002;
    const IMAGE_LOCK_MODE_READ: u32 = 1;
    const PIXEL_FORMAT_32BPP_ARGB: i32 = 0x0026_200A;

    unsafe {
        let hmem = GlobalAlloc(GMEM_MOVEABLE, bytes.len());
        if hmem.is_null() {
            return Err("GlobalAlloc failed".into());
        }
        let dst = GlobalLock(hmem);
        if dst.is_null() {
            GlobalFree(hmem);
            return Err("GlobalLock failed".into());
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        GlobalUnlock(hmem);

        let mut istream: *mut c_void = std::ptr::null_mut();
        let hr = CreateStreamOnHGlobal(hmem, 1, &mut istream);
        if hr < 0 || istream.is_null() {
            GlobalFree(hmem);
            return Err(format!("CreateStreamOnHGlobal failed: 0x{:08x}", hr as u32));
        }

        let mut bitmap: *mut c_void = std::ptr::null_mut();
        let st = GdipCreateBitmapFromStream(istream, &mut bitmap);

        // Release COM IStream (vtable index 2 = IUnknown::Release)
        let vtbl = *(istream as *const *const usize);
        let release_fn: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(*vtbl.add(2));
        release_fn(istream);

        if st != 0 || bitmap.is_null() {
            return Err(format!("GdipCreateBitmapFromStream failed: {st}"));
        }

        let (mut w, mut h) = (0u32, 0u32);
        let st_w = GdipGetImageWidth(bitmap, &mut w);
        let st_h = GdipGetImageHeight(bitmap, &mut h);
        if st_w != 0 || st_h != 0 || w == 0 || h == 0 || w > 16384 || h > 16384 {
            GdipDisposeImage(bitmap);
            return Err(format!("Invalid GDI+ image dims: {w}x{h}"));
        }

        let rect = GpRect { x: 0, y: 0, w: w as i32, h: h as i32 };
        let mut bd = BitmapData {
            width: 0,
            height: 0,
            stride: 0,
            pixel_format: 0,
            scan0: std::ptr::null_mut(),
            reserved: 0,
        };
        let st_lock = GdipBitmapLockBits(
            bitmap,
            &rect,
            IMAGE_LOCK_MODE_READ,
            PIXEL_FORMAT_32BPP_ARGB,
            &mut bd,
        );
        if st_lock != 0 || bd.scan0.is_null() {
            GdipDisposeImage(bitmap);
            return Err(format!("GdipBitmapLockBits failed: {st_lock}"));
        }

        let wu = w as usize;
        let hu = h as usize;
        let mut out = vec![0u8; wu * hu * 3];
        for y in 0..hu {
            let row_ptr = bd.scan0.offset((y as isize) * (bd.stride as isize));
            for x in 0..wu {
                let p = row_ptr.add(x * 4);
                let b = *p as u16;
                let g = *p.add(1) as u16;
                let r = *p.add(2) as u16;
                let a = *p.add(3) as u16;
                let di = (y * wu + x) * 3;
                if a == 255 {
                    out[di] = r as u8;
                    out[di + 1] = g as u8;
                    out[di + 2] = b as u8;
                } else {
                    // Composite alpha over white background (matches standard VLM PIL RGB conversion)
                    out[di] = ((r * a + 255 * (255 - a) + 127) / 255) as u8;
                    out[di + 1] = ((g * a + 255 * (255 - a) + 127) / 255) as u8;
                    out[di + 2] = ((b * a + 255 * (255 - a) + 127) / 255) as u8;
                }
            }
        }
        GdipBitmapUnlockBits(bitmap, &mut bd);
        GdipDisposeImage(bitmap);
        Ok(RgbImage { width: wu, height: hu, data: out })
    }
}

#[cfg(unix)]
fn decode_unix_fallback(bytes: &[u8]) -> Result<RgbImage, String> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    // Try ffmpeg first (fast, supports JPEG/WebP/GIF/PNG/TIFF), then ImageMagick `convert`/`magick`
    for &(prog, args) in &[
        ("ffmpeg", &["-loglevel", "error", "-i", "pipe:0", "-f", "image2pipe", "-vcodec", "ppm", "pipe:1"][..]),
        ("magick", &["-", "ppm:-"][..]),
        ("convert", &["-", "ppm:-"][..]),
    ] {
        if let Ok(mut child) = Command::new(prog)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(bytes);
            }
            if let Ok(output) = child.wait_with_output() {
                if output.status.success() {
                    if let Ok(img) = decode_ppm(&output.stdout) {
                        return Ok(img);
                    }
                }
            }
        }
    }
    Err("No Unix image decoder helper found for non-PNG/BMP image (install ffmpeg or ImageMagick)".into())
}

// ---------- Pure-Rust PNG Decoder (RFC 1951 DEFLATE + PNG scanline unfilter) ----------

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, byte_pos: 0, bit_buf: 0, bit_cnt: 0 }
    }
    fn ensure(&mut self, n: u32) -> Result<(), String> {
        while self.bit_cnt < n {
            if self.byte_pos >= self.data.len() {
                return Err("DEFLATE unexpected EOF".into());
            }
            self.bit_buf |= (self.data[self.byte_pos] as u32) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let val = self.bit_buf & ((1u32 << n) - 1);
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }
    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }
    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8)?;
        let hi = self.read_bits(8)?;
        Ok((lo | (hi << 8)) as u16)
    }
}

struct HuffTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return Err("Invalid Huffman code length".into());
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for b in 1..16 {
            offsets[b] = total;
            total += counts[b];
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[l as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[l as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..16 {
            code |= br.read_bits(1)? as i32;
            let cnt = self.counts[len] as i32;
            if code - cnt < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += cnt;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        Err("Invalid Huffman code in DEFLATE stream".into())
    }
}

fn inflate_zlib(zlib: &[u8]) -> Result<Vec<u8>, String> {
    if zlib.len() < 6 {
        return Err("Truncated zlib stream".into());
    }
    let cmf = zlib[0];
    let flg = zlib[1];
    if (cmf & 0x0F) != 8 || (((cmf as u16) * 256 + (flg as u16)) % 31) != 0 {
        return Err("Invalid zlib header".into());
    }
    let mut start = 2usize;
    if (flg & 0x20) != 0 {
        start += 4;
    }
    let mut br = BitReader::new(&zlib[start..]);
    let mut out = Vec::new();

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        if btype == 0 {
            let len = br.read_u16_aligned()? as usize;
            let nlen = br.read_u16_aligned()?;
            if (len as u16) != !nlen {
                return Err("Corrupt stored DEFLATE block".into());
            }
            for _ in 0..len {
                out.push(br.read_bits(8)? as u8);
            }
        } else if btype == 1 || btype == 2 {
            let (lit_tree, dist_tree) = if btype == 1 {
                let mut lit_len = [0u8; 288];
                lit_len[0..144].fill(8);
                lit_len[144..256].fill(9);
                lit_len[256..280].fill(7);
                lit_len[280..288].fill(8);
                let dist_len = [5u8; 32];
                (HuffTree::from_lengths(&lit_len)?, HuffTree::from_lengths(&dist_len)?)
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let cl_tree = HuffTree::from_lengths(&cl_lens)?;
                let mut lens = Vec::with_capacity(hlit + hdist);
                while lens.len() < hlit + hdist {
                    let sym = cl_tree.decode(&mut br)?;
                    match sym {
                        0..=15 => lens.push(sym as u8),
                        16 => {
                            let rep = br.read_bits(2)? as usize + 3;
                            let prev = *lens.last().ok_or("DEFLATE repeat with empty prev")?;
                            lens.resize(lens.len() + rep, prev);
                        }
                        17 => {
                            let rep = br.read_bits(3)? as usize + 3;
                            lens.resize(lens.len() + rep, 0);
                        }
                        18 => {
                            let rep = br.read_bits(7)? as usize + 11;
                            lens.resize(lens.len() + rep, 0);
                        }
                        _ => return Err("Bad code-length symbol".into()),
                    }
                }
                (
                    HuffTree::from_lengths(&lens[..hlit])?,
                    HuffTree::from_lengths(&lens[hlit..hlit + hdist])?,
                )
            };

            loop {
                let sym = lit_tree.decode(&mut br)? as usize;
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let li = sym - 257;
                    if li >= LEN_BASE.len() {
                        return Err("Invalid DEFLATE length code".into());
                    }
                    let length = LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li] as u32)? as usize;
                    let di = dist_tree.decode(&mut br)? as usize;
                    if di >= DIST_BASE.len() {
                        return Err("Invalid DEFLATE dist code".into());
                    }
                    let dist = DIST_BASE[di] as usize + br.read_bits(DIST_EXTRA[di] as u32)? as usize;
                    if dist == 0 || dist > out.len() {
                        return Err("Invalid DEFLATE back-reference distance".into());
                    }
                    for _ in 0..length {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                }
            }
        } else {
            return Err("Invalid DEFLATE block type 3".into());
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let (ai, bi, ci) = (a as i32, b as i32, c as i32);
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
}

pub fn decode_png_pure(bytes: &[u8]) -> Result<RgbImage, String> {
    if bytes.len() < 33 || &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("Invalid PNG signature".into());
    }
    let mut pos = 8usize;
    let (mut w, mut h) = (0usize, 0usize);
    let (mut bit_depth, mut color_type, mut interlace) = (0u8, 0u8, 0u8);
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start + len;
        if data_end + 4 > bytes.len() {
            break;
        }
        let chunk = &bytes[data_start..data_end];
        match ctype {
            b"IHDR" if chunk.len() >= 13 => {
                w = u32::from_be_bytes(chunk[0..4].try_into().unwrap()) as usize;
                h = u32::from_be_bytes(chunk[4..8].try_into().unwrap()) as usize;
                bit_depth = chunk[8];
                color_type = chunk[9];
                interlace = chunk[12];
            }
            b"PLTE" => {
                for rgb in chunk.chunks_exact(3) {
                    palette.push([rgb[0], rgb[1], rgb[2]]);
                }
            }
            b"tRNS" => {
                trns.extend_from_slice(chunk);
            }
            b"IDAT" => idat.extend_from_slice(chunk),
            b"IEND" => break,
            _ => {}
        }
        pos = data_end + 4;
    }

    if w == 0 || h == 0 || bit_depth != 8 || interlace != 0 {
        return Err(format!(
            "Unsupported pure-Rust PNG parameters: {w}x{h} depth={bit_depth} color={color_type} interlace={interlace}"
        ));
    }
    let bpp = match color_type {
        0 => 1usize, // Gray
        2 => 3usize, // RGB
        3 => 1usize, // Indexed
        4 => 2usize, // Gray+Alpha
        6 => 4usize, // RGBA
        _ => return Err(format!("Unsupported PNG color type {color_type}")),
    };
    let raw = inflate_zlib(&idat)?;
    let stride = w * bpp;
    if raw.len() < h * (stride + 1) {
        return Err("Truncated PNG inflated data".into());
    }
    let mut prev = vec![0u8; stride];
    let mut cur = vec![0u8; stride];
    let mut rgb_out = vec![0u8; w * h * 3];

    for y in 0..h {
        let row_in = &raw[y * (stride + 1)..(y + 1) * (stride + 1)];
        let filt = row_in[0];
        let src = &row_in[1..];
        for i in 0..stride {
            let x = src[i];
            let a = if i >= bpp { cur[i - bpp] } else { 0 };
            let b = prev[i];
            let c = if i >= bpp { prev[i - bpp] } else { 0 };
            cur[i] = match filt {
                0 => x,
                1 => x.wrapping_add(a),
                2 => x.wrapping_add(b),
                3 => x.wrapping_add(((a as u16 + b as u16) >> 1) as u8),
                4 => x.wrapping_add(paeth_predictor(a, b, c)),
                _ => return Err(format!("Invalid PNG filter type {filt}")),
            };
        }
        for x in 0..w {
            let di = (y * w + x) * 3;
            match color_type {
                0 => {
                    let g = cur[x];
                    rgb_out[di] = g;
                    rgb_out[di + 1] = g;
                    rgb_out[di + 2] = g;
                }
                2 => {
                    let si = x * 3;
                    rgb_out[di] = cur[si];
                    rgb_out[di + 1] = cur[si + 1];
                    rgb_out[di + 2] = cur[si + 2];
                }
                3 => {
                    let idx = cur[x] as usize;
                    let [r, g, b] = palette.get(idx).copied().unwrap_or([0, 0, 0]);
                    let a = trns.get(idx).copied().unwrap_or(255) as u16;
                    rgb_out[di] = ((r as u16 * a + 255 * (255 - a) + 127) / 255) as u8;
                    rgb_out[di + 1] = ((g as u16 * a + 255 * (255 - a) + 127) / 255) as u8;
                    rgb_out[di + 2] = ((b as u16 * a + 255 * (255 - a) + 127) / 255) as u8;
                }
                4 => {
                    let g = cur[x * 2] as u16;
                    let a = cur[x * 2 + 1] as u16;
                    let v = ((g * a + 255 * (255 - a) + 127) / 255) as u8;
                    rgb_out[di] = v;
                    rgb_out[di + 1] = v;
                    rgb_out[di + 2] = v;
                }
                6 => {
                    let si = x * 4;
                    let a = cur[si + 3] as u16;
                    rgb_out[di] = ((cur[si] as u16 * a + 255 * (255 - a) + 127) / 255) as u8;
                    rgb_out[di + 1] = ((cur[si + 1] as u16 * a + 255 * (255 - a) + 127) / 255) as u8;
                    rgb_out[di + 2] = ((cur[si + 2] as u16 * a + 255 * (255 - a) + 127) / 255) as u8;
                }
                _ => unreachable!(),
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    Ok(RgbImage { width: w, height: h, data: rgb_out })
}

// ============================================================================
// 4. Anti-Aliased Catmull-Rom Bicubic Resizer & Smart Resolution Calculator
// ============================================================================

#[inline]
fn cubic_weight(x: f32) -> f32 {
    let ax = x.abs();
    if ax < 1.0 {
        (1.5 * ax - 2.5) * ax * ax + 1.0
    } else if ax < 2.0 {
        ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
    } else {
        0.0
    }
}

/// Separable anti-aliased Catmull-Rom bicubic resize (matches Pillow `Image.BICUBIC`).
pub fn resize_bicubic(img: &RgbImage, dst_w: usize, dst_h: usize) -> RgbImage {
    if img.width == dst_w && img.height == dst_h {
        return img.clone();
    }
    let src_w = img.width;
    let src_h = img.height;

    // Horizontal pass: [src_h, src_w, 3] -> [src_h, dst_w, 3] (f32)
    let mut tmp = vec![0.0f32; src_h * dst_w * 3];
    let scale_x = src_w as f32 / dst_w as f32;
    let filter_scale_x = scale_x.max(1.0);
    let support_x = 2.0 * filter_scale_x;

    let mut x_taps: Vec<(usize, usize, Vec<f32>)> = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let center = (dx as f32 + 0.5) * scale_x - 0.5;
        let left = (center - support_x).ceil().max(0.0) as usize;
        let right = (center + support_x).floor().min((src_w - 1) as f32).max(0.0) as usize;
        let mut weights = Vec::with_capacity(right.saturating_sub(left) + 1);
        let mut wsum = 0.0f32;
        for sx in left..=right {
            let w = cubic_weight((sx as f32 - center) / filter_scale_x);
            weights.push(w);
            wsum += w;
        }
        if wsum.abs() > 1e-8 {
            for w in &mut weights {
                *w /= wsum;
            }
        }
        x_taps.push((left, right, weights));
    }

    for sy in 0..src_h {
        let srow = &img.data[sy * src_w * 3..(sy + 1) * src_w * 3];
        let drow = &mut tmp[sy * dst_w * 3..(sy + 1) * dst_w * 3];
        for (dx, (left, right, weights)) in x_taps.iter().enumerate() {
            let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
            for (k, sx) in (*left..=*right).enumerate() {
                let w = weights[k];
                r += srow[sx * 3] as f32 * w;
                g += srow[sx * 3 + 1] as f32 * w;
                b += srow[sx * 3 + 2] as f32 * w;
            }
            drow[dx * 3] = r;
            drow[dx * 3 + 1] = g;
            drow[dx * 3 + 2] = b;
        }
    }

    // Vertical pass: [src_h, dst_w, 3] -> [dst_h, dst_w, 3] (u8)
    let mut out = vec![0u8; dst_w * dst_h * 3];
    let scale_y = src_h as f32 / dst_h as f32;
    let filter_scale_y = scale_y.max(1.0);
    let support_y = 2.0 * filter_scale_y;

    for dy in 0..dst_h {
        let center = (dy as f32 + 0.5) * scale_y - 0.5;
        let top = (center - support_y).ceil().max(0.0) as usize;
        let bot = (center + support_y).floor().min((src_h - 1) as f32).max(0.0) as usize;
        let mut weights = Vec::with_capacity(bot.saturating_sub(top) + 1);
        let mut wsum = 0.0f32;
        for sy in top..=bot {
            let w = cubic_weight((sy as f32 - center) / filter_scale_y);
            weights.push(w);
            wsum += w;
        }
        if wsum.abs() > 1e-8 {
            for w in &mut weights {
                *w /= wsum;
            }
        }
        let drow = &mut out[dy * dst_w * 3..(dy + 1) * dst_w * 3];
        for dx in 0..dst_w {
            let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
            for (k, sy) in (top..=bot).enumerate() {
                let w = weights[k];
                let sp = (sy * dst_w + dx) * 3;
                r += tmp[sp] * w;
                g += tmp[sp + 1] * w;
                b += tmp[sp + 2] * w;
            }
            drow[dx * 3] = r.round().clamp(0.0, 255.0) as u8;
            drow[dx * 3 + 1] = g.round().clamp(0.0, 255.0) as u8;
            drow[dx * 3 + 2] = b.round().clamp(0.0, 255.0) as u8;
        }
    }

    RgbImage { width: dst_w, height: dst_h, data: out }
}

/// Compute aspect-preserving target `(new_w, new_h)` rounded to multiples of `factor`
/// (`patch_size * spatial_merge_size`) such that merged token count `<= max_tokens`.
pub fn smart_resize_dims(
    orig_w: usize,
    orig_h: usize,
    factor: usize,
    min_tokens: usize,
    max_tokens: usize,
) -> (usize, usize) {
    let f = factor.max(1);
    let max_tok = max_tokens.max(1);
    let min_tok = min_tokens.min(max_tok).max(1);
    let max_pixels = (max_tok * f * f) as f64;
    let min_pixels = (min_tok * f * f) as f64;

    let mut h_bar = ((orig_h as f64 / f as f64).round() as usize).max(1) * f;
    let mut w_bar = ((orig_w as f64 / f as f64).round() as usize).max(1) * f;

    if (h_bar * w_bar) as f64 > max_pixels {
        let beta = ((orig_h as f64 * orig_w as f64) / max_pixels).sqrt();
        h_bar = ((orig_h as f64 / beta / f as f64).floor() as usize).max(1) * f;
        w_bar = ((orig_w as f64 / beta / f as f64).floor() as usize).max(1) * f;
        while (h_bar / f) * (w_bar / f) > max_tok {
            if h_bar >= w_bar && h_bar > f {
                h_bar -= f;
            } else if w_bar > f {
                w_bar -= f;
            } else {
                break;
            }
        }
    } else if ((h_bar * w_bar) as f64) < min_pixels {
        let beta = (min_pixels / (orig_h as f64 * orig_w as f64).max(1.0)).sqrt();
        h_bar = ((orig_h as f64 * beta / f as f64).ceil() as usize).max(1) * f;
        w_bar = ((orig_w as f64 * beta / f as f64).ceil() as usize).max(1) * f;
        while (h_bar / f) * (w_bar / f) > max_tok {
            if h_bar >= w_bar && h_bar > f {
                h_bar -= f;
            } else if w_bar > f {
                w_bar -= f;
            } else {
                break;
            }
        }
    }
    (w_bar, h_bar)
}

// ============================================================================
// 5. Auto-Discovery & Layer-Streamed GPU VisionEncoder
// ============================================================================

/// Auto-discover an `mmproj*.gguf` file next to the main model GGUF if `--mmproj` wasn't passed.
pub fn auto_find_mmproj(model_path: &Path, explicit: Option<&str>, disable_auto: bool) -> Option<PathBuf> {
    if let Some(p) = explicit {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
        return None;
    }
    if disable_auto {
        return None;
    }
    let parent = model_path.parent()?;
    let entries = std::fs::read_dir(parent).ok()?;
    let mut candidates: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("gguf"))
                    .unwrap_or(false)
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.to_ascii_lowercase().contains("mmproj"))
                    .unwrap_or(false)
        })
        .collect();
    candidates.sort();
    // Prefer BF16 / F16 over quantized mmproj if multiple exist
    if let Some(pref) = candidates.iter().find(|p| {
        let n = p.file_name().unwrap_or_default().to_string_lossy().to_ascii_lowercase();
        n.contains("bf16") || n.contains("f16")
    }) {
        return Some(pref.clone());
    }
    candidates.into_iter().next()
}

/// RAII wrapper around temporary GPU buffers allocated during `encode_image()` so peak VRAM returns
/// to 0 MiB as soon as encoding finishes (even on error!).
struct TempGpuBuf<'a> {
    ctx: &'a CudaContext,
    buf: GpuBuf,
}

impl<'a> TempGpuBuf<'a> {
    fn alloc(ctx: &'a CudaContext, bytes: usize) -> Result<Self, String> {
        Ok(Self { ctx, buf: GpuBuf::alloc(ctx, bytes.max(64))? })
    }
    fn ptr(&self) -> u64 {
        self.buf.ptr
    }
}

impl<'a> Drop for TempGpuBuf<'a> {
    fn drop(&mut self) {
        self.buf.free_with(self.ctx);
    }
}

pub struct VisionEncoder {
    pub gguf: GgufFile,
    pub cfg: VisionConfig,
    pub cuda: Arc<CudaContext>,
    pub kernels: Arc<GpuKernels>,
    pub default_max_tokens: usize,
    // Pre-extracted small CPU tensors (0 MiB GPU VRAM!)
    patch_w_f32: Vec<f32>,          // [dim, 3 * ps * ps] (for Qwen3-VL: pre-summed w0 + w1!)
    patch_b_f32: Option<Vec<f32>>,  // [dim]
    pos_emb_f32: Option<Vec<f32>>,  // [grid * grid, dim]
    pos_emb_grid: usize,            // e.g. 48
    // LRU cache of recently encoded images (key = content_hash ^ max_tokens)
    cache: Vec<(u64, Arc<EncodedImage>)>,
}

fn read_tensor_as_f32(g: &GgufFile, name: &str) -> Result<Vec<f32>, String> {
    let info = g.tensor(name)?;
    let raw = g.tensor_bytes(info);
    let n: usize = info.dims.iter().map(|&d| d as usize).product();
    let mut out = vec![0.0f32; n];
    if info.ggml_type == GgmlType::F32 {
        let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
        dst.copy_from_slice(&raw[..n * 4]);
    } else {
        dequantize_row(info.ggml_type, raw, &mut out);
    }
    Ok(out)
}

impl VisionEncoder {
    pub fn load<P: AsRef<Path>>(
        path: P,
        expected_proj_dim: usize,
        default_max_tokens: usize,
        cuda: Arc<CudaContext>,
        kernels: Arc<GpuKernels>,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let gguf = GgufFile::open(&path)?;
        let arch = gguf.arch();
        if arch != "clip" {
            return Err(format!("Expected mmproj GGUF architecture 'clip', got '{arch}'"));
        }
        let proj_str = gguf
            .get_str("clip.projector_type")
            .ok_or("mmproj missing clip.projector_type")?;
        let projector = match proj_str {
            "qwen3vl_merger" | "qwen2.5vl_merger" | "qwen2vl_merger" => VisionProjectorType::Qwen3VlMerger,
            "pixtral" => VisionProjectorType::Pixtral,
            other => {
                return Err(format!(
                    "Unsupported mmproj projector_type '{other}' (supported: qwen3vl_merger, pixtral)"
                ));
            }
        };

        let n_layers = gguf
            .get_u32("clip.vision.block_count")
            .ok_or("mmproj missing clip.vision.block_count")? as usize;
        let dim = gguf
            .get_u32("clip.vision.embedding_length")
            .ok_or("mmproj missing clip.vision.embedding_length")? as usize;
        let ffn_dim = gguf
            .get_u32("clip.vision.feed_forward_length")
            .ok_or("mmproj missing clip.vision.feed_forward_length")? as usize;
        let n_heads = gguf
            .get_u32("clip.vision.attention.head_count")
            .ok_or("mmproj missing clip.vision.attention.head_count")? as usize;
        let head_dim = dim / n_heads;
        let patch_size = gguf.get_u32("clip.vision.patch_size").unwrap_or(16) as usize;
        let image_size = gguf.get_u32("clip.vision.image_size").unwrap_or(768) as usize;
        let spatial_merge_size = gguf
            .get_u32("clip.vision.spatial_merge_size")
            .unwrap_or(if projector == VisionProjectorType::Qwen3VlMerger { 2 } else { 1 })
            as usize;
        let proj_dim = gguf
            .get_u32("clip.vision.projection_dim")
            .unwrap_or(expected_proj_dim as u32) as usize;
        if expected_proj_dim > 0 && proj_dim != expected_proj_dim {
            return Err(format!(
                "mmproj projection_dim ({proj_dim}) does not match model embedding dim ({expected_proj_dim})"
            ));
        }
        let ln_eps = gguf
            .get_f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(1e-6);
        let mean_v = gguf
            .get_f32_arr("clip.vision.image_mean")
            .unwrap_or_else(|| vec![0.5, 0.5, 0.5]);
        let std_v = gguf
            .get_f32_arr("clip.vision.image_std")
            .unwrap_or_else(|| vec![0.5, 0.5, 0.5]);
        let image_mean = [
            mean_v.first().copied().unwrap_or(0.5),
            mean_v.get(1).copied().unwrap_or(0.5),
            mean_v.get(2).copied().unwrap_or(0.5),
        ];
        let image_std = [
            std_v.first().copied().unwrap_or(0.5),
            std_v.get(1).copied().unwrap_or(0.5),
            std_v.get(2).copied().unwrap_or(0.5),
        ];
        let use_gelu = gguf.get_bool("clip.use_gelu").unwrap_or(true);
        let rope_freq_base = gguf.get_f32("clip.vision.rope.freq_base").unwrap_or(10_000.0);

        // Pre-extract patch embedding weights (for Qwen3-VL Conv3D temporal kernel=2, sum w0 + w1!)
        let mut patch_w_f32 = read_tensor_as_f32(&gguf, "v.patch_embd.weight")?;
        if gguf.has_tensor("v.patch_embd.weight.1") {
            let w1 = read_tensor_as_f32(&gguf, "v.patch_embd.weight.1")?;
            if w1.len() == patch_w_f32.len() {
                for (a, b) in patch_w_f32.iter_mut().zip(w1.iter()) {
                    *a += *b;
                }
            }
        }
        let patch_b_f32 = if gguf.has_tensor("v.patch_embd.bias") {
            Some(read_tensor_as_f32(&gguf, "v.patch_embd.bias")?)
        } else {
            None
        };
        let (pos_emb_f32, pos_emb_grid) = if gguf.has_tensor("v.position_embd.weight") {
            let pe = read_tensor_as_f32(&gguf, "v.position_embd.weight")?;
            let rows = pe.len() / dim;
            let grid = (rows as f64).sqrt().round() as usize;
            (Some(pe), grid)
        } else {
            (None, 0)
        };

        let cfg = VisionConfig {
            projector,
            n_layers,
            dim,
            ffn_dim,
            n_heads,
            head_dim,
            patch_size,
            image_size,
            spatial_merge_size,
            proj_dim,
            ln_eps,
            image_mean,
            image_std,
            use_gelu,
            rope_freq_base,
        };

        eprintln!(
            "[vision] Loaded {} in {:.2}s | proj={} | ViT L={} D={} H={} (HD={}) FFN={} patch={} merge={} -> out={} | 0 MiB persistent VRAM",
            path.as_ref().file_name().unwrap_or_default().to_string_lossy(),
            t0.elapsed().as_secs_f64(),
            proj_str,
            cfg.n_layers,
            cfg.dim,
            cfg.n_heads,
            cfg.head_dim,
            cfg.ffn_dim,
            cfg.patch_size,
            cfg.spatial_merge_size,
            cfg.proj_dim,
        );

        Ok(Self {
            gguf,
            cfg,
            cuda,
            kernels,
            default_max_tokens: default_max_tokens.max(16),
            patch_w_f32,
            patch_b_f32,
            pos_emb_f32,
            pos_emb_grid,
            cache: Vec::new(),
        })
    }

    /// Encode raw image bytes (PNG/JPEG/BMP/GIF/TIFF/PPM) or reuse cached embeddings.
    pub fn encode_bytes(&mut self, bytes: &[u8], max_tokens_override: Option<usize>) -> Result<Arc<EncodedImage>, String> {
        let max_tok = max_tokens_override.unwrap_or(self.default_max_tokens).max(16);
        let key = fnv1a_64(bytes) ^ ((max_tok as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        if let Some(pos) = self.cache.iter().position(|(k, _)| *k == key) {
            let entry = self.cache.remove(pos);
            self.cache.push(entry);
            return Ok(Arc::clone(&self.cache.last().unwrap().1));
        }

        let img = decode_image_bytes(bytes)?;
        let enc = Arc::new(self.encode_image(&img, max_tok, key)?);
        if self.cache.len() >= 16 {
            self.cache.remove(0);
        }
        self.cache.push((key, Arc::clone(&enc)));
        Ok(enc)
    }

    /// Upload a weight tensor from mmap to reusable GPU buffer `d_w`, returning `(GgmlType, n_rows, n_cols)`.
    /// Supports BF16/F16/F32 zero-copy H2D; automatically dequantizes any quantized mmproj tensor to F32!
    fn upload_weight(&self, name: &str, d_w: &TempGpuBuf<'_>) -> Result<(GgmlType, usize, usize), String> {
        let info = self.gguf.tensor(name)?;
        let cols = info.dims[0] as usize;
        let rows = if info.dims.len() >= 2 { info.dims[1] as usize } else { 1 };
        let stream = self.cuda.compute_stream;
        match info.ggml_type {
            GgmlType::BF16 | GgmlType::F16 | GgmlType::F32 => {
                let raw = self.gguf.tensor_bytes(info);
                self.cuda.h2d_async(d_w.ptr(), raw.as_ptr(), raw.len(), stream)?;
                Ok((info.ggml_type, rows, cols))
            }
            _ => {
                let f32_w = read_tensor_as_f32(&self.gguf, name)?;
                self.cuda.h2d_async(d_w.ptr(), f32_w.as_ptr() as *const u8, f32_w.len() * 4, stream)?;
                self.cuda.sync_stream(stream)?;
                Ok((GgmlType::F32, rows, cols))
            }
        }
    }

    fn upload_f32_opt(&self, name: &str, d_dst: &TempGpuBuf<'_>) -> Result<u64, String> {
        let Ok(info) = self.gguf.tensor(name) else {
            return Ok(0);
        };
        if info.ggml_type == GgmlType::F32 {
            let raw = self.gguf.tensor_bytes(info);
            self.cuda.h2d_async(d_dst.ptr(), raw.as_ptr(), raw.len(), self.cuda.compute_stream)?;
            return Ok(d_dst.ptr());
        }
        let v = read_tensor_as_f32(&self.gguf, name)?;
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        self.cuda.h2d(d_dst.ptr(), bytes)?;
        Ok(d_dst.ptr())
    }

    /// Encode a decoded `RgbImage` on GPU using layer-streamed execution (~120 MiB temporary VRAM).
    pub fn encode_image(
        &self,
        img: &RgbImage,
        max_tokens: usize,
        content_hash: u64,
    ) -> Result<EncodedImage, String> {
        match self.cfg.projector {
            VisionProjectorType::Qwen3VlMerger => self.encode_qwen3vl(img, max_tokens, content_hash),
            VisionProjectorType::Pixtral => self.encode_pixtral(img, max_tokens, content_hash),
        }
    }

    /// Bilinear interpolation of Qwen3-VL / Qwen4-VL 2D absolute position embeddings (`align_corners=True`).
    fn interpolate_pos_emb(&self, gh: usize, gw: usize, pos_yx: &[i32]) -> Vec<f32> {
        let dim = self.cfg.dim;
        let n_patches = pos_yx.len() / 2;
        let mut out = vec![0.0f32; n_patches * dim];
        let Some(ref table) = self.pos_emb_f32 else {
            return out;
        };
        let ng = self.pos_emb_grid;
        if ng == 0 {
            return out;
        }
        for m in 0..n_patches {
            let y = pos_yx[m * 2] as usize;
            let x = pos_yx[m * 2 + 1] as usize;
            let yf = if gh > 1 { (y as f32) * ((ng - 1) as f32) / ((gh - 1) as f32) } else { 0.0 };
            let xf = if gw > 1 { (x as f32) * ((ng - 1) as f32) / ((gw - 1) as f32) } else { 0.0 };
            let y0 = (yf.floor() as usize).min(ng - 1);
            let y1 = (y0 + 1).min(ng - 1);
            let x0 = (xf.floor() as usize).min(ng - 1);
            let x1 = (x0 + 1).min(ng - 1);
            let dy = yf - y0 as f32;
            let dx = xf - x0 as f32;

            let w00 = (1.0 - dy) * (1.0 - dx);
            let w01 = (1.0 - dy) * dx;
            let w10 = dy * (1.0 - dx);
            let w11 = dy * dx;

            let r00 = &table[(y0 * ng + x0) * dim..(y0 * ng + x0 + 1) * dim];
            let r01 = &table[(y0 * ng + x1) * dim..(y0 * ng + x1 + 1) * dim];
            let r10 = &table[(y1 * ng + x0) * dim..(y1 * ng + x0 + 1) * dim];
            let r11 = &table[(y1 * ng + x1) * dim..(y1 * ng + x1 + 1) * dim];
            let dst = &mut out[m * dim..(m + 1) * dim];
            for d in 0..dim {
                dst[d] = w00 * r00[d] + w01 * r01[d] + w10 * r10[d] + w11 * r11[d];
            }
        }
        out
    }

    fn encode_qwen3vl(
        &self,
        img: &RgbImage,
        max_tokens: usize,
        content_hash: u64,
    ) -> Result<EncodedImage, String> {
        let t0 = Instant::now();
        let ps = self.cfg.patch_size;
        let sm = self.cfg.spatial_merge_size;
        let factor = ps * sm;
        let (rw, rh) = smart_resize_dims(img.width, img.height, factor, 4, max_tokens);
        let resized = resize_bicubic(img, rw, rh);

        let gh = rh / ps;
        let gw = rw / ps;
        let mh = gh / sm;
        let mw = gw / sm;
        let n_patches = gh * gw;
        let n_merged = mh * mw;
        let dim = self.cfg.dim;
        let ffn_dim = self.cfg.ffn_dim;
        let merged_dim = dim * sm * sm;
        let proj_dim = self.cfg.proj_dim;
        let patch_in = 3 * ps * ps;

        // Build normalized patches in 2x2 spatial-merge order: ((by, bx), (dy, dx))
        // Patch vector layout matches GGUF [16, 16, 3, 1152]: ((c * ps + py) * ps + px)
        let mut patches_f32 = vec![0.0f32; n_patches * patch_in];
        let mut pos_yx = vec![0i32; n_patches * 2];
        let mean = self.cfg.image_mean;
        let inv_std = [
            1.0 / (255.0 * self.cfg.image_std[0]),
            1.0 / (255.0 * self.cfg.image_std[1]),
            1.0 / (255.0 * self.cfg.image_std[2]),
        ];
        let mean_scaled = [
            mean[0] / self.cfg.image_std[0],
            mean[1] / self.cfg.image_std[1],
            mean[2] / self.cfg.image_std[2],
        ];

        let mut p_idx = 0usize;
        for by in 0..mh {
            for bx in 0..mw {
                for dy in 0..sm {
                    for dx in 0..sm {
                        let gy = by * sm + dy;
                        let gx = bx * sm + dx;
                        pos_yx[p_idx * 2] = gy as i32;
                        pos_yx[p_idx * 2 + 1] = gx as i32;
                        let dst = &mut patches_f32[p_idx * patch_in..(p_idx + 1) * patch_in];
                        for py in 0..ps {
                            let img_y = gy * ps + py;
                            for px in 0..ps {
                                let img_x = gx * ps + px;
                                let sp = (img_y * rw + img_x) * 3;
                                let r = resized.data[sp] as f32 * inv_std[0] - mean_scaled[0];
                                let g = resized.data[sp + 1] as f32 * inv_std[1] - mean_scaled[1];
                                let b = resized.data[sp + 2] as f32 * inv_std[2] - mean_scaled[2];
                                let off = py * ps + px;
                                dst[off] = r;
                                dst[ps * ps + off] = g;
                                dst[2 * ps * ps + off] = b;
                            }
                        }
                        p_idx += 1;
                    }
                }
            }
        }

        // Interpolate 2D position embeddings on CPU
        let pos_emb = self.interpolate_pos_emb(gh, gw, &pos_yx);

        // Compute max single-weight buffer size across all ViT + merger tensors
        let max_w_bytes = self
            .gguf
            .tensors
            .values()
            .map(|t| {
                if matches!(t.ggml_type, GgmlType::BF16 | GgmlType::F16 | GgmlType::F32) {
                    t.nbytes
                } else {
                    let elems: usize = t.dims.iter().map(|&d| d as usize).product();
                    elems * 4
                }
            })
            .max()
            .unwrap_or(64)
            .max(self.patch_w_f32.len() * 4);

        // Allocate temporary GPU buffers (auto-freed on drop!)
        let stream = self.cuda.compute_stream;
        let d_x = TempGpuBuf::alloc(&self.cuda, (n_patches * dim).max(n_merged * proj_dim) * 4)?;
        let d_xn = TempGpuBuf::alloc(&self.cuda, n_patches * dim * 4)?;
        let work_cols = (3 * dim).max(ffn_dim);
        let d_work = TempGpuBuf::alloc(&self.cuda, (n_patches * work_cols).max(n_merged * merged_dim) * 4)?;
        let d_attn_out = TempGpuBuf::alloc(&self.cuda, n_patches * dim * 4)?;
        let d_patches = TempGpuBuf::alloc(&self.cuda, patches_f32.len() * 4)?;
        let d_pos_yx = TempGpuBuf::alloc(&self.cuda, pos_yx.len() * 4)?;
        let d_w = TempGpuBuf::alloc(&self.cuda, max_w_bytes)?;
        let max_bias_elems = merged_dim.max(ffn_dim).max(3 * dim).max(proj_dim);
        let d_bias = TempGpuBuf::alloc(&self.cuda, max_bias_elems * 4)?;
        let d_ln_w = TempGpuBuf::alloc(&self.cuda, dim * 4)?;
        let d_ln_b = TempGpuBuf::alloc(&self.cuda, dim * 4)?;

        // 1. Patch embedding + bilinear position embedding: d_x = pos_emb + patches @ patch_w^T + patch_b
        self.cuda.h2d(d_x.ptr(), unsafe { std::slice::from_raw_parts(pos_emb.as_ptr() as *const u8, pos_emb.len() * 4) })?;
        self.cuda.h2d(d_patches.ptr(), unsafe { std::slice::from_raw_parts(patches_f32.as_ptr() as *const u8, patches_f32.len() * 4) })?;
        self.cuda.h2d(d_pos_yx.ptr(), unsafe { std::slice::from_raw_parts(pos_yx.as_ptr() as *const u8, pos_yx.len() * 4) })?;
        self.cuda.h2d(d_w.ptr(), unsafe { std::slice::from_raw_parts(self.patch_w_f32.as_ptr() as *const u8, self.patch_w_f32.len() * 4) })?;
        let pb_ptr = if let Some(ref pb) = self.patch_b_f32 {
            self.cuda.h2d(d_bias.ptr(), unsafe { std::slice::from_raw_parts(pb.as_ptr() as *const u8, pb.len() * 4) })?;
            d_bias.ptr()
        } else {
            0
        };
        self.kernels.vision_gemm(
            &self.cuda,
            GgmlType::F32,
            d_patches.ptr(),
            d_w.ptr(),
            pb_ptr,
            d_x.ptr(),
            n_patches as i32,
            dim as i32,
            patch_in as i32,
            true, // add onto pos_emb!
            stream,
        )?;
        self.cuda.sync_stream(stream)?;

        // Free d_patches early? (it's tiny ~7MB, fine to keep until drop)
        let attn_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let eps = self.cfg.ln_eps;

        // 2. 27 ViT Transformer Blocks (streamed 1 weight tensor at a time!)
        for il in 0..self.cfg.n_layers {
            // 2a. Pre-Attention LayerNorm
            let ln1_w = self.upload_f32_opt(&format!("v.blk.{il}.ln1.weight"), &d_ln_w)?;
            let ln1_b = self.upload_f32_opt(&format!("v.blk.{il}.ln1.bias"), &d_ln_b)?;
            self.kernels.vision_layer_norm(
                &self.cuda, d_x.ptr(), ln1_w, ln1_b, d_xn.ptr(), n_patches as i32, dim as i32, eps, stream,
            )?;

            // 2b. Fused QKV projection [M, D] -> [M, 3*D]
            let (qkv_ty, qkv_n, qkv_k) = self.upload_weight(&format!("v.blk.{il}.attn_qkv.weight"), &d_w)?;
            let qkv_b = self.upload_f32_opt(&format!("v.blk.{il}.attn_qkv.bias"), &d_bias)?;
            self.kernels.vision_gemm(
                &self.cuda, qkv_ty, d_xn.ptr(), d_w.ptr(), qkv_b, d_work.ptr(),
                n_patches as i32, qkv_n as i32, qkv_k as i32, false, stream,
            )?;

            // 2c. 2D Vision RoPE on Q and K (Qwen3-VL mode=0)
            let q_ptr = d_work.ptr();
            let k_ptr = d_work.ptr() + (dim * 4) as u64;
            let v_ptr = d_work.ptr() + (2 * dim * 4) as u64;
            self.kernels.vision_rope_2d(
                &self.cuda,
                q_ptr,
                k_ptr,
                d_pos_yx.ptr(),
                n_patches as i32,
                self.cfg.n_heads as i32,
                self.cfg.head_dim as i32,
                (3 * dim) as i32,
                self.cfg.rope_freq_base,
                0,
                stream,
            )?;

            // 2d. Full bidirectional self-attention
            self.kernels.vision_attn_full(
                &self.cuda,
                q_ptr,
                k_ptr,
                v_ptr,
                d_attn_out.ptr(),
                n_patches as i32,
                self.cfg.n_heads as i32,
                self.cfg.head_dim as i32,
                (3 * dim) as i32,
                attn_scale,
                stream,
            )?;

            // 2e. Output projection + residual add into d_x
            let (out_ty, out_n, out_k) = self.upload_weight(&format!("v.blk.{il}.attn_out.weight"), &d_w)?;
            let out_b = self.upload_f32_opt(&format!("v.blk.{il}.attn_out.bias"), &d_bias)?;
            self.kernels.vision_gemm(
                &self.cuda, out_ty, d_attn_out.ptr(), d_w.ptr(), out_b, d_x.ptr(),
                n_patches as i32, out_n as i32, out_k as i32, true, stream,
            )?;

            // 2f. Pre-FFN LayerNorm
            let ln2_w = self.upload_f32_opt(&format!("v.blk.{il}.ln2.weight"), &d_ln_w)?;
            let ln2_b = self.upload_f32_opt(&format!("v.blk.{il}.ln2.bias"), &d_ln_b)?;
            self.kernels.vision_layer_norm(
                &self.cuda, d_x.ptr(), ln2_w, ln2_b, d_xn.ptr(), n_patches as i32, dim as i32, eps, stream,
            )?;

            // 2g. FFN Up + GELU + FFN Down + residual add into d_x
            let (up_ty, up_n, up_k) = self.upload_weight(&format!("v.blk.{il}.ffn_up.weight"), &d_w)?;
            let up_b = self.upload_f32_opt(&format!("v.blk.{il}.ffn_up.bias"), &d_bias)?;
            self.kernels.vision_gemm(
                &self.cuda, up_ty, d_xn.ptr(), d_w.ptr(), up_b, d_work.ptr(),
                n_patches as i32, up_n as i32, up_k as i32, false, stream,
            )?;
            self.kernels.vision_gelu_inplace(&self.cuda, d_work.ptr(), (n_patches * ffn_dim) as i32, true, stream)?;

            let (dn_ty, dn_n, dn_k) = self.upload_weight(&format!("v.blk.{il}.ffn_down.weight"), &d_w)?;
            let dn_b = self.upload_f32_opt(&format!("v.blk.{il}.ffn_down.bias"), &d_bias)?;
            self.kernels.vision_gemm(
                &self.cuda, dn_ty, d_work.ptr(), d_w.ptr(), dn_b, d_x.ptr(),
                n_patches as i32, dn_n as i32, dn_k as i32, true, stream,
            )?;
        }

        // 3. Post-LN (before spatial 2x2 merge!) -> Merger MLP: mm.0 -> GELU -> mm.2
        let post_w = self.upload_f32_opt("v.post_ln.weight", &d_ln_w)?;
        let post_b = self.upload_f32_opt("v.post_ln.bias", &d_ln_b)?;
        self.kernels.vision_layer_norm(
            &self.cuda, d_x.ptr(), post_w, post_b, d_xn.ptr(), n_patches as i32, dim as i32, eps, stream,
        )?;

        // d_xn is already [n_merged, merged_dim] because patches are in 2x2 merge-block order!
        let (mm0_ty, mm0_n, mm0_k) = self.upload_weight("mm.0.weight", &d_w)?;
        let mm0_b = self.upload_f32_opt("mm.0.bias", &d_bias)?;
        self.kernels.vision_gemm(
            &self.cuda, mm0_ty, d_xn.ptr(), d_w.ptr(), mm0_b, d_work.ptr(),
            n_merged as i32, mm0_n as i32, mm0_k as i32, false, stream,
        )?;
        self.kernels.vision_gelu_inplace(&self.cuda, d_work.ptr(), (n_merged * mm0_n) as i32, false, stream)?;

        let (mm2_ty, mm2_n, mm2_k) = self.upload_weight("mm.2.weight", &d_w)?;
        let mm2_b = self.upload_f32_opt("mm.2.bias", &d_bias)?;
        self.kernels.vision_gemm(
            &self.cuda, mm2_ty, d_work.ptr(), d_w.ptr(), mm2_b, d_x.ptr(),
            n_merged as i32, mm2_n as i32, mm2_k as i32, false, stream,
        )?;
        self.cuda.sync_stream(stream)?;

        let mut embeddings = vec![0.0f32; n_merged * proj_dim];
        let emb_bytes = unsafe { std::slice::from_raw_parts_mut(embeddings.as_mut_ptr() as *mut u8, embeddings.len() * 4) };
        self.cuda.d2h(emb_bytes, d_x.ptr())?;

        eprintln!(
            "[vision] Encoded {}x{} -> {}x{} ({} patches -> {}x{}={} visual tok) in {:.0} ms",
            img.width, img.height, rw, rh, n_patches, mh, mw, n_merged, t0.elapsed().as_secs_f64() * 1000.0
        );

        Ok(EncodedImage {
            embeddings,
            n_tokens: n_merged,
            proj_dim,
            grid_h: mh,
            grid_w: mw,
            content_hash,
            orig_w: img.width,
            orig_h: img.height,
            resized_w: rw,
            resized_h: rh,
        })
    }

    /// Pixtral (Mistral / NemoChonk) Vision Encoder:
    /// Conv2D patch embd -> pre_ln RMSNorm -> ViT blocks (RMSNorm + 2D RoPE + SwiGLU) ->
    /// optional patch_merger + input_norm + mm.1/GELU/mm.2!
    fn encode_pixtral(
        &self,
        img: &RgbImage,
        max_tokens: usize,
        content_hash: u64,
    ) -> Result<EncodedImage, String> {
        let t0 = Instant::now();
        let ps = self.cfg.patch_size;
        let sm = self.cfg.spatial_merge_size.max(1);
        let factor = ps * sm;
        let (rw, rh) = smart_resize_dims(img.width, img.height, factor, 4, max_tokens);
        let resized = resize_bicubic(img, rw, rh);

        let gh = rh / ps;
        let gw = rw / ps;
        let mh = gh / sm;
        let mw = gw / sm;
        let n_patches = gh * gw;
        let n_merged = mh * mw;
        let dim = self.cfg.dim;
        let ffn_dim = self.cfg.ffn_dim;
        let proj_dim = self.cfg.proj_dim;
        let patch_in = 3 * ps * ps;

        let mean = self.cfg.image_mean;
        let inv_std = [
            1.0 / (255.0 * self.cfg.image_std[0]),
            1.0 / (255.0 * self.cfg.image_std[1]),
            1.0 / (255.0 * self.cfg.image_std[2]),
        ];
        let mean_scaled = [
            mean[0] / self.cfg.image_std[0],
            mean[1] / self.cfg.image_std[1],
            mean[2] / self.cfg.image_std[2],
        ];

        // Raster (y, x) order for Pixtral
        let mut patches_f32 = vec![0.0f32; n_patches * patch_in];
        let mut pos_yx = vec![0i32; n_patches * 2];
        for gy in 0..gh {
            for gx in 0..gw {
                let p_idx = gy * gw + gx;
                pos_yx[p_idx * 2] = gy as i32;
                pos_yx[p_idx * 2 + 1] = gx as i32;
                let dst = &mut patches_f32[p_idx * patch_in..(p_idx + 1) * patch_in];
                for py in 0..ps {
                    let img_y = gy * ps + py;
                    for px in 0..ps {
                        let img_x = gx * ps + px;
                        let sp = (img_y * rw + img_x) * 3;
                        let off = py * ps + px;
                        dst[off] = resized.data[sp] as f32 * inv_std[0] - mean_scaled[0];
                        dst[ps * ps + off] = resized.data[sp + 1] as f32 * inv_std[1] - mean_scaled[1];
                        dst[2 * ps * ps + off] = resized.data[sp + 2] as f32 * inv_std[2] - mean_scaled[2];
                    }
                }
            }
        }

        let max_w_bytes = self
            .gguf
            .tensors
            .values()
            .map(|t| {
                if matches!(t.ggml_type, GgmlType::BF16 | GgmlType::F16 | GgmlType::F32) {
                    t.nbytes
                } else {
                    let elems: usize = t.dims.iter().map(|&d| d as usize).product();
                    elems * 4
                }
            })
            .max()
            .unwrap_or(64)
            .max(self.patch_w_f32.len() * 4);

        let stream = self.cuda.compute_stream;
        let merged_dim = dim * sm * sm;
        let d_x = TempGpuBuf::alloc(&self.cuda, (n_patches * dim).max(n_merged * proj_dim) * 4)?;
        let d_xn = TempGpuBuf::alloc(&self.cuda, (n_patches * dim).max(n_merged * merged_dim) * 4)?;
        let d_q = TempGpuBuf::alloc(&self.cuda, n_patches * dim * 4)?;
        let d_k = TempGpuBuf::alloc(&self.cuda, n_patches * dim * 4)?;
        let d_v = TempGpuBuf::alloc(&self.cuda, n_patches * dim * 4)?;
        let d_gate = TempGpuBuf::alloc(&self.cuda, (n_patches * ffn_dim).max(n_merged * proj_dim) * 4)?;
        let d_up = TempGpuBuf::alloc(&self.cuda, n_patches * ffn_dim * 4)?;
        let d_patches = TempGpuBuf::alloc(&self.cuda, patches_f32.len() * 4)?;
        let d_pos_yx = TempGpuBuf::alloc(&self.cuda, pos_yx.len() * 4)?;
        let d_w = TempGpuBuf::alloc(&self.cuda, max_w_bytes)?;
        let d_bias = TempGpuBuf::alloc(&self.cuda, proj_dim.max(ffn_dim).max(dim) * 4)?;
        let d_ln_w = TempGpuBuf::alloc(&self.cuda, dim * 4)?;

        self.cuda.h2d(d_patches.ptr(), unsafe { std::slice::from_raw_parts(patches_f32.as_ptr() as *const u8, patches_f32.len() * 4) })?;
        self.cuda.h2d(d_pos_yx.ptr(), unsafe { std::slice::from_raw_parts(pos_yx.as_ptr() as *const u8, pos_yx.len() * 4) })?;
        self.cuda.h2d(d_w.ptr(), unsafe { std::slice::from_raw_parts(self.patch_w_f32.as_ptr() as *const u8, self.patch_w_f32.len() * 4) })?;
        let pb_ptr = if let Some(ref pb) = self.patch_b_f32 {
            self.cuda.h2d(d_bias.ptr(), unsafe { std::slice::from_raw_parts(pb.as_ptr() as *const u8, pb.len() * 4) })?;
            d_bias.ptr()
        } else {
            0
        };
        self.kernels.vision_gemm(
            &self.cuda, GgmlType::F32, d_patches.ptr(), d_w.ptr(), pb_ptr, d_x.ptr(),
            n_patches as i32, dim as i32, patch_in as i32, false, stream,
        )?;
        self.cuda.sync_stream(stream)?;

        let eps = self.cfg.ln_eps;
        if self.gguf.has_tensor("v.pre_ln.weight") {
            let pre_w = self.upload_f32_opt("v.pre_ln.weight", &d_ln_w)?;
            self.kernels.rms_norm(&self.cuda, d_x.ptr(), pre_w, d_xn.ptr(), dim as i32, eps, n_patches as i32, stream)?;
            self.cuda.d2d_async(d_x.ptr(), d_xn.ptr(), n_patches * dim * 4, stream)?;
        }

        let attn_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        for il in 0..self.cfg.n_layers {
            let ln1_w = self.upload_f32_opt(&format!("v.blk.{il}.ln1.weight"), &d_ln_w)?;
            self.kernels.rms_norm(&self.cuda, d_x.ptr(), ln1_w, d_xn.ptr(), dim as i32, eps, n_patches as i32, stream)?;

            let (qt, qn, qk) = self.upload_weight(&format!("v.blk.{il}.attn_q.weight"), &d_w)?;
            let qb = self.upload_f32_opt(&format!("v.blk.{il}.attn_q.bias"), &d_bias)?;
            self.kernels.vision_gemm(&self.cuda, qt, d_xn.ptr(), d_w.ptr(), qb, d_q.ptr(), n_patches as i32, qn as i32, qk as i32, false, stream)?;

            let (kt, kn, kk) = self.upload_weight(&format!("v.blk.{il}.attn_k.weight"), &d_w)?;
            let kb = self.upload_f32_opt(&format!("v.blk.{il}.attn_k.bias"), &d_bias)?;
            self.kernels.vision_gemm(&self.cuda, kt, d_xn.ptr(), d_w.ptr(), kb, d_k.ptr(), n_patches as i32, kn as i32, kk as i32, false, stream)?;

            let (vt, vn, vk) = self.upload_weight(&format!("v.blk.{il}.attn_v.weight"), &d_w)?;
            let vb = self.upload_f32_opt(&format!("v.blk.{il}.attn_v.bias"), &d_bias)?;
            self.kernels.vision_gemm(&self.cuda, vt, d_xn.ptr(), d_w.ptr(), vb, d_v.ptr(), n_patches as i32, vn as i32, vk as i32, false, stream)?;

            self.kernels.vision_rope_2d(
                &self.cuda, d_q.ptr(), d_k.ptr(), d_pos_yx.ptr(),
                n_patches as i32, self.cfg.n_heads as i32, self.cfg.head_dim as i32,
                dim as i32, self.cfg.rope_freq_base, 1, stream,
            )?;
            self.kernels.vision_attn_full(
                &self.cuda, d_q.ptr(), d_k.ptr(), d_v.ptr(), d_xn.ptr(),
                n_patches as i32, self.cfg.n_heads as i32, self.cfg.head_dim as i32,
                dim as i32, attn_scale, stream,
            )?;
            let (ot, on, ok) = self.upload_weight(&format!("v.blk.{il}.attn_out.weight"), &d_w)?;
            let ob = self.upload_f32_opt(&format!("v.blk.{il}.attn_out.bias"), &d_bias)?;
            self.kernels.vision_gemm(&self.cuda, ot, d_xn.ptr(), d_w.ptr(), ob, d_x.ptr(), n_patches as i32, on as i32, ok as i32, true, stream)?;

            let ln2_w = self.upload_f32_opt(&format!("v.blk.{il}.ln2.weight"), &d_ln_w)?;
            self.kernels.rms_norm(&self.cuda, d_x.ptr(), ln2_w, d_xn.ptr(), dim as i32, eps, n_patches as i32, stream)?;

            let (gt, gn, gk) = self.upload_weight(&format!("v.blk.{il}.ffn_gate.weight"), &d_w)?;
            let gb = self.upload_f32_opt(&format!("v.blk.{il}.ffn_gate.bias"), &d_bias)?;
            self.kernels.vision_gemm(&self.cuda, gt, d_xn.ptr(), d_w.ptr(), gb, d_gate.ptr(), n_patches as i32, gn as i32, gk as i32, false, stream)?;

            let (ut, un, uk) = self.upload_weight(&format!("v.blk.{il}.ffn_up.weight"), &d_w)?;
            let ub = self.upload_f32_opt(&format!("v.blk.{il}.ffn_up.bias"), &d_bias)?;
            self.kernels.vision_gemm(&self.cuda, ut, d_xn.ptr(), d_w.ptr(), ub, d_up.ptr(), n_patches as i32, un as i32, uk as i32, false, stream)?;

            self.kernels.swiglu(&self.cuda, d_gate.ptr(), d_up.ptr(), (n_patches * ffn_dim) as i32, stream)?;

            let (dt, dn, dk) = self.upload_weight(&format!("v.blk.{il}.ffn_down.weight"), &d_w)?;
            let db = self.upload_f32_opt(&format!("v.blk.{il}.ffn_down.bias"), &d_bias)?;
            self.kernels.vision_gemm(&self.cuda, dt, d_gate.ptr(), d_w.ptr(), db, d_x.ptr(), n_patches as i32, dn as i32, dk as i32, true, stream)?;
        }

        // Optional Pixtral mm.input_norm + spatial patch_merger + mm.1 / GELU / mm.2
        if self.gguf.has_tensor("mm.input_norm.weight") {
            let nw = self.upload_f32_opt("mm.input_norm.weight", &d_ln_w)?;
            self.kernels.rms_norm(&self.cuda, d_x.ptr(), nw, d_xn.ptr(), dim as i32, eps, n_patches as i32, stream)?;
            self.cuda.d2d_async(d_x.ptr(), d_xn.ptr(), n_patches * dim * 4, stream)?;
        }
        self.cuda.sync_stream(stream)?;

        let mut cur_n = n_patches;
        let mut cur_in = d_x.ptr();
        if sm > 1 && self.gguf.has_tensor("mm.patch_merger.weight") {
            // Reorder [gh, gw, dim] -> [mh, mw, sm*sm*dim] on CPU (fast, <1 ms)
            let mut h_x = vec![0.0f32; n_patches * dim];
            self.cuda.d2h(unsafe { std::slice::from_raw_parts_mut(h_x.as_mut_ptr() as *mut u8, h_x.len() * 4) }, d_x.ptr())?;
            let mut merged = vec![0.0f32; n_merged * merged_dim];
            for by in 0..mh {
                for bx in 0..mw {
                    let dst_base = (by * mw + bx) * merged_dim;
                    let mut k = 0usize;
                    for dy in 0..sm {
                        for dx in 0..sm {
                            let src_idx = (by * sm + dy) * gw + (bx * sm + dx);
                            merged[dst_base + k * dim..dst_base + (k + 1) * dim]
                                .copy_from_slice(&h_x[src_idx * dim..(src_idx + 1) * dim]);
                            k += 1;
                        }
                    }
                }
            }
            self.cuda.h2d(d_xn.ptr(), unsafe { std::slice::from_raw_parts(merged.as_ptr() as *const u8, merged.len() * 4) })?;
            let (pm_ty, pm_n, pm_k) = self.upload_weight("mm.patch_merger.weight", &d_w)?;
            let pm_b = self.upload_f32_opt("mm.patch_merger.bias", &d_bias)?;
            self.kernels.vision_gemm(
                &self.cuda, pm_ty, d_xn.ptr(), d_w.ptr(), pm_b, d_x.ptr(),
                n_merged as i32, pm_n as i32, pm_k as i32, false, stream,
            )?;
            cur_n = n_merged;
            cur_in = d_x.ptr();
        }

        // Multimodal projector MLP: (mm.1 -> GELU -> mm.2) or (mm.0 -> GELU -> mm.2)
        let first_proj = if self.gguf.has_tensor("mm.1.weight") { "mm.1" } else { "mm.0" };
        let (p1_ty, p1_n, p1_k) = self.upload_weight(&format!("{first_proj}.weight"), &d_w)?;
        let p1_b = self.upload_f32_opt(&format!("{first_proj}.bias"), &d_bias)?;
        self.kernels.vision_gemm(
            &self.cuda, p1_ty, cur_in, d_w.ptr(), p1_b, d_gate.ptr(),
            cur_n as i32, p1_n as i32, p1_k as i32, false, stream,
        )?;
        self.kernels.vision_gelu_inplace(&self.cuda, d_gate.ptr(), (cur_n * p1_n) as i32, false, stream)?;

        let (p2_ty, p2_n, p2_k) = self.upload_weight("mm.2.weight", &d_w)?;
        let p2_b = self.upload_f32_opt("mm.2.bias", &d_bias)?;
        self.kernels.vision_gemm(
            &self.cuda, p2_ty, d_gate.ptr(), d_w.ptr(), p2_b, d_x.ptr(),
            cur_n as i32, p2_n as i32, p2_k as i32, false, stream,
        )?;
        self.cuda.sync_stream(stream)?;

        let mut embeddings = vec![0.0f32; cur_n * proj_dim];
        self.cuda.d2h(unsafe { std::slice::from_raw_parts_mut(embeddings.as_mut_ptr() as *mut u8, embeddings.len() * 4) }, d_x.ptr())?;

        eprintln!(
            "[vision] Encoded Pixtral {}x{} -> {}x{} ({} patches -> {}x{}={} visual tok) in {:.0} ms",
            img.width, img.height, rw, rh, n_patches, mh, mw, cur_n, t0.elapsed().as_secs_f64() * 1000.0
        );

        Ok(EncodedImage {
            embeddings,
            n_tokens: cur_n,
            proj_dim,
            grid_h: mh,
            grid_w: mw,
            content_hash,
            orig_w: img.width,
            orig_h: img.height,
            resized_w: rw,
            resized_h: rh,
        })
    }
}

// ============================================================================
// 6. Multimodal Prompt Assembler (Qwen4 IMRoPE & Pixtral/NemoChonk)
// ============================================================================

/// Assemble a `MultimodalPrompt` from formatted chat text containing `IMAGE_SENTINEL` placeholders
/// and their corresponding image sources (`data:...;base64,...`, `file://...`, or file paths).
pub fn build_multimodal_prompt(
    formatted: &str,
    image_sources: &[String],
    tokenizer: &Tokenizer,
    vision: &mut VisionEncoder,
    max_ctx: usize,
) -> Result<MultimodalPrompt, String> {
    if image_sources.is_empty() {
        return Ok(MultimodalPrompt::text_only(tokenizer.encode(formatted, None)));
    }

    let segments: Vec<&str> = formatted.split(IMAGE_SENTINEL).collect();
    if segments.len() != image_sources.len() + 1 {
        return Err(format!(
            "Internal image placeholder mismatch: {} sentinels for {} images",
            segments.len().saturating_sub(1),
            image_sources.len()
        ));
    }

    // Adapt per-image visual token budget so multiple images stay comfortably inside `max_ctx`
    let n_imgs = image_sources.len();
    let ctx_vis_budget = (max_ctx * 3 / 4).max(64);
    let per_img_cap = (ctx_vis_budget / n_imgs).min(vision.default_max_tokens).max(16);

    let mut encoded_imgs: Vec<Arc<EncodedImage>> = Vec::with_capacity(n_imgs);
    for src in image_sources {
        let raw = load_image_bytes(src)?;
        let enc = vision.encode_bytes(&raw, Some(per_img_cap))?;
        encoded_imgs.push(enc);
    }

    let is_qwen = vision.cfg.projector == VisionProjectorType::Qwen3VlMerger || tokenizer.arch == "qwen4exp";
    let mut tokens: Vec<u32> = Vec::new();
    let mut image_spans: Vec<ImageSpan> = Vec::new();
    let mut image_hashes: Vec<(usize, u64)> = Vec::new();
    let mut pos_3d_vec: Vec<[i32; 3]> = if is_qwen { Vec::new() } else { Vec::new() };
    let mut mrope_pos: i32 = 0;

    let vs_id = tokenizer.token_to_id.get("<|vision_start|>").copied().unwrap_or(248053);
    let ve_id = tokenizer.token_to_id.get("<|vision_end|>").copied().unwrap_or(248054);
    let ip_id = tokenizer.token_to_id.get("<|image_pad|>").copied().unwrap_or(248056);

    let pix_img_id = tokenizer.token_to_id.get("[IMG]").copied().unwrap_or(10);
    let pix_brk_id = tokenizer.token_to_id.get("[IMG_BREAK]").copied().unwrap_or(12);
    let pix_end_id = tokenizer.token_to_id.get("[IMG_END]").copied().unwrap_or(13);

    for (si, seg) in segments.iter().enumerate() {
        let seg_toks = tokenizer.encode(seg, Some(si == 0 && tokenizer.add_bos));
        for t in seg_toks {
            tokens.push(t);
            if is_qwen {
                pos_3d_vec.push([mrope_pos, mrope_pos, mrope_pos]);
                mrope_pos += 1;
            }
        }
        if si < encoded_imgs.len() {
            let img = &encoded_imgs[si];
            if is_qwen {
                // <|vision_start|>
                tokens.push(vs_id);
                pos_3d_vec.push([mrope_pos, mrope_pos, mrope_pos]);
                mrope_pos += 1;

                // Visual tokens: grid_h * grid_w copies of <|image_pad|> with 3D M-RoPE (t, t+y, t+x)
                let start_idx = tokens.len();
                tokens.resize(start_idx + img.n_tokens, ip_id);
                image_spans.push(ImageSpan {
                    start_idx,
                    n_tokens: img.n_tokens,
                    emb_offset: 0,
                    image: Arc::clone(img),
                });
                image_hashes.push((start_idx, img.content_hash));
                for by in 0..img.grid_h {
                    for bx in 0..img.grid_w {
                        pos_3d_vec.push([mrope_pos, mrope_pos + by as i32, mrope_pos + bx as i32]);
                    }
                }
                mrope_pos += img.grid_h.max(img.grid_w).max(1) as i32;

                // <|vision_end|>
                tokens.push(ve_id);
                pos_3d_vec.push([mrope_pos, mrope_pos, mrope_pos]);
                mrope_pos += 1;
            } else {
                // Pixtral / NemoChonk: [IMG] x grid_w + [IMG_BREAK] per row, [IMG_END] after final row
                let img_start = tokens.len();
                image_hashes.push((img_start, img.content_hash));
                for row in 0..img.grid_h {
                    let row_start = tokens.len();
                    tokens.resize(row_start + img.grid_w, pix_img_id);
                    image_spans.push(ImageSpan {
                        start_idx: row_start,
                        n_tokens: img.grid_w,
                        emb_offset: row * img.grid_w,
                        image: Arc::clone(img),
                    });
                    if row + 1 < img.grid_h {
                        tokens.push(pix_brk_id);
                    } else {
                        tokens.push(pix_end_id);
                    }
                }
            }
        }
    }

    let (pos_3d, mrope_pos_delta) = if is_qwen {
        let delta = mrope_pos - (tokens.len() as i32);
        (Some(pos_3d_vec), delta)
    } else {
        (None, 0)
    };

    Ok(MultimodalPrompt {
        tokens,
        image_spans,
        pos_3d,
        mrope_pos_delta,
        image_hashes,
    })
}
