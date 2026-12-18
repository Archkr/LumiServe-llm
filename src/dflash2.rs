use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::cuda::{CuDevicePtr, CuGraphExec, CudaContext, GpuBuf, MappedPinnedBuf, PinnedBuf};
use crate::gguf::GgufFile;
use crate::gpu_ops::GpuKernels;
use crate::quant::{GgmlType, dequantize_row};
use crate::tiered::{AlignedLoadBuf, DirectNvmeReader, DirectReadReq};

#[derive(Debug, Clone)]
pub struct DFlash2Config {
    pub n_layers: usize,
    pub dim: usize,
    pub ffn_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub block_size: usize,
    pub conv_kernel: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub sliding_window: usize,
    pub logit_scale: f32,
    pub target_layers: Vec<usize>,
    pub mask_token_id: u32,
}

impl DFlash2Config {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
        let arch = g.arch();
        if arch != "dflash" {
            return Err(format!("Expected dflash GGUF, got arch='{arch}'"));
        }
        let n_layers = g.get_u32("dflash.block_count").ok_or("missing dflash.block_count")? as usize;
        let dim = g.get_u32("dflash.embedding_length").ok_or("missing dflash.embedding_length")? as usize;
        let ffn_dim = g.get_u32("dflash.feed_forward_length").ok_or("missing dflash.feed_forward_length")? as usize;
        let n_heads = g.get_u32("dflash.attention.head_count").ok_or("missing head_count")? as usize;
        let n_kv_heads = g.get_u32("dflash.attention.head_count_kv").unwrap_or(n_heads as u32) as usize;
        let head_dim = g.get_u32("dflash.attention.key_length").unwrap_or((dim / n_heads) as u32) as usize;
        let rope_dim = g.get_u32("dflash.rope.dimension_count").unwrap_or(head_dim as u32) as usize;
        let rope_base = g.get_f32("dflash.rope.freq_base").unwrap_or(10_000_000.0);
        let rms_eps = g.get_f32("dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let block_size = g.get_u32("dflash.block_size").unwrap_or(8) as usize;
        let conv_kernel = g.get_u32("dflash.conv_kernel_size").unwrap_or(2) as usize;
        let conv_group = g.get_u32("dflash.conv_group_size").unwrap_or(16) as usize;
        let selector_rank = g.get_u32("dflash.selector_rank").unwrap_or(256) as usize;
        let selector_top_k = g.get_u32("dflash.selector_top_k").unwrap_or(16) as usize;
        let sliding_window = g.get_u32("dflash.attention.sliding_window").unwrap_or(2048) as usize;
        let logit_scale = g.get_f32("dflash.logit_scale").unwrap_or(1.0);
        let target_layers: Vec<usize> = g
            .get_u32_arr("dflash.target_layers")
            .ok_or("missing dflash.target_layers")?
            .into_iter()
            .map(|x| x as usize)
            .collect();
        let mask_token_id = g.get_u32("tokenizer.ggml.mask_token_id").unwrap_or(248077);

        Ok(Self {
            n_layers,
            dim,
            ffn_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_base,
            rms_eps,
            block_size,
            conv_kernel,
            conv_group,
            selector_rank,
            selector_top_k,
            sliding_window,
            logit_scale,
            target_layers,
            mask_token_id,
        })
    }
}

struct DfWeight {
    buf: GpuBuf,
    ty: GgmlType,
    rows: usize,
    cols: usize,
}

struct DfLayer {
    attn_norm: GpuBuf,
    attn_conv_base: GpuBuf,
    attn_conv_proj: DfWeight,
    wq: DfWeight,
    wk: DfWeight,
    wv: DfWeight,
    wo: DfWeight,
    q_norm: GpuBuf,
    k_norm: GpuBuf,
    ffn_norm: GpuBuf,
    ffn_conv_base: GpuBuf,
    ffn_conv_proj: DfWeight,
    ffn_gate: DfWeight,
    ffn_up: DfWeight,
    ffn_down: DfWeight,
}

struct DfScratch {
    max_batch: usize,
    target_feats: GpuBuf, // [max_batch, n_taps * dim] F32 (populated directly by Qwen4 trunk!)
    feats_q8: GpuBuf,     // [max_batch, (n_taps * dim)/32] Q8_1
    x: GpuBuf,            // [max_batch, dim] F32
    norm_f32: GpuBuf,     // [max_batch, dim] F32
    x_q8: GpuBuf,         // [max_batch, dim/32] Q8_1
    dyn_buf: GpuBuf,      // [max_batch, 2 * K * G] F32
    q: GpuBuf,            // [max_batch, n_heads * head_dim] F32
    k: GpuBuf,            // [max_batch, n_kv_heads * head_dim] F32
    v: GpuBuf,            // [max_batch, n_kv_heads * head_dim] F32
    attn_out: GpuBuf,     // [max_batch, dim] F32
    conv_out: GpuBuf,     // [max_batch, dim] F32
    ffn_g: GpuBuf,        // [max_batch, ffn_dim] F32
    ffn_u: GpuBuf,        // [max_batch, ffn_dim] F32
    ffn_q8: GpuBuf,       // [max_batch, ffn_dim/32] Q8_1
    sel_gate: GpuBuf,     // [block_size, selector_rank] F32
    topk_ids: GpuBuf,     // [block_size, 16] I32
    topk_vals: GpuBuf,    // [block_size, 16] F32
    h_sel_gate: PinnedBuf,
    h_topk_ids: PinnedBuf,
    h_topk_vals: PinnedBuf,
    d_pos: GpuBuf,
    h_pos: PinnedBuf,
    h_sync_flag: MappedPinnedBuf,
    h_sync_target: MappedPinnedBuf,
}

impl DfScratch {
    fn alloc(ctx: &CudaContext, cfg: &DFlash2Config, max_batch: usize) -> Result<Self, String> {
        let q8 = 40usize;
        let n_taps = cfg.target_layers.len();
        let feat_dim = n_taps * cfg.dim;
        let proj_dim = 2 * cfg.conv_kernel * (cfg.dim / cfg.conv_group);
        let b = max_batch.max(cfg.block_size);
        let h_sync_flag = MappedPinnedBuf::alloc(ctx, 64)?;
        let h_sync_target = MappedPinnedBuf::alloc(ctx, 64)?;
        unsafe {
            std::ptr::write_volatile(h_sync_flag.ptr as *mut u32, 0);
            std::ptr::write_volatile(h_sync_target.ptr as *mut u32, 0);
        }
        Ok(Self {
            max_batch: b,
            target_feats: GpuBuf::alloc(ctx, b * feat_dim * 4)?,
            feats_q8: GpuBuf::alloc(ctx, b * (feat_dim / 32) * q8)?,
            x: GpuBuf::alloc(ctx, b * cfg.dim * 4)?,
            norm_f32: GpuBuf::alloc(ctx, b * cfg.dim * 4)?,
            x_q8: GpuBuf::alloc(ctx, b * (cfg.dim / 32) * q8)?,
            dyn_buf: GpuBuf::alloc(ctx, b * proj_dim * 4)?,
            q: GpuBuf::alloc(ctx, b * cfg.n_heads * cfg.head_dim * 4)?,
            k: GpuBuf::alloc(ctx, b * cfg.n_kv_heads * cfg.head_dim * 4)?,
            v: GpuBuf::alloc(ctx, b * cfg.n_kv_heads * cfg.head_dim * 4)?,
            attn_out: GpuBuf::alloc(ctx, b * cfg.dim * 4)?,
            conv_out: GpuBuf::alloc(ctx, b * cfg.dim * 4)?,
            ffn_g: GpuBuf::alloc(ctx, b * cfg.ffn_dim * 4)?,
            ffn_u: GpuBuf::alloc(ctx, b * cfg.ffn_dim * 4)?,
            ffn_q8: GpuBuf::alloc(ctx, b * (cfg.ffn_dim / 32) * q8)?,
            sel_gate: GpuBuf::alloc(ctx, cfg.block_size * cfg.selector_rank * 4)?,
            topk_ids: GpuBuf::alloc(ctx, cfg.block_size * 16 * 4)?,
            topk_vals: GpuBuf::alloc(ctx, cfg.block_size * 16 * 4)?,
            h_sel_gate: PinnedBuf::alloc(ctx, cfg.block_size * cfg.selector_rank * 4)?,
            h_topk_ids: PinnedBuf::alloc(ctx, cfg.block_size * 16 * 4)?,
            h_topk_vals: PinnedBuf::alloc(ctx, cfg.block_size * 16 * 4)?,
            d_pos: GpuBuf::alloc(ctx, 16)?,
            h_pos: PinnedBuf::alloc(ctx, 16)?,
            h_sync_flag,
            h_sync_target,
        })
    }

    fn free_with(&mut self, ctx: &CudaContext) {
        for g in [
            &mut self.target_feats, &mut self.feats_q8, &mut self.x, &mut self.norm_f32,
            &mut self.x_q8, &mut self.dyn_buf, &mut self.q, &mut self.k, &mut self.v,
            &mut self.attn_out, &mut self.conv_out, &mut self.ffn_g, &mut self.ffn_u,
            &mut self.ffn_q8, &mut self.sel_gate, &mut self.topk_ids, &mut self.topk_vals,
            &mut self.d_pos,
        ] {
            g.free_with(ctx);
        }
        self.h_sel_gate.free_with(ctx);
        self.h_topk_ids.free_with(ctx);
        self.h_topk_vals.free_with(ctx);
        self.h_pos.free_with(ctx);
        self.h_sync_flag.free_with(ctx);
        self.h_sync_target.free_with(ctx);
    }
}

/// 100% pure from-scratch Rust + CUDA DFlash2 One-Pass Block-Diffusion Speculative Drafter!
/// Keeps the 5 tiny transformer layers in VRAM (~157 MiB total) and the sparse top-16 selector
/// lookup tables (`selector_predecessor` / `selector_successor`, 71 MiB) in RAM -> 0 wasted VRAM!
pub struct DFlash2Drafter {
    pub cfg: DFlash2Config,
    cuda: Arc<CudaContext>,
    kernels: Arc<GpuKernels>,
    pub max_seq: usize,
    pub kv_pos: usize,

    fc: DfWeight,
    enc_norm: GpuBuf,
    output_norm: GpuBuf,
    selector_hidden: DfWeight,
    layers: Vec<DfLayer>,
    k_caches: Vec<GpuBuf>,
    v_caches: Vec<GpuBuf>,
    scratch: DfScratch,

    // Sparse RAM-resident lookup tables (~71.4 MiB total; only 17 rows = 2.4 KB touched per draft position!)
    sel_prev_raw: Vec<u8>,
    sel_prev_ty: GgmlType,
    sel_prev_row_bytes: usize,
    sel_next_raw: Vec<u8>,
    sel_next_ty: GgmlType,
    sel_next_row_bytes: usize,
    pub vram_bytes: usize,

    // Reusable CPU buffers for CandidateSelector (0 per-step allocations!)
    prev_vec: Vec<f32>,
    cond_vec: Vec<f32>,
    succ_vec: Vec<f32>,
    // CUDA Graphs: collapses ~97 WDDM launches/draft step -> 1 cuGraphLaunch + zero-trap spin sync!
    sync_seq: u32,
    inject_graphs: HashMap<usize, CuGraphExec>,
    draft_graphs: HashMap<(usize, u64, u64), CuGraphExec>,
}

fn load_df_weight(
    ctx: &CudaContext,
    reader: &mut DirectNvmeReader,
    stage: &mut AlignedLoadBuf,
    g: &GgufFile,
    name: &str,
) -> Result<DfWeight, String> {
    let info = g.tensor(name)?;
    let cols = info.dims[0] as usize;
    let rows = if info.dims.len() >= 2 { info.dims[1] as usize } else { 1 };
    let buf = reader.stream_file_to_gpu(ctx, info.file_offset, info.nbytes, stage)?;
    Ok(DfWeight { buf, ty: info.ggml_type, rows, cols })
}

fn load_df_f32(
    ctx: &CudaContext,
    reader: &mut DirectNvmeReader,
    stage: &mut AlignedLoadBuf,
    g: &GgufFile,
    name: &str,
) -> Result<GpuBuf, String> {
    let info = g.tensor(name)?;
    if info.ggml_type == GgmlType::F32 {
        reader.stream_file_to_gpu(ctx, info.file_offset, info.nbytes, stage)
    } else {
        let mut raw = vec![0u8; info.nbytes];
        let mut req = [DirectReadReq { file_offset: info.file_offset, dst: &mut raw }];
        reader.read_batch(&mut req)?;
        let n_elems: usize = info.dims.iter().map(|&d| d as usize).product();
        let mut f32v = vec![0.0f32; n_elems];
        dequantize_row(info.ggml_type, &raw, &mut f32v);
        GpuBuf::from_f32(ctx, &f32v)
    }
}

fn load_df_ram(reader: &mut DirectNvmeReader, g: &GgufFile, name: &str) -> Result<(Vec<u8>, GgmlType, usize), String> {
    let info = g.tensor(name)?;
    let mut raw = vec![0u8; info.nbytes];
    let chunk_max = 1024 * 1024;
    let mut off = 0usize;
    while off < raw.len() {
        let end = (off + chunk_max).min(raw.len());
        let mut req = [DirectReadReq {
            file_offset: info.file_offset + off as u64,
            dst: &mut raw[off..end],
        }];
        reader.read_batch(&mut req)?;
        off = end;
    }
    let row_bytes = info.ggml_type.row_bytes(info.dims[0] as usize);
    Ok((raw, info.ggml_type, row_bytes))
}

impl DFlash2Drafter {
    pub fn load(
        path: &Path,
        cuda: Arc<CudaContext>,
        kernels: Arc<GpuKernels>,
        max_seq: usize,
        max_batch: usize,
    ) -> Result<Self, String> {
        let vram_before = cuda.allocated_bytes();
        let g = GgufFile::open(path)?;
        let cfg = DFlash2Config::from_gguf(&g)?;
        let mut reader = DirectNvmeReader::open(path, 0)?;
        let mut stage = AlignedLoadBuf::new(16 * 1024 * 1024)?;

        let fc = load_df_weight(&cuda, &mut reader, &mut stage, &g, "fc.weight")?;
        let enc_norm = load_df_f32(&cuda, &mut reader, &mut stage, &g, "enc.output_norm.weight")?;
        let output_norm = load_df_f32(&cuda, &mut reader, &mut stage, &g, "output_norm.weight")?;
        let selector_hidden = load_df_weight(&cuda, &mut reader, &mut stage, &g, "selector_hidden.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for il in 0..cfg.n_layers {
            layers.push(DfLayer {
                attn_norm: load_df_f32(&cuda, &mut reader, &mut stage, &g, &format!("blk.{il}.attn_norm.weight"))?,
                attn_conv_base: load_df_f32(&cuda, &mut reader, &mut stage, &g, &format!("blk.{il}.attn_conv_base"))?,
                attn_conv_proj: load_df_weight(&cuda, &mut reader, &mut stage, &g, &format!("blk.{il}.attn_conv_proj.weight"))?,
                wq: load_df_weight(&cuda, &mut reader, &mut stage, &g, &format!("blk.{il}.attn_q.weight"))?,
                wk: load_df_weight(&cuda, &mut reader, &mut stage, &g, &format!("blk.{il}.attn_k.weight"))?,
                wv: load_df_weight(&cuda, &mut reader, &mut stage, &g, &format!("blk.{il}.attn_v.weight"))?,
                wo: load_df_weight(&cuda, &mut reader, &mut stage, &g, &format!("blk.{il}.attn_output.weight"))?,
                q_norm: load_df_f32(&cuda, &mut reader, &mut stage, &g, &format!("blk.{il}.attn_q_norm.weight"))?,
                k_norm: load_df_f32(&cuda, &mut reader, &mut stage, &g, &format!("blk.{il}.attn_k_norm.weight"))?,
                ffn_norm: load_df_f32(&cuda, &mut reader, &mut stage, &g, &format!("blk.{il}.ffn_norm.weight"))?,
                ffn_conv_base: load_df_f32(&cuda, &mut reader, &mut stage, &g, &format!("blk.{il}.ffn_conv_base"))?,
                ffn_conv_proj: load_df_weight(&cuda, &mut reader, &mut stage, &g, &format!("blk.{il}.ffn_conv_proj.weight"))?,
                ffn_gate: load_df_weight(&cuda, &mut reader, &mut stage, &g, &format!("blk.{il}.ffn_gate.weight"))?,
                ffn_up: load_df_weight(&cuda, &mut reader, &mut stage, &g, &format!("blk.{il}.ffn_up.weight"))?,
                ffn_down: load_df_weight(&cuda, &mut reader, &mut stage, &g, &format!("blk.{il}.ffn_down.weight"))?,
            });
        }

        let kv_bytes = max_seq * cfg.n_kv_heads * cfg.head_dim * 2;
        let mut k_caches = Vec::with_capacity(cfg.n_layers);
        let mut v_caches = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            k_caches.push(GpuBuf::alloc(&cuda, kv_bytes)?);
            v_caches.push(GpuBuf::alloc(&cuda, kv_bytes)?);
        }
        let scratch = DfScratch::alloc(&cuda, &cfg, max_batch)?;

        let (sel_prev_raw, sel_prev_ty, sel_prev_row_bytes) = load_df_ram(&mut reader, &g, "selector_predecessor.weight")?;
        let (sel_next_raw, sel_next_ty, sel_next_row_bytes) = load_df_ram(&mut reader, &g, "selector_successor.weight")?;

        let vram_bytes = cuda.allocated_bytes().saturating_sub(vram_before);
        eprintln!(
            "[dflash2] Loaded {} | L={} D={} FFN={} H={}/{} HD={} block={} taps={:?} | VRAM {:.1} MiB | RAM sel {:.1} MiB",
            path.file_name().unwrap_or_default().to_string_lossy(),
            cfg.n_layers, cfg.dim, cfg.ffn_dim, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim,
            cfg.block_size, cfg.target_layers,
            vram_bytes as f64 / (1024.0 * 1024.0),
            (sel_prev_raw.len() + sel_next_raw.len()) as f64 / (1024.0 * 1024.0),
        );

        let rank = cfg.selector_rank;
        Ok(Self {
            cfg,
            cuda,
            kernels,
            max_seq,
            kv_pos: 0,
            fc,
            enc_norm,
            output_norm,
            selector_hidden,
            layers,
            k_caches,
            v_caches,
            scratch,
            sel_prev_raw,
            sel_prev_ty,
            sel_prev_row_bytes,
            sel_next_raw,
            sel_next_ty,
            sel_next_row_bytes,
            vram_bytes,
            prev_vec: vec![0.0f32; rank],
            cond_vec: vec![0.0f32; rank],
            succ_vec: vec![0.0f32; rank],
            sync_seq: 0,
            inject_graphs: HashMap::new(),
            draft_graphs: HashMap::new(),
        })
    }

    pub fn reset(&mut self) {
        self.kv_pos = 0;
    }

    /// Returns device buffer `[max_batch, n_taps * dim]` where Qwen4 trunk taps write their stream-mean features!
    #[inline]
    pub fn target_feats_ptr(&self) -> CuDevicePtr {
        self.scratch.target_feats.ptr
    }

    /// Returns tap slot `0..n_taps` if `il` is in `target_layers`.
    #[inline]
    pub fn tap_slot(&self, il: usize) -> Option<usize> {
        self.cfg.target_layers.iter().position(|&t| t == il)
    }

    fn arm_sync_target(&mut self) -> u32 {
        self.sync_seq = self.sync_seq.wrapping_add(1);
        if self.sync_seq == 0 {
            self.sync_seq = 1;
        }
        unsafe {
            std::ptr::write_volatile(self.scratch.h_sync_target.ptr as *mut u32, self.sync_seq);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        self.sync_seq
    }

    fn spin_wait_sync(&self, target: u32) -> Result<(), String> {
        let stream = self.cuda.compute_stream;
        if self.cuda.stream_kick(stream) {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            return Ok(());
        }
        let flag_ptr = self.scratch.h_sync_flag.ptr as *const u32;
        let mut spins = 0u32;
        loop {
            if unsafe { std::ptr::read_volatile(flag_ptr) } == target {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                return Ok(());
            }
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins == 12_000 {
                return self.cuda.sync_stream(stream);
            }
        }
    }

    fn launch_inject_ops(&self, start_pos: usize, d_pos_ptr: CuDevicePtr, b_cnt: usize) -> Result<(), String> {
        let stream = self.cuda.compute_stream;
        let dim = self.cfg.dim as i32;
        let feat_dim = (self.cfg.target_layers.len() * self.cfg.dim) as i32;
        let b_i32 = b_cnt as i32;

        // 1. fc(target_feats) -> enc_norm -> x_q8
        self.kernels.quantize_q8_1(&self.cuda, self.scratch.target_feats.ptr, self.scratch.feats_q8.ptr, feat_dim, b_i32, stream)?;
        self.kernels.gemv(
            &self.cuda, self.fc.ty, self.fc.buf.ptr,
            self.scratch.target_feats.ptr, self.scratch.feats_q8.ptr, self.scratch.x.ptr,
            0, dim, feat_dim, b_i32, false, stream,
        )?;
        self.kernels.rms_norm_and_q8_1(
            &self.cuda, self.scratch.x.ptr, self.enc_norm.ptr,
            0, self.scratch.x_q8.ptr, dim, self.cfg.rms_eps, b_i32, stream,
        )?;

        // 2. Inject K, V into all 5 DFlash2 layers' KV caches at [start_pos .. start_pos + b_cnt)
        let kv_dim = (self.cfg.n_kv_heads * self.cfg.head_dim) as i32;
        for il in 0..self.cfg.n_layers {
            let layer = &self.layers[il];
            self.kernels.gemv(&self.cuda, layer.wk.ty, layer.wk.buf.ptr, 0, self.scratch.x_q8.ptr, self.scratch.k.ptr, 0, kv_dim, dim, b_i32, false, stream)?;
            self.kernels.gemv(&self.cuda, layer.wv.ty, layer.wv.buf.ptr, 0, self.scratch.x_q8.ptr, self.scratch.v.ptr, 0, kv_dim, dim, b_i32, false, stream)?;
            self.kernels.qk_norm_rope_kv_update_f16(
                &self.cuda, 0, self.scratch.k.ptr, self.scratch.v.ptr,
                0, layer.k_norm.ptr, self.k_caches[il].ptr, self.v_caches[il].ptr,
                0, self.cfg.n_kv_heads as i32, self.cfg.head_dim as i32, self.cfg.rope_dim as i32,
                self.cfg.rms_eps, start_pos as i32, d_pos_ptr, self.max_seq as i32, b_i32,
                self.cfg.rope_base, 1.0, 0.0, 1.0, 32.0, 1.0, 0, 0, 0, 0, stream,
            )?;
        }
        Ok(())
    }

    /// Inject `b_cnt` accepted target hidden-state feature rows (`target_feats[0..b_cnt]`) into DFlash2's KV cache
    /// at `start_pos .. start_pos + b_cnt`! CUDA-Graphed + async (0 WDDM host sync!).
    pub fn inject_target_features(&mut self, start_pos: usize, b_cnt: usize) -> Result<(), String> {
        if b_cnt == 0 {
            return Ok(());
        }
        let stream = self.cuda.compute_stream;
        let no_graph = std::env::var("FERROUS_QWEN4_NO_GRAPH").map(|v| v == "1").unwrap_or(false);
        if !no_graph && b_cnt <= 8 {
            unsafe { *(self.scratch.h_pos.ptr as *mut i32).add(1) = start_pos as i32; }
            self.cuda.h2d_async(self.scratch.d_pos.ptr + 4, unsafe { self.scratch.h_pos.ptr.add(4) }, 4, stream)?;
            if !self.inject_graphs.contains_key(&b_cnt) {
                self.cuda.sync_stream(stream)?;
                self.cuda.stream_begin_capture(stream)?;
                self.launch_inject_ops(0, self.scratch.d_pos.ptr + 4, b_cnt)?;
                let g = self.cuda.stream_end_capture(stream)?;
                let exec = self.cuda.graph_instantiate(g)?;
                self.inject_graphs.insert(b_cnt, exec);
            }
            let exec = self.inject_graphs[&b_cnt];
            self.cuda.graph_launch(exec, stream)?;
        } else {
            self.launch_inject_ops(start_pos, 0, b_cnt)?;
        }
        self.kv_pos = start_pos + b_cnt;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_draft_ops(
        &self,
        pos0: usize,
        d_pos_ptr: CuDevicePtr,
        n_d: usize,
        lm_head_ty: GgmlType,
        lm_head_ptr: CuDevicePtr,
        logits_buf: CuDevicePtr,
        vocab_size: usize,
        with_host_signal: bool,
    ) -> Result<(), String> {
        let b_cnt = 1 + n_d;
        let b_i32 = b_cnt as i32;
        let dim = self.cfg.dim as i32;
        let ffn_dim = self.cfg.ffn_dim as i32;
        let h = self.cfg.n_heads as i32;
        let hkv = self.cfg.n_kv_heads as i32;
        let hd = self.cfg.head_dim as i32;
        let q_dim = h * hd;
        let kv_dim = hkv * hd;
        let proj_dim = (2 * self.cfg.conv_kernel * (self.cfg.dim / self.cfg.conv_group)) as i32;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let stream = self.cuda.compute_stream;

        for il in 0..self.cfg.n_layers {
            let layer = &self.layers[il];
            // Pre-Attn RMSNorm + Dynamic Conv In -> Q8_1
            self.kernels.rms_norm_and_q8_1(&self.cuda, self.scratch.x.ptr, layer.attn_norm.ptr, self.scratch.norm_f32.ptr, self.scratch.x_q8.ptr, dim, self.cfg.rms_eps, b_i32, stream)?;
            self.kernels.gemv(&self.cuda, layer.attn_conv_proj.ty, layer.attn_conv_proj.buf.ptr, 0, self.scratch.x_q8.ptr, self.scratch.dyn_buf.ptr, 0, proj_dim, dim, b_i32, false, stream)?;
            self.kernels.df2_grouped_dyn_conv(&self.cuda, self.scratch.norm_f32.ptr, self.scratch.dyn_buf.ptr, layer.attn_conv_base.ptr, 0, self.scratch.x_q8.ptr, dim, self.cfg.conv_kernel as i32, self.cfg.conv_group as i32, 0, b_i32, stream)?;

            // QKV + QK-Norm + RoPE + KV-update + Causal SWA GQA -> Q8_1 + Wo
            self.kernels.gemv(&self.cuda, layer.wq.ty, layer.wq.buf.ptr, 0, self.scratch.x_q8.ptr, self.scratch.q.ptr, 0, q_dim, dim, b_i32, false, stream)?;
            self.kernels.gemv(&self.cuda, layer.wk.ty, layer.wk.buf.ptr, 0, self.scratch.x_q8.ptr, self.scratch.k.ptr, 0, kv_dim, dim, b_i32, false, stream)?;
            self.kernels.gemv(&self.cuda, layer.wv.ty, layer.wv.buf.ptr, 0, self.scratch.x_q8.ptr, self.scratch.v.ptr, 0, kv_dim, dim, b_i32, false, stream)?;
            self.kernels.qk_norm_rope_kv_update_f16(
                &self.cuda, self.scratch.q.ptr, self.scratch.k.ptr, self.scratch.v.ptr,
                layer.q_norm.ptr, layer.k_norm.ptr, self.k_caches[il].ptr, self.v_caches[il].ptr,
                h, hkv, hd, self.cfg.rope_dim as i32, self.cfg.rms_eps,
                pos0 as i32, d_pos_ptr, self.max_seq as i32, b_i32,
                self.cfg.rope_base, 1.0, 0.0, 1.0, 32.0, 1.0, 0, 0, 0, 0, stream,
            )?;
            self.kernels.gqa_attention_f16(
                &self.cuda, self.scratch.q.ptr, self.k_caches[il].ptr, self.v_caches[il].ptr,
                0, 0, 0, self.scratch.x_q8.ptr,
                h, hkv, hd, pos0 as i32, d_pos_ptr, self.cfg.sliding_window as i32, scale, b_i32,
                0, 0, stream,
            )?;
            self.kernels.gemv(&self.cuda, layer.wo.ty, layer.wo.buf.ptr, 0, self.scratch.x_q8.ptr, self.scratch.attn_out.ptr, 0, dim, q_dim, b_i32, false, stream)?;
            // Post-Attn Dynamic Conv Out + Residual Add
            self.kernels.df2_grouped_dyn_conv(&self.cuda, self.scratch.attn_out.ptr, self.scratch.dyn_buf.ptr, layer.attn_conv_base.ptr, self.scratch.conv_out.ptr, 0, dim, self.cfg.conv_kernel as i32, self.cfg.conv_group as i32, 1, b_i32, stream)?;
            self.kernels.vec_add(&self.cuda, self.scratch.x.ptr, self.scratch.conv_out.ptr, b_i32 * dim, stream)?;

            // Pre-FFN RMSNorm + Dynamic Conv In -> Q8_1
            self.kernels.rms_norm_and_q8_1(&self.cuda, self.scratch.x.ptr, layer.ffn_norm.ptr, self.scratch.norm_f32.ptr, self.scratch.x_q8.ptr, dim, self.cfg.rms_eps, b_i32, stream)?;
            self.kernels.gemv(&self.cuda, layer.ffn_conv_proj.ty, layer.ffn_conv_proj.buf.ptr, 0, self.scratch.x_q8.ptr, self.scratch.dyn_buf.ptr, 0, proj_dim, dim, b_i32, false, stream)?;
            self.kernels.df2_grouped_dyn_conv(&self.cuda, self.scratch.norm_f32.ptr, self.scratch.dyn_buf.ptr, layer.ffn_conv_base.ptr, 0, self.scratch.x_q8.ptr, dim, self.cfg.conv_kernel as i32, self.cfg.conv_group as i32, 0, b_i32, stream)?;

            // SwiGLU FFN + Post-FFN Dynamic Conv Out + Residual Add
            self.kernels.gemv(&self.cuda, layer.ffn_gate.ty, layer.ffn_gate.buf.ptr, 0, self.scratch.x_q8.ptr, self.scratch.ffn_g.ptr, 0, ffn_dim, dim, b_i32, false, stream)?;
            self.kernels.gemv(&self.cuda, layer.ffn_up.ty, layer.ffn_up.buf.ptr, 0, self.scratch.x_q8.ptr, self.scratch.ffn_u.ptr, 0, ffn_dim, dim, b_i32, false, stream)?;
            self.kernels.swiglu_and_q8_1(&self.cuda, self.scratch.ffn_g.ptr, self.scratch.ffn_u.ptr, self.scratch.ffn_q8.ptr, ffn_dim, b_i32, stream)?;
            self.kernels.gemv(&self.cuda, layer.ffn_down.ty, layer.ffn_down.buf.ptr, 0, self.scratch.ffn_q8.ptr, self.scratch.attn_out.ptr, 0, dim, ffn_dim, b_i32, false, stream)?;
            self.kernels.df2_grouped_dyn_conv(&self.cuda, self.scratch.attn_out.ptr, self.scratch.dyn_buf.ptr, layer.ffn_conv_base.ptr, self.scratch.conv_out.ptr, 0, dim, self.cfg.conv_kernel as i32, self.cfg.conv_group as i32, 1, b_i32, stream)?;
            self.kernels.vec_add(&self.cuda, self.scratch.x.ptr, self.scratch.conv_out.ptr, b_i32 * dim, stream)?;
        }

        // 3. Final Output Norm + Selector Hidden + Shared LM Head + Exact Top-16 ONLY on draft positions 1..=n_d!
        let n_out = n_d as i32;
        let x_draft = self.scratch.x.ptr + (self.cfg.dim * 4) as u64;
        self.kernels.rms_norm_and_q8_1(&self.cuda, x_draft, self.output_norm.ptr, 0, self.scratch.x_q8.ptr, dim, self.cfg.rms_eps, n_out, stream)?;
        self.kernels.gemv(&self.cuda, self.selector_hidden.ty, self.selector_hidden.buf.ptr, 0, self.scratch.x_q8.ptr, self.scratch.sel_gate.ptr, 0, self.cfg.selector_rank as i32, dim, n_out, false, stream)?;
        self.kernels.gemv(&self.cuda, lm_head_ty, lm_head_ptr, 0, self.scratch.x_q8.ptr, logits_buf, 0, vocab_size as i32, dim, n_out, false, stream)?;
        self.kernels.df2_topk16(&self.cuda, logits_buf, self.scratch.topk_ids.ptr, self.scratch.topk_vals.ptr, vocab_size as i32, n_out, stream)?;

        self.cuda.d2h_async(self.scratch.h_sel_gate.ptr, self.scratch.sel_gate.ptr, n_d * self.cfg.selector_rank * 4, stream)?;
        self.cuda.d2h_async(self.scratch.h_topk_ids.ptr, self.scratch.topk_ids.ptr, n_d * 16 * 4, stream)?;
        self.cuda.d2h_async(self.scratch.h_topk_vals.ptr, self.scratch.topk_vals.ptr, n_d * 16 * 4, stream)?;
        if with_host_signal {
            self.kernels.signal_host_flag(&self.cuda, self.scratch.h_sync_flag.dev_ptr, self.scratch.h_sync_target.dev_ptr, stream)?;
        }
        Ok(())
    }

    /// One-pass parallel block-diffusion draft of `1..=n_draft` coherent tokens starting from `anchor_tok` at `pos0`!
    /// Entire 5-layer denoiser + shared lm_head + topk16 + D2H runs in 1 CUDA Graph launch + zero-trap spin sync!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &mut self,
        anchor_tok: u32,
        pos0: usize,
        n_draft: usize,
        p_min: f32,
        h_emb_ptr: *const u8,
        lm_head_ty: GgmlType,
        lm_head_ptr: CuDevicePtr,
        logits_buf: CuDevicePtr,
        vocab_size: usize,
    ) -> Result<Vec<u32>, String> {
        let n_d = n_draft.min(self.cfg.block_size.saturating_sub(1));
        if n_d == 0 || pos0 + 1 + n_d > self.max_seq {
            return Ok(Vec::new());
        }
        let b_cnt = 1 + n_d;
        let stream = self.cuda.compute_stream;
        let no_graph = std::env::var("FERROUS_QWEN4_NO_GRAPH").map(|v| v == "1").unwrap_or(false);

        // 1. Upload block token embeddings `[anchor_tok, MASK, ..., MASK]` (+ 4-byte pos0 for CUDA Graph!)
        self.cuda.h2d_async(self.scratch.x.ptr, h_emb_ptr, b_cnt * self.cfg.dim * 4, stream)?;

        if !no_graph {
            unsafe { *(self.scratch.h_pos.ptr as *mut i32) = pos0 as i32; }
            self.cuda.h2d_async(self.scratch.d_pos.ptr, self.scratch.h_pos.ptr, 4, stream)?;
            let gkey = (n_d, lm_head_ptr, logits_buf);
            if !self.draft_graphs.contains_key(&gkey) {
                self.cuda.sync_stream(stream)?;
                self.cuda.stream_begin_capture(stream)?;
                self.launch_draft_ops(0, self.scratch.d_pos.ptr, n_d, lm_head_ty, lm_head_ptr, logits_buf, vocab_size, true)?;
                let g = self.cuda.stream_end_capture(stream)?;
                let exec = self.cuda.graph_instantiate(g)?;
                self.draft_graphs.insert(gkey, exec);
            }
            let target = self.arm_sync_target();
            let exec = self.draft_graphs[&gkey];
            self.cuda.graph_launch(exec, stream)?;
            self.spin_wait_sync(target)?;
        } else {
            self.launch_draft_ops(pos0, 0, n_d, lm_head_ty, lm_head_ptr, logits_buf, vocab_size, false)?;
            self.cuda.sync_stream(stream)?;
        }

        // 4. Exact CandidateSelector greedy path walk on CPU (~10 us total, 0 heap allocs!)
        let rank = self.cfg.selector_rank;
        let top_k = self.cfg.selector_top_k.min(16);
        let gates = self.scratch.h_sel_gate.as_f32_slice();
        let ids_slice = unsafe { std::slice::from_raw_parts(self.scratch.h_topk_ids.ptr as *const i32, n_d * 16) };
        let vals_slice = self.scratch.h_topk_vals.as_f32_slice();

        let mut scores = [0.0f32; 16];
        let mut out_drafts = Vec::with_capacity(n_d);
        let mut prev_tok = anchor_tok as usize;

        for p in 0..n_d {
            let p_off = prev_tok * self.sel_prev_row_bytes;
            if p_off + self.sel_prev_row_bytes > self.sel_prev_raw.len() {
                break;
            }
            dequantize_row(self.sel_prev_ty, &self.sel_prev_raw[p_off..p_off + self.sel_prev_row_bytes], &mut self.prev_vec);
            let gate_row = &gates[p * rank..(p + 1) * rank];
            for r in 0..rank {
                self.cond_vec[r] = self.prev_vec[r] * gate_row[r];
            }

            let mut best_k = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for k in 0..top_k {
                let cid = ids_slice[p * 16 + k] as usize;
                let s_off = cid * self.sel_next_row_bytes;
                let mut trans = 0.0f32;
                if s_off + self.sel_next_row_bytes <= self.sel_next_raw.len() {
                    dequantize_row(self.sel_next_ty, &self.sel_next_raw[s_off..s_off + self.sel_next_row_bytes], &mut self.succ_vec);
                    for r in 0..rank {
                        trans += self.succ_vec[r] * self.cond_vec[r];
                    }
                }
                let sc = vals_slice[p * 16 + k] * self.cfg.logit_scale + trans;
                scores[k] = sc;
                if sc > best_s {
                    best_s = sc;
                    best_k = k;
                }
            }

            if p_min > 0.0 {
                let mut sum_e = 0.0f32;
                for k in 0..top_k {
                    sum_e += (scores[k] - best_s).exp();
                }
                if 1.0 / sum_e < p_min {
                    break;
                }
            }

            let chosen = ids_slice[p * 16 + best_k] as u32;
            out_drafts.push(chosen);
            prev_tok = chosen as usize;
        }

        Ok(out_drafts)
    }
}

impl Drop for DFlash2Drafter {
    fn drop(&mut self) {
        let _ = self.cuda.sync_stream(self.cuda.compute_stream);
        for (_, g) in self.inject_graphs.drain() {
            self.cuda.graph_exec_destroy(g);
        }
        for (_, g) in self.draft_graphs.drain() {
            self.cuda.graph_exec_destroy(g);
        }
        self.scratch.free_with(&self.cuda);
        self.fc.buf.free_with(&self.cuda);
        self.enc_norm.free_with(&self.cuda);
        self.output_norm.free_with(&self.cuda);
        self.selector_hidden.buf.free_with(&self.cuda);
        for kc in &mut self.k_caches { kc.free_with(&self.cuda); }
        for vc in &mut self.v_caches { vc.free_with(&self.cuda); }
        for l in &mut self.layers {
            l.attn_norm.free_with(&self.cuda);
            l.attn_conv_base.free_with(&self.cuda);
            l.attn_conv_proj.buf.free_with(&self.cuda);
            l.wq.buf.free_with(&self.cuda);
            l.wk.buf.free_with(&self.cuda);
            l.wv.buf.free_with(&self.cuda);
            l.wo.buf.free_with(&self.cuda);
            l.q_norm.free_with(&self.cuda);
            l.k_norm.free_with(&self.cuda);
            l.ffn_norm.free_with(&self.cuda);
            l.ffn_conv_base.free_with(&self.cuda);
            l.ffn_conv_proj.buf.free_with(&self.cuda);
            l.ffn_gate.buf.free_with(&self.cuda);
            l.ffn_up.buf.free_with(&self.cuda);
            l.ffn_down.buf.free_with(&self.cuda);
        }
    }
}
