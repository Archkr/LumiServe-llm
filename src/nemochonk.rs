use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::cuda::{CuDevicePtr, CudaContext, GpuBuf, PinnedBuf};
use crate::gguf::{GgufFile, GgufSplitMeta, TensorInfo};
use crate::gpu_ops::{GpuKernels, NemoMoeDownArgs16, NemoMoeUpArgs16};
use crate::model::{GpuWeight, LoadOptions};
use crate::profiler::{RunStats, dur_s, get_process_ram_bytes, get_system_ram_bytes};
use crate::quant::{
    CpuPool, CpuQ8Block, GgmlType, KvQuant, dequantize_row, quantize_f32_to_cpu_q8,
    vec_dot_quant_2row_b1_dispatched, vec_dot_quant_multi_dispatched,
};
use crate::sampler::Sampler;
use crate::spec::{SpecMode, propose_ngram, propose_ngram_chained, propose_ngram_mod};
use crate::tiered::{
    AlignedLoadBuf, DirectReadRaw, ExpertKey, MultiShardNvmeReader, RamExpertCache,
    ShardDirectReadRaw, VramExpertCache, VramExpertPtrs,
};
use crate::tokenizer::Tokenizer;
use crate::vision::{MultimodalPrompt, VisionEncoder};

#[derive(Debug, Clone)]
pub struct NemoChonkConfig {
    pub n_layers: usize,             // 40 trunk blocks (blk.0..39)
    pub n_layers_all: usize,         // 41 (includes blk.40 MTP if present)
    pub has_mtp: bool,               // nextn_predict_layers >= 1
    pub dim: usize,                  // 3072
    pub hc_mult: usize,              // 3 (wide residual streams)
    pub vocab_size: usize,           // 262144
    pub n_heads: usize,              // 16
    pub n_kv_heads_per_layer: Vec<usize>, // 0 = GDP recurrent, 1 = MQA+DSA
    pub head_dim: usize,             // 256
    pub rms_eps: f32,                // 1e-5
    pub norm_eps: f32,               // 1e-6 (DSA indexer LayerNorm)
    pub indexer_n_head: usize,       // 4
    pub indexer_head_dim: usize,     // 128
    pub indexer_top_k: usize,        // 2048
    pub ssm_conv_kernel: usize,      // 4
    pub ssm_d_state: usize,          // 128 (qk_head_dim)
    pub ssm_n_group: usize,          // 24  (n_qk_heads)
    pub ssm_dt_rank: usize,          // 24  (n_v_heads)
    pub ssm_d_inner: usize,          // 1536 (24 * 64)
    pub ssm_v_head_dim: usize,       // 64
    pub ssm_householder_count: usize, // 3
    pub ssm_decay_min: f32,          // 0.0 = disabled, < 0 = lower clamp
    pub is_recurrent: Vec<bool>,     // [n_layers_all]
    pub ffn_dim: Vec<usize>,         // [n_layers_all] (12288 on dense '-', else 0)
    pub exp_ffn_dim: Vec<usize>,     // [n_layers_all] (4096 on MoE 'E', else 0)
    pub n_experts: usize,            // 512
    pub n_experts_used: usize,       // 10
    pub n_expert_shared: usize,      // 1
    pub moe_latent_dim: usize,       // 768
    pub expert_weights_scale: f32,   // 3.16
    pub expert_weights_norm: bool,   // true (NORMALIZED_SIGMOID)
    pub router_bias_on_logits: bool, // false ("score") or true ("logit")
    pub relu_clamp: f32,             // 16.0
}

impl NemoChonkConfig {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
        let p = "nemochonk";
        let n_layers_all = g
            .get_u32(&format!("{p}.block_count"))
            .ok_or("missing nemochonk.block_count")? as usize;
        let nextn = g.get_u32(&format!("{p}.nextn_predict_layers")).unwrap_or(0) as usize;
        if nextn > 1 || n_layers_all <= nextn {
            return Err(format!("Invalid NemoChonk layer counts: block_count={n_layers_all}, nextn={nextn}"));
        }
        let n_layers = n_layers_all - nextn;
        let dim = g
            .get_u32(&format!("{p}.embedding_length"))
            .ok_or("missing nemochonk.embedding_length")? as usize;
        let hc_mult = g.get_u32(&format!("{p}.hyper_connection.count")).unwrap_or(3) as usize;
        let n_heads = g
            .get_u32(&format!("{p}.attention.head_count"))
            .ok_or("missing nemochonk.attention.head_count")? as usize;
        let kv_arr = g
            .get_u32_or_arr(&format!("{p}.attention.head_count_kv"), n_layers_all)
            .ok_or("missing nemochonk.attention.head_count_kv")?;
        let n_kv_heads_per_layer: Vec<usize> = kv_arr.into_iter().map(|v| v as usize).collect();
        if n_kv_heads_per_layer.len() < n_layers_all {
            return Err("nemochonk.attention.head_count_kv length mismatch".into());
        }
        let head_dim = g.get_u32(&format!("{p}.attention.key_length")).unwrap_or(256) as usize;
        let rms_eps = g
            .get_f32(&format!("{p}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);
        let norm_eps = g
            .get_f32(&format!("{p}.attention.layer_norm_epsilon"))
            .unwrap_or(1e-6);

        let indexer_n_head = g.get_u32(&format!("{p}.attention.indexer.head_count")).unwrap_or(4) as usize;
        let indexer_head_dim = g.get_u32(&format!("{p}.attention.indexer.key_length")).unwrap_or(128) as usize;
        let indexer_top_k = g.get_u32(&format!("{p}.attention.indexer.top_k")).unwrap_or(2048) as usize;

        let ssm_conv_kernel = g.get_u32(&format!("{p}.ssm.conv_kernel")).unwrap_or(4) as usize;
        let ssm_d_state = g.get_u32(&format!("{p}.ssm.state_size")).unwrap_or(128) as usize;
        let ssm_n_group = g.get_u32(&format!("{p}.ssm.group_count")).unwrap_or(24) as usize;
        let ssm_dt_rank = g.get_u32(&format!("{p}.ssm.time_step_rank")).unwrap_or(ssm_n_group as u32) as usize;
        let ssm_d_inner = g.get_u32(&format!("{p}.ssm.inner_size")).unwrap_or((64 * ssm_n_group) as u32) as usize;
        let ssm_decay_min = g.get_f32(&format!("{p}.ssm.decay_min")).unwrap_or(0.0);

        if ssm_d_state != 128 || ssm_conv_kernel != 4 || ssm_dt_rank != ssm_n_group || ssm_d_inner != 64 * ssm_n_group {
            return Err(format!(
                "Unsupported NemoChonk GDP config: d_state={ssm_d_state}, conv={ssm_conv_kernel}, h={ssm_n_group}, dt_rank={ssm_dt_rank}, d_inner={ssm_d_inner}"
            ));
        }
        if hc_mult == 0 || hc_mult > 4 {
            return Err(format!("Unsupported NemoChonk hyper_connection.count={hc_mult}"));
        }

        let is_recurrent: Vec<bool> = (0..n_layers_all).map(|i| n_kv_heads_per_layer[i] == 0).collect();
        let ffn_dim: Vec<usize> = g
            .get_u32_or_arr(&format!("{p}.feed_forward_length"), n_layers_all)
            .unwrap_or_else(|| vec![0; n_layers_all])
            .into_iter()
            .map(|v| v as usize)
            .collect();
        let exp_ffn_dim: Vec<usize> = g
            .get_u32_or_arr(&format!("{p}.expert_feed_forward_length"), n_layers_all)
            .unwrap_or_else(|| vec![0; n_layers_all])
            .into_iter()
            .map(|v| v as usize)
            .collect();

        let n_experts = g.get_u32(&format!("{p}.expert_count")).unwrap_or(512) as usize;
        let n_experts_used = g.get_u32(&format!("{p}.expert_used_count")).unwrap_or(10) as usize;
        let n_expert_shared = g.get_u32(&format!("{p}.expert_shared_count")).unwrap_or(1) as usize;
        let moe_latent_dim = g
            .get_u32(&format!("{p}.moe_latent_size"))
            .or_else(|| g.get_u32(&format!("{p}.expert_latent_length")))
            .unwrap_or(768) as usize;
        let expert_weights_scale = g.get_f32(&format!("{p}.expert_weights_scale")).unwrap_or(3.16);
        let expert_weights_norm = g.get_bool(&format!("{p}.expert_weights_norm")).unwrap_or(true);
        let router_bias_space = g.get_str(&format!("{p}.router_bias_space")).unwrap_or("score");
        if router_bias_space != "score" && router_bias_space != "logit" {
            return Err(format!("Unsupported nemochonk.router_bias_space: {router_bias_space}"));
        }
        let router_bias_on_logits = router_bias_space == "logit";

        let vocab_size = g.tensor("token_embd.weight")?.dims[1] as usize;
        let has_mtp = nextn >= 1 && g.has_tensor(&format!("blk.{n_layers}.nextn.eh_proj.weight"));

        Ok(Self {
            n_layers,
            n_layers_all,
            has_mtp,
            dim,
            hc_mult,
            vocab_size,
            n_heads,
            n_kv_heads_per_layer,
            head_dim,
            rms_eps,
            norm_eps,
            indexer_n_head,
            indexer_head_dim,
            indexer_top_k,
            ssm_conv_kernel,
            ssm_d_state,
            ssm_n_group,
            ssm_dt_rank,
            ssm_d_inner,
            ssm_v_head_dim: 64,
            ssm_householder_count: 3,
            ssm_decay_min,
            is_recurrent,
            ffn_dim,
            exp_ffn_dim,
            n_experts,
            n_experts_used,
            n_expert_shared,
            moe_latent_dim,
            expert_weights_scale,
            expert_weights_norm,
            router_bias_on_logits,
            relu_clamp: 16.0,
        })
    }

    #[inline]
    pub fn gdp_conv_channels(&self) -> usize {
        let d_q = self.ssm_n_group * self.ssm_d_state;
        let d_k = self.ssm_householder_count * d_q;
        let d_v = self.ssm_householder_count * self.ssm_d_inner;
        d_q + d_k + d_v
    }

    #[inline]
    pub fn max_dense_ffn_dim(&self) -> usize {
        self.ffn_dim.iter().copied().max().unwrap_or(0)
    }

    #[inline]
    pub fn max_exp_ffn_dim(&self) -> usize {
        self.exp_ffn_dim.iter().copied().max().unwrap_or(0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct NemoExpertDiskLoc {
    pub up_shard: u16,
    pub down_shard: u16,
    pub up_off: u64,
    pub down_off: u64,
    pub up_bytes: usize,
    pub down_bytes: usize,
}

impl NemoExpertDiskLoc {
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.up_bytes + self.down_bytes
    }
}

/// Exact NemoChonk sigmoid top-K routing (matches llama.cpp PR #35025 build_moe_ffn):
/// - `probs[e] = sigmoid(logits[e])`
/// - `selection[e] = (router_bias_on_logits ? logits[e] : probs[e]) + bias[e]`
/// - Select `top_k` by `selection[e]`, gather unbiased `probs[e]`
/// - Optionally L1-normalize (`NORMALIZED_SIGMOID`), then multiply by `weights_scale` (`3.16`)
pub fn route_nemochonk_topk(
    router_logits: &[f32],
    exp_probs_b: &[f32],
    n_exp: usize,
    top_k: usize,
    b_cnt: usize,
    router_bias_on_logits: bool,
    weights_norm: bool,
    weights_scale: f32,
) -> HashMap<usize, Vec<(usize, f32)>> {
    let mut routes: HashMap<usize, Vec<(usize, f32)>> = HashMap::with_capacity(top_k * b_cnt);
    let mut probs = vec![0.0f32; n_exp];
    let mut sel = vec![(0usize, 0.0f32); n_exp];

    for bi in 0..b_cnt {
        let row = &router_logits[bi * n_exp..(bi + 1) * n_exp];
        for e in 0..n_exp {
            let l = row[e];
            let p = 1.0f32 / (1.0f32 + (-l).exp());
            probs[e] = p;
            let base = if router_bias_on_logits { l } else { p };
            let b = exp_probs_b.get(e).copied().unwrap_or(0.0);
            sel[e] = (e, base + b);
        }
        sel.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let mut wsum = 0.0f32;
        for k in 0..top_k {
            wsum += probs[sel[k].0];
        }
        let norm = if weights_norm {
            weights_scale / wsum.max(6.103515625e-5f32)
        } else {
            weights_scale
        };
        for k in 0..top_k {
            let eid = sel[k].0;
            routes.entry(eid).or_default().push((bi, probs[eid] * norm));
        }
    }
    routes
}

#[inline]
pub fn clamped_relu2_scalar(x: f32, limit: f32) -> f32 {
    if x <= 0.0 {
        0.0
    } else {
        let y = if limit > 0.0 { limit * (x / limit).tanh() } else { x };
        y * y
    }
}

struct StaticHcWeights {
    read: GpuBuf,  // [S] F32
    write: GpuBuf, // [S] F32
    mix: GpuBuf,   // [S, S] F32
}

impl StaticHcWeights {
    fn free_with(&mut self, ctx: &CudaContext) {
        self.read.free_with(ctx);
        self.write.free_with(ctx);
        self.mix.free_with(ctx);
    }
}

enum NemoMixer {
    Gdp {
        gdp_idx: usize,
        wq: GpuWeight,
        wk: GpuWeight,
        wv: GpuWeight,
        wo: GpuWeight,
        wg: GpuWeight,
        conv1d: GpuBuf,
        ssm_alpha: GpuWeight,
        ssm_beta: GpuWeight,
        ssm_a: GpuBuf,
        ssm_dt_b: GpuBuf,
        ssm_norm: GpuBuf,
    },
    DsaMqa {
        attn_idx: usize,
        wq: GpuWeight,
        wk: GpuWeight,
        wv: GpuWeight,
        wo: GpuWeight,
        idx_q_norm: Option<GpuBuf>,
        idx_q_norm_b: Option<GpuBuf>,
        idx_k_norm: Option<GpuBuf>,
        idx_k_norm_b: Option<GpuBuf>,
        idx_q_b: Option<GpuWeight>,
        idx_k: Option<GpuWeight>,
        idx_proj: Option<GpuWeight>,
    },
}

struct LatentMoeWeights {
    ffn_norm: GpuBuf,
    hc_ffn: Option<StaticHcWeights>,
    hc_moe_read: Option<GpuBuf>,
    pre_exp_norm: Option<GpuBuf>,
    router: GpuWeight,
    exp_probs_b_cpu: Vec<f32>,
    latent_down: GpuWeight,
    latent_up: GpuWeight,
    routed_norm: GpuBuf,
    shexp_up: GpuWeight,
    shexp_down: GpuWeight,
    exp_ffn_dim: usize,
    up_ty: GgmlType,
    down_ty: GgmlType,
    expert_locs: Vec<NemoExpertDiskLoc>,
}

impl LatentMoeWeights {
    fn free_with(&mut self, ctx: &CudaContext) {
        self.ffn_norm.free_with(ctx);
        if let Some(ref mut hc) = self.hc_ffn {
            hc.free_with(ctx);
        }
        if let Some(ref mut b) = self.hc_moe_read {
            b.free_with(ctx);
        }
        if let Some(ref mut b) = self.pre_exp_norm {
            b.free_with(ctx);
        }
        self.router.buf.free_with(ctx);
        self.latent_down.buf.free_with(ctx);
        self.latent_up.buf.free_with(ctx);
        self.routed_norm.free_with(ctx);
        self.shexp_up.buf.free_with(ctx);
        self.shexp_down.buf.free_with(ctx);
    }
}

enum NemoFfn {
    None,
    Dense {
        ffn_norm: GpuBuf,
        hc_ffn: StaticHcWeights,
        up: GpuWeight,
        down: GpuWeight,
        ffn_dim: usize,
    },
    LatentMoe(LatentMoeWeights),
}

struct NemoLayer {
    attn_norm: GpuBuf,
    hc_attn: StaticHcWeights,
    mixer: NemoMixer,
    ffn: NemoFfn,
}

struct GdpStateSlot {
    s_state: GpuBuf,   // [H=24, S_v=64, S_k=128] F32 = 0.75 MiB
    conv: GpuBuf,      // [3, C=16896] F32
    conv_pend: GpuBuf, // [3 + max_batch, C=16896] F32
    pend_k: GpuBuf,    // [max_batch * 3, 24, 128] F32
    pend_v: GpuBuf,    // [max_batch * 3, 24, 64] F32
    pend_gb: GpuBuf,   // [max_batch * 3, 2, 24] F32
}

struct NemoMtpBlock {
    eh_proj: GpuWeight,
    enorm: GpuBuf,
    hnorm: GpuBuf,
    shared_head_norm: GpuBuf,
    attn_norm: GpuBuf,
    wq: GpuWeight,
    wk: GpuWeight,
    wv: GpuWeight,
    wo: GpuWeight,
    moe: LatentMoeWeights,
    k_cache: GpuBuf,
    v_cache: GpuBuf,
    kv_pos: usize,
    vram_cache: VramExpertCache,
    ram_cache: RamExpertCache,
    nvme_reader: MultiShardNvmeReader,
}

struct NemoScratch {
    max_batch: usize,  // Prefill batch size (up to 512 — amortizes 512 MoE experts across huge prompt chunks!)
    spec_batch: usize, // Speculative decode / logits / GDP pending batch size (8)
    dsa_chunk: usize,  // Sub-chunk size for DSA indexer scoring/top-K (16 -> keeps idx_scores tiny at 50K+ ctx!)
    streams: GpuBuf,      // [B, HC=3, D=3072]
    h_nextn: GpuBuf,      // [B, D=3072] (post-output_norm trunk output for MTP!)
    pending_h: GpuBuf,    // [D=3072]    (cross-step MTP carryover h)
    mtp_x: GpuBuf,        // [B, D=3072]
    mtp_attn_res: GpuBuf, // [B, D=3072]
    mtp_h_out: GpuBuf,    // [B, D=3072]
    mtp_eh_f32: GpuBuf,   // [B, 2*D=6144]
    mtp_eh_q8: GpuBuf,    // [B, (2*D)/32 * 40]
    cur: GpuBuf,          // [B, D=3072]
    cur_q8: GpuBuf,       // [B, D/32 * 40]
    shortcut: GpuBuf,     // [B, D=3072]
    shortcut_q8: GpuBuf,  // [B, D/32 * 40]
    blk_out: GpuBuf,      // [B, D=3072]
    // GDP / MQA scratch
    gdp_q: GpuBuf,        // [B, max(H_gdp*128, n_heads*head_dim)] = [B, 4096]
    gdp_k: GpuBuf,        // [B, R*H_gdp*128] = [B, 9216]
    gdp_v: GpuBuf,        // [B, R*H_gdp*64]  = [B, 4608]
    gdp_gate: GpuBuf,     // [B, H_gdp*64]    = [B, 1536]
    gdp_alpha: GpuBuf,    // [B, H_gdp]       = [B, 24]
    gdp_beta: GpuBuf,     // [B, R*H_gdp]     = [B, 72]
    conv_out: GpuBuf,     // [B, C=16896]
    gdp_out: GpuBuf,      // [B, max(H_gdp*64, n_heads*head_dim)] = [B, 4096]
    gdp_out_q8: GpuBuf,   // [B, max(H_gdp*64, n_heads*head_dim)/32 * 40]
    // DSA indexer scratch (allocated only if max_seq > indexer_top_k!)
    idx_qn_f32: Option<GpuBuf>,
    idx_qn_q8: Option<GpuBuf>,
    idx_q: Option<GpuBuf>,
    idx_k: Option<GpuBuf>,
    idx_w: Option<GpuBuf>,
    idx_scores: Option<GpuBuf>,
    idx_topk: Option<GpuBuf>,
    h_idx_scores: Option<PinnedBuf>,
    h_idx_topk: Option<PinnedBuf>,
    // Dense FFN / Shared Expert / Latent MoE scratch
    ffn_mid: GpuBuf,      // [B, max(dense_ffn, exp_ffn)] = [B, 12288]
    ffn_mid_q8: GpuBuf,   // [B, max(dense_ffn, exp_ffn)/32 * 40]
    shexp_out: GpuBuf,    // [B, D=3072]
    router: GpuBuf,       // [B, n_experts=512]
    latent_in: GpuBuf,    // [B, latent=768]
    latent_in_q8: GpuBuf, // [B, latent/32 * 40]
    latent_acc: GpuBuf,   // [B, latent=768]
    latent_norm: GpuBuf,  // [B, latent=768]
    latent_norm_q8: GpuBuf, // [B, latent/32 * 40]
    moe_mid: GpuBuf,      // [16, exp_ffn=4096]
    moe_mid_q8: GpuBuf,   // [16, exp_ffn/32 * 40]
    moe_tmp: GpuBuf,      // [B, latent=768]
    logits: GpuBuf,       // [B, vocab_size]
    argmax_out: GpuBuf,   // [B] i32
    argmax_prob: GpuBuf,  // [B] f32
    p0_sink: GpuBuf,      // [64] f32
    // Pinned host staging
    h_emb: PinnedBuf,           // [B, D=3072]
    h_router: PinnedBuf,        // [B, n_experts=512]
    h_latent_in: PinnedBuf,     // [B, latent=768]
    h_latent_delta: PinnedBuf,  // [B, latent=768]
    h_logits: PinnedBuf,        // [B, vocab_size]
    h_argmax: PinnedBuf,        // [B] i32
    h_argmax_prob: PinnedBuf,   // [B] f32
}

impl NemoScratch {
    fn alloc(
        ctx: &CudaContext,
        cfg: &NemoChonkConfig,
        max_seq: usize,
        max_batch: usize,
        spec_batch: usize,
        load_mtp: bool,
    ) -> Result<Self, String> {
        let b = max_batch;
        let sb = spec_batch;
        let mtp_b = if load_mtp { b } else { 1 };
        let dsa_chunk = 16usize.min(b);
        let q8 = 40usize;
        let attn_dim = cfg.n_heads * cfg.head_dim; // 4096
        let gdp_q_dim = (cfg.ssm_n_group * cfg.ssm_d_state).max(attn_dim);
        let gdp_k_dim = cfg.ssm_householder_count * cfg.ssm_n_group * cfg.ssm_d_state;
        let gdp_v_dim = cfg.ssm_householder_count * cfg.ssm_d_inner;
        let conv_c = cfg.gdp_conv_channels();
        let max_out_dim = cfg.ssm_d_inner.max(attn_dim);
        let max_ffn = cfg.max_dense_ffn_dim().max(cfg.max_exp_ffn_dim()).max(cfg.dim);
        let exp_ffn = cfg.max_exp_ffn_dim().max(256);
        let latent = cfg.moe_latent_dim;

        let need_dsa = max_seq > cfg.indexer_top_k;
        let (idx_qn_f32, idx_qn_q8, idx_q, idx_k, idx_w, idx_scores, idx_topk, h_idx_scores, h_idx_topk) =
            if need_dsa {
                (
                    Some(GpuBuf::alloc(ctx, b * cfg.dim * 4)?),
                    Some(GpuBuf::alloc(ctx, b * (cfg.dim / 32) * q8)?),
                    Some(GpuBuf::alloc(ctx, b * cfg.indexer_n_head * cfg.indexer_head_dim * 4)?),
                    Some(GpuBuf::alloc(ctx, b * cfg.indexer_head_dim * 4)?),
                    Some(GpuBuf::alloc(ctx, b * cfg.indexer_n_head * 4)?),
                    Some(GpuBuf::alloc(ctx, dsa_chunk * max_seq * 4)?),
                    Some(GpuBuf::alloc(ctx, dsa_chunk * cfg.indexer_top_k * 4)?),
                    Some(PinnedBuf::alloc(ctx, dsa_chunk * max_seq * 4)?),
                    Some(PinnedBuf::alloc(ctx, dsa_chunk * cfg.indexer_top_k * 4)?),
                )
            } else {
                (None, None, None, None, None, None, None, None, None)
            };

        Ok(Self {
            max_batch: b,
            spec_batch: sb,
            dsa_chunk,
            streams: GpuBuf::alloc(ctx, b * cfg.hc_mult * cfg.dim * 4)?,
            h_nextn: GpuBuf::alloc(ctx, b * cfg.dim * 4)?,
            pending_h: GpuBuf::alloc(ctx, cfg.dim * 4)?,
            mtp_x: GpuBuf::alloc(ctx, mtp_b * cfg.dim * 4)?,
            mtp_attn_res: GpuBuf::alloc(ctx, mtp_b * cfg.dim * 4)?,
            mtp_h_out: GpuBuf::alloc(ctx, mtp_b * cfg.dim * 4)?,
            mtp_eh_f32: GpuBuf::alloc(ctx, mtp_b * 2 * cfg.dim * 4)?,
            mtp_eh_q8: GpuBuf::alloc(ctx, mtp_b * ((2 * cfg.dim) / 32) * q8)?,
            cur: GpuBuf::alloc(ctx, b * cfg.dim * 4)?,
            cur_q8: GpuBuf::alloc(ctx, b * (cfg.dim / 32) * q8)?,
            shortcut: GpuBuf::alloc(ctx, b * cfg.dim * 4)?,
            shortcut_q8: GpuBuf::alloc(ctx, b * (cfg.dim / 32) * q8)?,
            blk_out: GpuBuf::alloc(ctx, b * cfg.dim * 4)?,
            gdp_q: GpuBuf::alloc(ctx, b * gdp_q_dim * 4)?,
            gdp_k: GpuBuf::alloc(ctx, b * gdp_k_dim * 4)?,
            gdp_v: GpuBuf::alloc(ctx, b * gdp_v_dim * 4)?,
            gdp_gate: GpuBuf::alloc(ctx, b * cfg.ssm_d_inner * 4)?,
            gdp_alpha: GpuBuf::alloc(ctx, b * cfg.ssm_n_group * 4)?,
            gdp_beta: GpuBuf::alloc(ctx, b * cfg.ssm_householder_count * cfg.ssm_n_group * 4)?,
            conv_out: GpuBuf::alloc(ctx, b * conv_c * 4)?,
            gdp_out: GpuBuf::alloc(ctx, b * max_out_dim * 4)?,
            gdp_out_q8: GpuBuf::alloc(ctx, b * (max_out_dim / 32) * q8)?,
            idx_qn_f32,
            idx_qn_q8,
            idx_q,
            idx_k,
            idx_w,
            idx_scores,
            idx_topk,
            h_idx_scores,
            h_idx_topk,
            ffn_mid: GpuBuf::alloc(ctx, b * max_ffn * 4)?,
            ffn_mid_q8: GpuBuf::alloc(ctx, b * (max_ffn / 32) * q8)?,
            shexp_out: GpuBuf::alloc(ctx, b * cfg.dim * 4)?,
            router: GpuBuf::alloc(ctx, b * cfg.n_experts * 4)?,
            latent_in: GpuBuf::alloc(ctx, b * latent * 4)?,
            latent_in_q8: GpuBuf::alloc(ctx, b * (latent / 32) * q8)?,
            latent_acc: GpuBuf::alloc(ctx, b * latent * 4)?,
            latent_norm: GpuBuf::alloc(ctx, b * latent * 4)?,
            latent_norm_q8: GpuBuf::alloc(ctx, b * (latent / 32) * q8)?,
            moe_mid: GpuBuf::alloc(ctx, 16 * exp_ffn * 4)?,
            moe_mid_q8: GpuBuf::alloc(ctx, 16 * (exp_ffn / 32) * q8)?,
            moe_tmp: GpuBuf::alloc(ctx, b * latent * 4)?,
            logits: GpuBuf::alloc(ctx, sb * cfg.vocab_size * 4)?,
            argmax_out: GpuBuf::alloc(ctx, sb * 4)?,
            argmax_prob: GpuBuf::alloc(ctx, sb * 4)?,
            p0_sink: GpuBuf::alloc(ctx, 256)?,
            h_emb: PinnedBuf::alloc(ctx, b * cfg.dim * 4)?,
            h_router: PinnedBuf::alloc(ctx, b * cfg.n_experts * 4)?,
            h_latent_in: PinnedBuf::alloc(ctx, b * latent * 4)?,
            h_latent_delta: PinnedBuf::alloc(ctx, b * latent * 4)?,
            h_logits: PinnedBuf::alloc(ctx, sb * cfg.vocab_size * 4)?,
            h_argmax: PinnedBuf::alloc(ctx, sb * 4)?,
            h_argmax_prob: PinnedBuf::alloc(ctx, sb * 4)?,
        })
    }

    fn free_with(&mut self, ctx: &CudaContext) {
        for g in [
            &mut self.streams, &mut self.h_nextn, &mut self.pending_h, &mut self.mtp_x,
            &mut self.mtp_attn_res, &mut self.mtp_h_out, &mut self.mtp_eh_f32, &mut self.mtp_eh_q8,
            &mut self.cur, &mut self.cur_q8, &mut self.shortcut, &mut self.shortcut_q8,
            &mut self.blk_out, &mut self.gdp_q, &mut self.gdp_k, &mut self.gdp_v,
            &mut self.gdp_gate, &mut self.gdp_alpha, &mut self.gdp_beta, &mut self.conv_out,
            &mut self.gdp_out, &mut self.gdp_out_q8, &mut self.ffn_mid, &mut self.ffn_mid_q8,
            &mut self.shexp_out, &mut self.router, &mut self.latent_in, &mut self.latent_in_q8,
            &mut self.latent_acc, &mut self.latent_norm, &mut self.latent_norm_q8,
            &mut self.moe_mid, &mut self.moe_mid_q8, &mut self.moe_tmp,
            &mut self.logits, &mut self.argmax_out, &mut self.argmax_prob, &mut self.p0_sink,
        ] {
            g.free_with(ctx);
        }
        for opt in [
            &mut self.idx_qn_f32, &mut self.idx_qn_q8, &mut self.idx_q, &mut self.idx_k,
            &mut self.idx_w, &mut self.idx_scores, &mut self.idx_topk,
        ] {
            if let Some(g) = opt.as_mut() {
                g.free_with(ctx);
            }
        }
        if let Some(p) = self.h_idx_scores.as_mut() { p.free_with(ctx); }
        if let Some(p) = self.h_idx_topk.as_mut() { p.free_with(ctx); }
        for p in [
            &mut self.h_emb, &mut self.h_router, &mut self.h_latent_in,
            &mut self.h_latent_delta, &mut self.h_logits, &mut self.h_argmax, &mut self.h_argmax_prob,
        ] {
            p.free_with(ctx);
        }
    }
}

struct LongPrefillScratch {
    max_win: usize,          // Max tokens per layer-by-layer macro-window (up to 12,288!)
    max_m_chunk: usize,      // Max routed tokens per expert launch (512)
    latent_in: GpuBuf,       // [max_win, latent=768] F32 (36 MiB @ 12288)
    latent_acc: GpuBuf,      // [max_win, latent=768] F32 (36 MiB @ 12288)
    moe_mid: GpuBuf,         // [512, exp_ffn=4096] F32 (8 MiB)
    tok_idx: [GpuBuf; 2],    // [512] I32 x2
    weights: [GpuBuf; 2],    // [512] F32 x2
    exp_up: [GpuBuf; 2],     // [max_u_bytes] x2 (3.2 MiB)
    exp_down: [GpuBuf; 2],   // [max_d_bytes] x2 (3.2 MiB)
    h_tok_idx: [PinnedBuf; 2],
    h_weights: [PinnedBuf; 2],
    h_exp_up: [PinnedBuf; 2],
    h_exp_down: [PinnedBuf; 2],
    h_streams_stage: PinnedBuf, // [max_batch, HC=3, D=3072] F32 pinned bounce buffer
}

impl LongPrefillScratch {
    fn alloc(
        ctx: &CudaContext,
        cfg: &NemoChonkConfig,
        max_win: usize,
        micro_batch: usize,
        max_u_bytes: usize,
        max_d_bytes: usize,
    ) -> Result<Self, String> {
        let max_m_chunk = 512usize;
        let latent = cfg.moe_latent_dim;
        let exp_ffn = cfg.max_exp_ffn_dim().max(256);
        let u_sz = max_u_bytes.max(64);
        let d_sz = max_d_bytes.max(64);
        Ok(Self {
            max_win,
            max_m_chunk,
            latent_in: GpuBuf::alloc(ctx, max_win * latent * 4)?,
            latent_acc: GpuBuf::alloc(ctx, max_win * latent * 4)?,
            moe_mid: GpuBuf::alloc(ctx, max_m_chunk * exp_ffn * 4)?,
            tok_idx: [GpuBuf::alloc(ctx, max_m_chunk * 4)?, GpuBuf::alloc(ctx, max_m_chunk * 4)?],
            weights: [GpuBuf::alloc(ctx, max_m_chunk * 4)?, GpuBuf::alloc(ctx, max_m_chunk * 4)?],
            exp_up: [GpuBuf::alloc(ctx, u_sz)?, GpuBuf::alloc(ctx, u_sz)?],
            exp_down: [GpuBuf::alloc(ctx, d_sz)?, GpuBuf::alloc(ctx, d_sz)?],
            h_tok_idx: [PinnedBuf::alloc(ctx, max_m_chunk * 4)?, PinnedBuf::alloc(ctx, max_m_chunk * 4)?],
            h_weights: [PinnedBuf::alloc(ctx, max_m_chunk * 4)?, PinnedBuf::alloc(ctx, max_m_chunk * 4)?],
            h_exp_up: [PinnedBuf::alloc(ctx, u_sz)?, PinnedBuf::alloc(ctx, u_sz)?],
            h_exp_down: [PinnedBuf::alloc(ctx, d_sz)?, PinnedBuf::alloc(ctx, d_sz)?],
            h_streams_stage: PinnedBuf::alloc(ctx, micro_batch * cfg.hc_mult * cfg.dim * 4)?,
        })
    }

    fn free_with(&mut self, ctx: &CudaContext) {
        self.latent_in.free_with(ctx);
        self.latent_acc.free_with(ctx);
        self.moe_mid.free_with(ctx);
        for i in 0..2 {
            self.tok_idx[i].free_with(ctx);
            self.weights[i].free_with(ctx);
            self.exp_up[i].free_with(ctx);
            self.exp_down[i].free_with(ctx);
            self.h_tok_idx[i].free_with(ctx);
            self.h_weights[i].free_with(ctx);
            self.h_exp_up[i].free_with(ctx);
            self.h_exp_down[i].free_with(ctx);
        }
        self.h_streams_stage.free_with(ctx);
    }
}

pub struct NemoChonkModel {
    pub gguf: GgufFile,
    pub cfg: NemoChonkConfig,
    pub tokenizer: Tokenizer,
    pub cuda: Arc<CudaContext>,
    pub kernels: Arc<GpuKernels>,
    pub cpu_pool: Arc<CpuPool>,

    tok_emb_info: TensorInfo,
    tok_emb_reader: MultiShardNvmeReader,
    tok_emb_cache: HashMap<u32, Vec<f32>>,
    tok_emb_raw_buf: Vec<u8>,

    layers: Vec<NemoLayer>,
    hc_head_read: GpuBuf,
    output_norm: GpuBuf,
    lm_head: GpuWeight,

    gdp_states: Vec<GdpStateSlot>,
    attn_k_caches: Vec<GpuBuf>,
    attn_v_caches: Vec<GpuBuf>,
    idx_k_caches: Vec<GpuBuf>, // non-empty iff max_seq > indexer_top_k
    kv_type_k: KvQuant,
    kv_type_v: KvQuant,
    pub kv_pos: usize,
    pub max_seq: usize,
    tok_history: Vec<u32>,
    committed_image_hashes: Vec<(usize, u64)>,

    pub vision: Option<VisionEncoder>,
    mtp: Option<NemoMtpBlock>,

    vram_exp_cache: VramExpertCache,
    ram_exp_cache: RamExpertCache,
    nvme_reader: MultiShardNvmeReader,
    pending_demote: Option<(usize, ExpertKey, NemoExpertDiskLoc)>,
    trunk_vram_bytes_per_tok: u64,
    p0_iters_per_ms: f64,

    scratch: NemoScratch,
    ll_scratch: Option<LongPrefillScratch>,
    all_moe_mxfp4: bool,
    cpu_q8_x: Vec<Vec<CpuQ8Block>>,
    cpu_q8_mid: Vec<Vec<CpuQ8Block>>,
    cpu_mid: Vec<f32>,
}

fn load_weight_shard(
    ctx: &CudaContext,
    reader: &mut MultiShardNvmeReader,
    stage: &mut AlignedLoadBuf,
    g: &GgufFile,
    name: &str,
) -> Result<GpuWeight, String> {
    let info = g.tensor(name)?;
    let cols = info.dims[0] as usize;
    let rows = if info.dims.len() >= 2 { info.dims[1] as usize } else { 1 };
    let buf = reader.stream_file_to_gpu(ctx, info.shard_idx, info.file_offset, info.nbytes, stage)?;
    Ok(GpuWeight { buf, ty: info.ggml_type, rows, cols })
}

fn load_f32_vec_shard(
    reader: &mut MultiShardNvmeReader,
    g: &GgufFile,
    name: &str,
) -> Result<Vec<f32>, String> {
    let info = g.tensor(name)?;
    let mut raw = vec![0u8; info.nbytes];
    reader.read_exact_bytes(info.shard_idx, info.file_offset, &mut raw)?;
    let n: usize = info.dims.iter().map(|&d| d as usize).product();
    let mut out = vec![0.0f32; n];
    if info.ggml_type == GgmlType::F32 {
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
        bytes.copy_from_slice(&raw[..n * 4]);
    } else {
        dequantize_row(info.ggml_type, &raw, &mut out);
    }
    Ok(out)
}

fn load_f32_gpu_shard(
    ctx: &CudaContext,
    reader: &mut MultiShardNvmeReader,
    stage: &mut AlignedLoadBuf,
    g: &GgufFile,
    name: &str,
) -> Result<GpuBuf, String> {
    let info = g.tensor(name)?;
    if info.ggml_type == GgmlType::F32 {
        reader.stream_file_to_gpu(ctx, info.shard_idx, info.file_offset, info.nbytes, stage)
    } else {
        let f32_buf = load_f32_vec_shard(reader, g, name)?;
        GpuBuf::from_f32(ctx, &f32_buf)
    }
}

fn load_static_hc_shard(
    ctx: &CudaContext,
    reader: &mut MultiShardNvmeReader,
    stage: &mut AlignedLoadBuf,
    g: &GgufFile,
    prefix: &str,
) -> Result<StaticHcWeights, String> {
    Ok(StaticHcWeights {
        read: load_f32_gpu_shard(ctx, reader, stage, g, &format!("{prefix}_read.weight"))?,
        write: load_f32_gpu_shard(ctx, reader, stage, g, &format!("{prefix}_write.weight"))?,
        mix: load_f32_gpu_shard(ctx, reader, stage, g, &format!("{prefix}_mix.weight"))?,
    })
}

fn build_nemo_expert_locs(
    g: &GgufFile,
    il: usize,
    n_exp: usize,
) -> Result<(GgmlType, GgmlType, Vec<NemoExpertDiskLoc>), String> {
    let u_info = g.tensor(&format!("blk.{il}.ffn_up_exps.weight"))?;
    let d_info = g.tensor(&format!("blk.{il}.ffn_down_exps.weight"))?;
    let u_eb = u_info.nbytes / n_exp;
    let d_eb = d_info.nbytes / n_exp;
    let mut locs = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        locs.push(NemoExpertDiskLoc {
            up_shard: u_info.shard_idx,
            down_shard: d_info.shard_idx,
            up_off: u_info.file_offset + (e * u_eb) as u64,
            down_off: d_info.file_offset + (e * d_eb) as u64,
            up_bytes: u_eb,
            down_bytes: d_eb,
        });
    }
    Ok((u_info.ggml_type, d_info.ggml_type, locs))
}

fn load_weight_from_split(
    ctx: &CudaContext,
    reader: &mut MultiShardNvmeReader,
    stage: &mut AlignedLoadBuf,
    split: &GgufSplitMeta,
    name: &str,
) -> Result<GpuWeight, String> {
    let info = split
        .tensors
        .get(name)
        .ok_or_else(|| format!("Missing tensor '{name}' in sidecar MTP GGUF"))?;
    let cols = info.dims[0] as usize;
    let rows = if info.dims.len() >= 2 { info.dims[1] as usize } else { 1 };
    let buf = reader.stream_file_to_gpu(ctx, info.shard_idx, info.file_offset, info.nbytes, stage)?;
    Ok(GpuWeight { buf, ty: info.ggml_type, rows, cols })
}

fn load_f32_vec_from_split(
    reader: &mut MultiShardNvmeReader,
    split: &GgufSplitMeta,
    name: &str,
) -> Result<Vec<f32>, String> {
    let info = split
        .tensors
        .get(name)
        .ok_or_else(|| format!("Missing tensor '{name}' in sidecar MTP GGUF"))?;
    let mut raw = vec![0u8; info.nbytes];
    reader.read_exact_bytes(info.shard_idx, info.file_offset, &mut raw)?;
    let n: usize = info.dims.iter().map(|&d| d as usize).product();
    let mut out = vec![0.0f32; n];
    if info.ggml_type == GgmlType::F32 {
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
        bytes.copy_from_slice(&raw[..n * 4]);
    } else {
        dequantize_row(info.ggml_type, &raw, &mut out);
    }
    Ok(out)
}

fn load_f32_gpu_from_split(
    ctx: &CudaContext,
    reader: &mut MultiShardNvmeReader,
    stage: &mut AlignedLoadBuf,
    split: &GgufSplitMeta,
    name: &str,
) -> Result<GpuBuf, String> {
    let info = split
        .tensors
        .get(name)
        .ok_or_else(|| format!("Missing tensor '{name}' in sidecar MTP GGUF"))?;
    if info.ggml_type == GgmlType::F32 {
        reader.stream_file_to_gpu(ctx, info.shard_idx, info.file_offset, info.nbytes, stage)
    } else {
        let f32_buf = load_f32_vec_from_split(reader, split, name)?;
        GpuBuf::from_f32(ctx, &f32_buf)
    }
}

fn build_nemo_expert_locs_from_split(
    split: &GgufSplitMeta,
    il: usize,
    n_exp: usize,
) -> Result<(GgmlType, GgmlType, Vec<NemoExpertDiskLoc>), String> {
    let u_name = format!("blk.{il}.ffn_up_exps.weight");
    let d_name = format!("blk.{il}.ffn_down_exps.weight");
    let u_info = split
        .tensors
        .get(&u_name)
        .ok_or_else(|| format!("Missing tensor '{u_name}' in sidecar MTP GGUF"))?;
    let d_info = split
        .tensors
        .get(&d_name)
        .ok_or_else(|| format!("Missing tensor '{d_name}' in sidecar MTP GGUF"))?;
    let u_eb = u_info.nbytes / n_exp;
    let d_eb = d_info.nbytes / n_exp;
    let mut locs = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        locs.push(NemoExpertDiskLoc {
            up_shard: 0,
            down_shard: 0,
            up_off: u_info.file_offset + (e * u_eb) as u64,
            down_off: d_info.file_offset + (e * d_eb) as u64,
            up_bytes: u_eb,
            down_bytes: d_eb,
        });
    }
    Ok((u_info.ggml_type, d_info.ggml_type, locs))
}

impl NemoChonkModel {
    pub fn load<P: AsRef<Path>>(
        path: P,
        mmproj_path: Option<&Path>,
        mtp_path: Option<&Path>,
        image_max_tokens: usize,
        load_mtp: bool,
        cuda: Arc<CudaContext>,
        kernels: Arc<GpuKernels>,
        opts: &LoadOptions,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let gguf = GgufFile::open_all_splits(&path)?;
        let cfg = NemoChonkConfig::from_gguf(&gguf)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;

        let (free_vram, total_vram) = cuda.mem_info()?;
        let vram_budget = if opts.vram_budget_mb > 0 {
            opts.vram_budget_mb * 1024 * 1024
        } else {
            free_vram.saturating_sub(256 * 1024 * 1024)
        };
        let (avail_ram, total_ram) = get_system_ram_bytes();
        let ram_budget = if opts.ram_cache_mb > 0 {
            let req = opts.ram_cache_mb * 1024 * 1024;
            let hard_cap = (avail_ram as usize)
                .saturating_sub(1024 * 1024 * 1024)
                .max(256 * 1024 * 1024);
            req.min(hard_cap)
        } else {
            let safe_headroom: u64 = if total_ram >= 24 * 1024 * 1024 * 1024 {
                2048 * 1024 * 1024
            } else {
                1536 * 1024 * 1024
            };
            avail_ram.saturating_sub(safe_headroom).max(512 * 1024 * 1024) as usize
        };
        let cpu_threads = if opts.cpu_threads > 0 {
            opts.cpu_threads
        } else {
            let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(6);
            (logical / 2).clamp(2, 16)
        };
        let cpu_pool = Arc::new(CpuPool::new(cpu_threads));
        let kv_type_k = opts.kv_type_k;
        let kv_type_v = opts.kv_type_v;
        if (kv_type_k != KvQuant::F16 || kv_type_v != KvQuant::F16) && (cfg.head_dim & 31) != 0 {
            return Err(format!(
                "Quantized KV cache ({}/{}) requires head_dim % 32 == 0, got {}",
                kv_type_k.name(), kv_type_v.name(), cfg.head_dim
            ));
        }
        let max_seq = opts.max_ctx.max(64);
        let spec_batch = 8usize;
        // Micro-batch `max_batch` stays compact (<=128) so layer-by-layer streaming prefill gets
        // an entire 12,288-token macro-window on GPU while keeping 430+ VRAM expert slots!
        let max_batch_cap = if free_vram >= 5 * 1024 * 1024 * 1024 {
            128
        } else {
            64
        };
        let max_batch = opts.max_batch.clamp(spec_batch, max_batch_cap);
        let ll_max_win = if opts.max_batch >= 128 && max_seq > max_batch {
            if free_vram >= 6 * 1024 * 1024 * 1024 {
                12_288usize.min(max_seq)
            } else if free_vram >= 4500 * 1024 * 1024 {
                4_096usize.min(max_seq)
            } else {
                0
            }
        } else {
            0
        };
        let need_dsa = max_seq > cfg.indexer_top_k;

        let n_gdp = (0..cfg.n_layers).filter(|&i| cfg.is_recurrent[i]).count();
        let n_mqa = cfg.n_layers - n_gdp;
        let n_moe = (0..cfg.n_layers).filter(|&i| cfg.exp_ffn_dim[i] > 0).count();
        let n_dense = (0..cfg.n_layers).filter(|&i| cfg.ffn_dim[i] > 0).count();

        eprintln!(
            "[load] {} ({} shard{}) | arch=NemoChonk | L={} (+{} MTP: {} GDP, {} MQA+DSA, {} MoE, {} Dense) D={} HC={} H={}/1 HD={} V={} | LatentMoE={}x{} L={} F={} | ctx={} prefill_W={} DSA={}",
            path.as_ref().file_name().unwrap_or_default().to_string_lossy(),
            gguf.shard_paths.len(),
            if gguf.shard_paths.len() == 1 { "" } else { "s" },
            cfg.n_layers,
            if cfg.has_mtp { 1 } else { 0 },
            n_gdp,
            n_mqa,
            n_moe,
            n_dense,
            cfg.dim,
            cfg.hc_mult,
            cfg.n_heads,
            cfg.head_dim,
            cfg.vocab_size,
            cfg.n_experts,
            cfg.n_experts_used,
            cfg.moe_latent_dim,
            cfg.max_exp_ffn_dim(),
            max_seq,
            if ll_max_win > 0 { ll_max_win } else { max_batch },
            if need_dsa { "active" } else { "bypass(<=2048)" },
        );
        eprintln!(
            "[mem]  GPU {} ({}/{} MiB free, budget {} MiB) | RAM ({:.1}/{:.1} GiB avail, cache {} MiB) | CPU {}T",
            cuda.device_name,
            free_vram / (1024 * 1024),
            total_vram / (1024 * 1024),
            vram_budget / (1024 * 1024),
            avail_ram as f64 / (1024.0 * 1024.0 * 1024.0),
            total_ram as f64 / (1024.0 * 1024.0 * 1024.0),
            ram_budget / (1024 * 1024),
            cpu_threads,
        );

        let mut load_reader = MultiShardNvmeReader::open_all(&gguf.shard_paths, 4096)?;
        let mut stage = AlignedLoadBuf::new(16 * 1024 * 1024)?;

        let tok_emb_info = gguf.tensor("token_embd.weight")?.clone();
        let tok_row_bytes = tok_emb_info.ggml_type.row_bytes(cfg.dim);
        let tok_emb_reader = MultiShardNvmeReader::open_all(&gguf.shard_paths, 4096)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut gdp_states = Vec::with_capacity(n_gdp);
        let mut attn_k_caches = Vec::with_capacity(n_mqa);
        let mut attn_v_caches = Vec::with_capacity(n_mqa);
        let mut idx_k_caches = Vec::new();
        let mut trunk_vram_bytes: u64 = 0;

        let mut max_u_bytes = 0usize;
        let mut max_d_bytes = 0usize;
        let conv_c = cfg.gdp_conv_channels();

        for il in 0..cfg.n_layers {
            let attn_norm = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_norm.weight"))?;
            let hc_attn = load_static_hc_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.hc_attn"))?;
            trunk_vram_bytes += (attn_norm.bytes + hc_attn.read.bytes + hc_attn.write.bytes + hc_attn.mix.bytes) as u64;

            let mixer = if cfg.is_recurrent[il] {
                let gdp_idx = gdp_states.len();
                let wq = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_q.weight"))?;
                let wk = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_k.weight"))?;
                let wv = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_v.weight"))?;
                let wo = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_output.weight"))?;
                let wg = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_gate.weight"))?;
                let conv1d = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ssm_conv1d.weight"))?;
                let ssm_alpha = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ssm_alpha.weight"))?;
                let ssm_beta = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ssm_beta.weight"))?;
                let ssm_a_name = if gguf.has_tensor(&format!("blk.{il}.ssm_a.weight")) {
                    format!("blk.{il}.ssm_a.weight")
                } else {
                    format!("blk.{il}.ssm_a")
                };
                let ssm_a = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &ssm_a_name)?;
                let ssm_dt_b = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ssm_dt.bias"))?;
                let ssm_norm = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ssm_norm.weight"))?;
                trunk_vram_bytes += (wq.buf.bytes + wk.buf.bytes + wv.buf.bytes + wo.buf.bytes + wg.buf.bytes
                    + conv1d.bytes + ssm_alpha.buf.bytes + ssm_beta.buf.bytes) as u64;

                let s_state = GpuBuf::alloc(&cuda, cfg.ssm_n_group * cfg.ssm_v_head_dim * cfg.ssm_d_state * 4)?;
                let conv = GpuBuf::alloc(&cuda, (cfg.ssm_conv_kernel - 1) * conv_c * 4)?;
                let conv_pend = GpuBuf::alloc(&cuda, (cfg.ssm_conv_kernel - 1 + spec_batch) * conv_c * 4)?;
                let max_steps = spec_batch * cfg.ssm_householder_count;
                let pend_k = GpuBuf::alloc(&cuda, max_steps * cfg.ssm_n_group * cfg.ssm_d_state * 4)?;
                let pend_v = GpuBuf::alloc(&cuda, max_steps * cfg.ssm_n_group * cfg.ssm_v_head_dim * 4)?;
                let pend_gb = GpuBuf::alloc(&cuda, max_steps * 2 * cfg.ssm_n_group * 4)?;
                cuda.memset_zero(s_state.ptr, s_state.bytes)?;
                cuda.memset_zero(conv.ptr, conv.bytes)?;
                gdp_states.push(GdpStateSlot { s_state, conv, conv_pend, pend_k, pend_v, pend_gb });

                NemoMixer::Gdp {
                    gdp_idx, wq, wk, wv, wo, wg, conv1d, ssm_alpha, ssm_beta, ssm_a, ssm_dt_b, ssm_norm,
                }
            } else {
                let attn_idx = attn_k_caches.len();
                let wq = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_q.weight"))?;
                let wk = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_k.weight"))?;
                let wv = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_v.weight"))?;
                let wo = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_output.weight"))?;
                trunk_vram_bytes += (wq.buf.bytes + wk.buf.bytes + wv.buf.bytes + wo.buf.bytes) as u64;

                let (idx_q_norm, idx_q_norm_b, idx_k_norm, idx_k_norm_b, idx_q_b, idx_k, idx_proj) = if need_dsa {
                    let qn = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.indexer.q_norm.weight"))?;
                    let qnb = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.indexer.q_norm.bias"))?;
                    let kn = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.indexer.k_norm.weight"))?;
                    let knb = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.indexer.k_norm.bias"))?;
                    let qb = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.indexer.attn_q_b.weight"))?;
                    let ik = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.indexer.attn_k.weight"))?;
                    let ip = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.indexer.proj.weight"))?;
                    trunk_vram_bytes += (qb.buf.bytes + ik.buf.bytes + ip.buf.bytes) as u64;

                    let idx_kc = GpuBuf::alloc(&cuda, max_seq * cfg.indexer_head_dim * 2)?;
                    cuda.memset_zero(idx_kc.ptr, idx_kc.bytes)?;
                    idx_k_caches.push(idx_kc);

                    (Some(qn), Some(qnb), Some(kn), Some(knb), Some(qb), Some(ik), Some(ip))
                } else {
                    (None, None, None, None, None, None, None)
                };

                let kv_k_bytes = kv_type_k.cache_bytes(max_seq, cfg.n_kv_heads_per_layer[il], cfg.head_dim);
                let kv_v_bytes = kv_type_v.cache_bytes(max_seq, cfg.n_kv_heads_per_layer[il], cfg.head_dim);
                let kc = GpuBuf::alloc(&cuda, kv_k_bytes)?;
                let vc = GpuBuf::alloc(&cuda, kv_v_bytes)?;
                cuda.memset_zero(kc.ptr, kc.bytes)?;
                cuda.memset_zero(vc.ptr, vc.bytes)?;
                attn_k_caches.push(kc);
                attn_v_caches.push(vc);

                NemoMixer::DsaMqa {
                    attn_idx, wq, wk, wv, wo,
                    idx_q_norm, idx_q_norm_b, idx_k_norm, idx_k_norm_b, idx_q_b, idx_k, idx_proj,
                }
            };

            let ffn = if cfg.exp_ffn_dim[il] > 0 {
                let ffn_norm = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_norm.weight"))?;
                let hc_ffn = load_static_hc_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.hc_ffn"))?;
                let hc_moe_read = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.hc_moe_read.weight"))?;
                let pre_exp_norm = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_pre_exp_norm.weight"))?;
                let router = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_gate_inp.weight"))?;
                let exp_probs_b_cpu = load_f32_vec_shard(&mut load_reader, &gguf, &format!("blk.{il}.exp_probs_b.bias"))?;
                let latent_down = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_latent_down.weight"))?;
                let latent_up = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_latent_up.weight"))?;
                let routed_norm = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_routed_norm.weight"))?;
                let shexp_up = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_up_shexp.weight"))?;
                let shexp_down = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_down_shexp.weight"))?;
                trunk_vram_bytes += (router.buf.bytes + latent_down.buf.bytes + latent_up.buf.bytes
                    + shexp_up.buf.bytes + shexp_down.buf.bytes) as u64;

                let (up_ty, down_ty, locs) = build_nemo_expert_locs(&gguf, il, cfg.n_experts)?;
                max_u_bytes = max_u_bytes.max(locs[0].up_bytes);
                max_d_bytes = max_d_bytes.max(locs[0].down_bytes);

                NemoFfn::LatentMoe(LatentMoeWeights {
                    ffn_norm,
                    hc_ffn: Some(hc_ffn),
                    hc_moe_read: Some(hc_moe_read),
                    pre_exp_norm: Some(pre_exp_norm),
                    router,
                    exp_probs_b_cpu,
                    latent_down,
                    latent_up,
                    routed_norm,
                    shexp_up,
                    shexp_down,
                    exp_ffn_dim: cfg.exp_ffn_dim[il],
                    up_ty,
                    down_ty,
                    expert_locs: locs,
                })
            } else if cfg.ffn_dim[il] > 0 {
                let ffn_norm = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_norm.weight"))?;
                let hc_ffn = load_static_hc_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.hc_ffn"))?;
                let up = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_up.weight"))?;
                let down = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_down.weight"))?;
                trunk_vram_bytes += (up.buf.bytes + down.buf.bytes) as u64;
                NemoFfn::Dense {
                    ffn_norm,
                    hc_ffn,
                    up,
                    down,
                    ffn_dim: cfg.ffn_dim[il],
                }
            } else {
                NemoFfn::None
            };

            layers.push(NemoLayer { attn_norm, hc_attn, mixer, ffn });
        }

        let hc_head_read = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, "hc_head_read.weight")?;
        let output_norm = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, "output_norm.weight")?;
        let lm_head = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, "output.weight")?;
        trunk_vram_bytes += (output_norm.bytes + lm_head.buf.bytes) as u64;

        let scratch = NemoScratch::alloc(&cuda, &cfg, max_seq, max_batch, spec_batch, load_mtp)?;
        cuda.memset_zero(scratch.pending_h.ptr, scratch.pending_h.bytes)?;

        let all_moe_mxfp4 = n_moe > 0
            && layers.iter().all(|l| match &l.ffn {
                NemoFfn::LatentMoe(m) => m.up_ty == GgmlType::MXFP4 && m.down_ty == GgmlType::MXFP4,
                _ => true,
            });
        let ll_scratch = if all_moe_mxfp4 && ll_max_win > max_batch && max_u_bytes > 0 && max_d_bytes > 0 {
            Some(LongPrefillScratch::alloc(&cuda, &cfg, ll_max_win, max_batch, max_u_bytes, max_d_bytes)?)
        } else {
            None
        };

        // Optional built-in (`blk.40`) or sidecar `mtp-*.gguf` MTP block
        let mut mtp_ram_reserved = 0usize;
        let mtp = if load_mtp && (cfg.has_mtp || mtp_path.is_some()) {
            let il = cfg.n_layers;
            let (eh_proj, enorm, hnorm, shared_head_norm, attn_norm, wq, wk, wv, wo,
                 ffn_norm, pre_exp_norm, router, exp_probs_b_cpu, latent_down, latent_up,
                 routed_norm, shexp_up, shexp_down, up_ty, down_ty, locs, mtp_nvme, mtp_src_label) =
                if let Some(mp) = mtp_path {
                    let split = GgufSplitMeta::open(mp)?;
                    let mut m_reader = MultiShardNvmeReader::open_all(&[mp.to_path_buf()], 4096)?;
                    let eh_proj = load_weight_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.nextn.eh_proj.weight"))?;
                    let enorm = load_f32_gpu_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.nextn.enorm.weight"))?;
                    let hnorm = load_f32_gpu_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.nextn.hnorm.weight"))?;
                    let shared_head_norm = load_f32_gpu_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.nextn.shared_head_norm.weight"))?;
                    let attn_norm = load_f32_gpu_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.attn_norm.weight"))?;
                    let wq = load_weight_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.attn_q.weight"))?;
                    let wk = load_weight_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.attn_k.weight"))?;
                    let wv = load_weight_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.attn_v.weight"))?;
                    let wo = load_weight_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.attn_output.weight"))?;
                    let ffn_norm = load_f32_gpu_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.ffn_norm.weight"))?;
                    let pre_exp_norm = if split.tensors.contains_key(&format!("blk.{il}.ffn_pre_exp_norm.weight")) {
                        Some(load_f32_gpu_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.ffn_pre_exp_norm.weight"))?)
                    } else {
                        None
                    };
                    let router = load_weight_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.ffn_gate_inp.weight"))?;
                    let exp_probs_b_cpu = load_f32_vec_from_split(&mut m_reader, &split, &format!("blk.{il}.exp_probs_b.bias"))?;
                    let latent_down = load_weight_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.ffn_latent_down.weight"))?;
                    let latent_up = load_weight_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.ffn_latent_up.weight"))?;
                    let routed_norm = load_f32_gpu_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.ffn_routed_norm.weight"))?;
                    let shexp_up = load_weight_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.ffn_up_shexp.weight"))?;
                    let shexp_down = load_weight_from_split(&cuda, &mut m_reader, &mut stage, &split, &format!("blk.{il}.ffn_down_shexp.weight"))?;
                    let (up_ty, down_ty, locs) = build_nemo_expert_locs_from_split(&split, il, cfg.n_experts)?;
                    let mtp_nvme = MultiShardNvmeReader::open_all(&[mp.to_path_buf()], 0)?;
                    let label = format!(
                        "sidecar {}",
                        mp.file_name().unwrap_or_default().to_string_lossy()
                    );
                    (eh_proj, enorm, hnorm, shared_head_norm, attn_norm, wq, wk, wv, wo,
                     ffn_norm, pre_exp_norm, router, exp_probs_b_cpu, latent_down, latent_up,
                     routed_norm, shexp_up, shexp_down, up_ty, down_ty, locs, mtp_nvme, label)
                } else {
                    let eh_proj = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.nextn.eh_proj.weight"))?;
                    let enorm = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.nextn.enorm.weight"))?;
                    let hnorm = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.nextn.hnorm.weight"))?;
                    let shared_head_norm = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.nextn.shared_head_norm.weight"))?;
                    let attn_norm = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_norm.weight"))?;
                    let wq = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_q.weight"))?;
                    let wk = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_k.weight"))?;
                    let wv = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_v.weight"))?;
                    let wo = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_output.weight"))?;
                    let ffn_norm = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_norm.weight"))?;
                    let pre_exp_norm = if gguf.has_tensor(&format!("blk.{il}.ffn_pre_exp_norm.weight")) {
                        Some(load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_pre_exp_norm.weight"))?)
                    } else {
                        None
                    };
                    let router = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_gate_inp.weight"))?;
                    let exp_probs_b_cpu = load_f32_vec_shard(&mut load_reader, &gguf, &format!("blk.{il}.exp_probs_b.bias"))?;
                    let latent_down = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_latent_down.weight"))?;
                    let latent_up = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_latent_up.weight"))?;
                    let routed_norm = load_f32_gpu_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_routed_norm.weight"))?;
                    let shexp_up = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_up_shexp.weight"))?;
                    let shexp_down = load_weight_shard(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_down_shexp.weight"))?;
                    let (up_ty, down_ty, locs) = build_nemo_expert_locs(&gguf, il, cfg.n_experts)?;
                    let mtp_nvme = MultiShardNvmeReader::open_all(&gguf.shard_paths, 0)?;
                    (eh_proj, enorm, hnorm, shared_head_norm, attn_norm, wq, wk, wv, wo,
                     ffn_norm, pre_exp_norm, router, exp_probs_b_cpu, latent_down, latent_up,
                     routed_norm, shexp_up, shexp_down, up_ty, down_ty, locs, mtp_nvme, format!("built-in blk.{il}"))
                };

            let mtp_hkv = cfg.n_kv_heads_per_layer.get(il).copied().unwrap_or(1);
            let mtp_exp_ffn = cfg.exp_ffn_dim.get(il).copied().filter(|&d| d > 0).unwrap_or_else(|| cfg.max_exp_ffn_dim());
            let kv_k_bytes = kv_type_k.cache_bytes(max_seq, mtp_hkv, cfg.head_dim);
            let kv_v_bytes = kv_type_v.cache_bytes(max_seq, mtp_hkv, cfg.head_dim);
            let k_cache = GpuBuf::alloc(&cuda, kv_k_bytes)?;
            let v_cache = GpuBuf::alloc(&cuda, kv_v_bytes)?;
            cuda.memset_zero(k_cache.ptr, k_cache.bytes)?;
            cuda.memset_zero(v_cache.ptr, v_cache.bytes)?;

            let rem_vram_now = vram_budget.saturating_sub(cuda.allocated_bytes());
            let mtp_vram_budget = if rem_vram_now >= 4 * 1024 * 1024 * 1024 {
                (rem_vram_now / 10).min(1700 * 1024 * 1024)
            } else {
                0
            };
            let mtp_vram_cache = VramExpertCache::new(
                &cuda,
                mtp_vram_budget,
                0,
                locs[0].up_bytes,
                locs[0].down_bytes,
                1,
                cfg.n_experts,
            )?;
            let mtp_ram_cap = if ram_budget >= 16 * 1024 * 1024 * 1024 {
                2048 * 1024 * 1024
            } else {
                512 * 1024 * 1024
            };
            let mtp_ram_budget = (ram_budget / 8).clamp(128 * 1024 * 1024, mtp_ram_cap);
            let mtp_ram_cache = RamExpertCache::new(
                mtp_ram_budget,
                0,
                locs[0].up_bytes,
                locs[0].down_bytes,
                cfg.n_experts,
            )?;
            mtp_ram_reserved = mtp_ram_cache.total_bytes();
            eprintln!(
                "[mtp]  Loaded {mtp_src_label} MTP head ({} VRAM slots = {:.1} MiB | {} RAM slots = {:.1} MiB)",
                mtp_vram_cache.num_slots,
                mtp_vram_cache.pool_bytes as f64 / 1048576.0,
                mtp_ram_cache.capacity_slots(),
                mtp_ram_reserved as f64 / 1048576.0,
            );
            Some(NemoMtpBlock {
                eh_proj,
                enorm,
                hnorm,
                shared_head_norm,
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                moe: LatentMoeWeights {
                    ffn_norm,
                    hc_ffn: None,
                    hc_moe_read: None,
                    pre_exp_norm,
                    router,
                    exp_probs_b_cpu,
                    latent_down,
                    latent_up,
                    routed_norm,
                    shexp_up,
                    shexp_down,
                    exp_ffn_dim: mtp_exp_ffn,
                    up_ty,
                    down_ty,
                    expert_locs: locs,
                },
                k_cache,
                v_cache,
                kv_pos: 0,
                vram_cache: mtp_vram_cache,
                ram_cache: mtp_ram_cache,
                nvme_reader: mtp_nvme,
            })
        } else {
            None
        };

        // Optional Vision Encoder (`mmproj` GGUF, layer-streamed GPU = 0 MiB persistent VRAM!)
        let vision = if let Some(mp) = mmproj_path {
            Some(VisionEncoder::load(
                mp,
                cfg.dim,
                image_max_tokens,
                Arc::clone(&cuda),
                Arc::clone(&kernels),
            )?)
        } else {
            None
        };

        // Remaining safe VRAM -> Tier 0 Hot-Expert Cache (`gate_bytes = 0` -> tight 2-matrix slab!)
        let vision_headroom = if vision.is_some() { 160 * 1024 * 1024 } else { 0 };
        let used_vram = cuda.allocated_bytes() + vision_headroom;
        let live_free = cuda
            .mem_info()
            .map(|(f, _)| f.saturating_sub(180 * 1024 * 1024 + vision_headroom))
            .unwrap_or(usize::MAX);
        let rem_vram = vram_budget.saturating_sub(used_vram).min(live_free);
        let vram_exp_cache = VramExpertCache::new(
            &cuda,
            rem_vram,
            0,
            max_u_bytes,
            max_d_bytes,
            cfg.n_layers,
            cfg.n_experts,
        )?;
        let total_exps = n_moe * cfg.n_experts;
        let main_ram_budget = ram_budget.saturating_sub(mtp_ram_reserved).max(512 * 1024 * 1024);
        let ram_exp_cache = RamExpertCache::new(
            main_ram_budget,
            0,
            max_u_bytes,
            max_d_bytes,
            total_exps.max(16),
        )?;
        let nvme_reader = MultiShardNvmeReader::open_all(&gguf.shard_paths, 0)?;

        eprintln!(
            "[moe]  Latent Expert max {:.2} MiB (2-matrix MXFP4/quant) | Tier0 VRAM slots: {} ({:.0} MiB, {:.1}% of {}) | Tier1 RAM slots: {} ({:.0} MiB, {:.1}%)",
            (max_u_bytes + max_d_bytes) as f64 / 1048576.0,
            vram_exp_cache.num_slots,
            vram_exp_cache.pool_bytes as f64 / 1048576.0,
            100.0 * vram_exp_cache.num_slots as f64 / total_exps.max(1) as f64,
            total_exps,
            ram_exp_cache.capacity_slots(),
            ram_exp_cache.total_bytes() as f64 / 1048576.0,
            100.0 * ram_exp_cache.capacity_slots() as f64 / total_exps.max(1) as f64,
        );
        let kv_total_bytes: usize = attn_k_caches.iter().map(|b| b.bytes).sum::<usize>()
            + attn_v_caches.iter().map(|b| b.bytes).sum::<usize>()
            + mtp.as_ref().map_or(0, |m| m.k_cache.bytes + m.v_cache.bytes);
        eprintln!(
            "[load] Ready in {:.2}s | VRAM allocated: {:.1} MiB (KV {}/{}: {:.1} MiB) | Trunk: {:.1} MB/tok",
            dur_s(t0.elapsed()),
            cuda.allocated_bytes() as f64 / 1048576.0,
            kv_type_k.name(),
            kv_type_v.name(),
            kv_total_bytes as f64 / 1048576.0,
            trunk_vram_bytes as f64 / 1e6,
        );

        let exp_ffn = cfg.max_exp_ffn_dim().max(256);
        let max_mids = (max_batch * cfg.n_experts_used).clamp(160, 512);
        let cpu_q8_x = vec![vec![CpuQ8Block::default(); cfg.moe_latent_dim / 32]; max_batch];
        let cpu_q8_mid = vec![vec![CpuQ8Block::default(); exp_ffn / 32]; max_mids];
        let cpu_mid = vec![0.0f32; max_mids * exp_ffn];

        // Calibrate P0 keepalive speed
        let _ = kernels.p0_keepalive(&cuda, scratch.p0_sink.ptr, 20_000, 20, cuda.compute_stream);
        let _ = cuda.sync_stream(cuda.compute_stream);
        let t_cal = Instant::now();
        let cal_iters = 60_000i32;
        let _ = kernels.p0_keepalive(&cuda, scratch.p0_sink.ptr, cal_iters, 20, cuda.compute_stream);
        let _ = cuda.sync_stream(cuda.compute_stream);
        let cal_ms = (dur_s(t_cal.elapsed()) * 1000.0).max(0.25);
        let p0_iters_per_ms = (cal_iters as f64 / cal_ms).clamp(15_000.0, 90_000.0);

        Ok(Self {
            gguf,
            cfg,
            tokenizer,
            cuda,
            kernels,
            cpu_pool,
            tok_emb_info,
            tok_emb_reader,
            tok_emb_cache: HashMap::with_capacity(2048),
            tok_emb_raw_buf: vec![0u8; tok_row_bytes],
            layers,
            hc_head_read,
            output_norm,
            lm_head,
            gdp_states,
            attn_k_caches,
            attn_v_caches,
            idx_k_caches,
            kv_type_k,
            kv_type_v,
            kv_pos: 0,
            max_seq,
            tok_history: Vec::with_capacity(max_seq),
            committed_image_hashes: Vec::new(),
            vision,
            mtp,
            vram_exp_cache,
            ram_exp_cache,
            nvme_reader,
            pending_demote: None,
            trunk_vram_bytes_per_tok: trunk_vram_bytes,
            p0_iters_per_ms,
            scratch,
            ll_scratch,
            all_moe_mxfp4,
            cpu_q8_x,
            cpu_q8_mid,
            cpu_mid,
        })
    }

    /// Borrow idle `LongPrefillScratch` VRAM buffers (`latent_in`, `latent_acc`, `moe_mid`)
    /// as temporary extra Tier-0 VRAM expert cache slots during decode (~80 MiB = ~25 MXFP4 slots!).
    pub fn borrow_prefill_for_decode(&mut self) -> usize {
        if self.vram_exp_cache.borrowed_slot_count() > 0 {
            return self.vram_exp_cache.borrowed_slot_count();
        }
        let Some(ref ll) = self.ll_scratch else {
            return 0;
        };
        let mut added = 0usize;
        added += self.vram_exp_cache.attach_borrowed_region(ll.latent_in.ptr, ll.latent_in.bytes);
        added += self.vram_exp_cache.attach_borrowed_region(ll.latent_acc.ptr, ll.latent_acc.bytes);
        added += self.vram_exp_cache.attach_borrowed_region(ll.moe_mid.ptr, ll.moe_mid.bytes);
        added
    }

    /// Release borrowed prefill scratch buffers back before the next long prefill or reset.
    pub fn release_borrowed_prefill(&mut self) {
        let _ = self.flush_pending_demote();
        let _ = self.vram_exp_cache.detach_borrowed_regions(&self.cuda);
    }

    /// Serialize active KV prefix + recurrent GDP state for `--cache-disk` / `--ctx-checkpoints`.
    pub fn export_state_bytes(&self) -> Result<Vec<u8>, String> {
        let _ = self.cuda.sync_stream(self.cuda.compute_stream);
        let pos = self.kv_pos;
        let mut out = Vec::new();
        out.extend_from_slice(&(pos as u64).to_le_bytes());
        out.extend_from_slice(&(self.gdp_states.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.attn_k_caches.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.idx_k_caches.len() as u32).to_le_bytes());
        // GDP recurrent states
        for g in &self.gdp_states {
            let mut sb = vec![0u8; g.s_state.bytes];
            self.cuda.d2h(&mut sb, g.s_state.ptr)?;
            let mut cb = vec![0u8; g.conv.bytes];
            self.cuda.d2h(&mut cb, g.conv.ptr)?;
            out.extend_from_slice(&(sb.len() as u64).to_le_bytes());
            out.extend_from_slice(&sb);
            out.extend_from_slice(&(cb.len() as u64).to_le_bytes());
            out.extend_from_slice(&cb);
        }
        // Active KV cache slice [0..pos)
        let mut attn_idx = 0usize;
        for il in 0..self.cfg.n_layers {
            if self.cfg.is_recurrent[il] { continue; }
            let hkv = self.cfg.n_kv_heads_per_layer[il];
            let k_len = self.kv_type_k.cache_bytes(pos, hkv, self.cfg.head_dim);
            let v_len = self.kv_type_v.cache_bytes(pos, hkv, self.cfg.head_dim);
            let mut kb = vec![0u8; k_len];
            let mut vb = vec![0u8; v_len];
            if k_len > 0 { self.cuda.d2h(&mut kb, self.attn_k_caches[attn_idx].ptr)?; }
            if v_len > 0 { self.cuda.d2h(&mut vb, self.attn_v_caches[attn_idx].ptr)?; }
            out.extend_from_slice(&(k_len as u64).to_le_bytes());
            out.extend_from_slice(&kb);
            out.extend_from_slice(&(v_len as u64).to_le_bytes());
            out.extend_from_slice(&vb);
            attn_idx += 1;
        }
        // Indexer K caches (FP16 [pos, indexer_head_dim])
        let idx_row_bytes = self.cfg.indexer_head_dim * 2;
        for ik in &self.idx_k_caches {
            let len = (pos * idx_row_bytes).min(ik.bytes);
            let mut ib = vec![0u8; len];
            if len > 0 { self.cuda.d2h(&mut ib, ik.ptr)?; }
            out.extend_from_slice(&(len as u64).to_le_bytes());
            out.extend_from_slice(&ib);
        }
        // MTP pending_h carryover
        let mut ph = vec![0u8; self.scratch.pending_h.bytes];
        self.cuda.d2h(&mut ph, self.scratch.pending_h.ptr)?;
        out.extend_from_slice(&(ph.len() as u64).to_le_bytes());
        out.extend_from_slice(&ph);
        Ok(out)
    }

    /// Restore active KV prefix + recurrent GDP state from `export_state_bytes`.
    pub fn import_state_bytes(&mut self, tokens: &[u32], bytes: &[u8]) -> Result<(), String> {
        let mut cur = 0usize;
        let read_u64 = |c: &mut usize| -> Result<u64, String> {
            if *c + 8 > bytes.len() { return Err("truncated state blob".into()); }
            let v = u64::from_le_bytes(bytes[*c..*c + 8].try_into().unwrap());
            *c += 8;
            Ok(v)
        };
        let read_u32 = |c: &mut usize| -> Result<u32, String> {
            if *c + 4 > bytes.len() { return Err("truncated state blob".into()); }
            let v = u32::from_le_bytes(bytes[*c..*c + 4].try_into().unwrap());
            *c += 4;
            Ok(v)
        };
        let pos = read_u64(&mut cur)? as usize;
        let n_gdp = read_u32(&mut cur)? as usize;
        let n_attn = read_u32(&mut cur)? as usize;
        let n_idx = read_u32(&mut cur)? as usize;
        if pos != tokens.len() || pos >= self.max_seq
            || n_gdp != self.gdp_states.len()
            || n_attn != self.attn_k_caches.len()
            || n_idx != self.idx_k_caches.len()
        {
            return Err("state checkpoint geometry mismatch".into());
        }
        self.reset_cache()?;
        for g in &self.gdp_states {
            let s_len = read_u64(&mut cur)? as usize;
            if s_len != g.s_state.bytes || cur + s_len > bytes.len() { return Err("bad gdp s_state".into()); }
            self.cuda.h2d(g.s_state.ptr, &bytes[cur..cur + s_len])?;
            cur += s_len;
            let c_len = read_u64(&mut cur)? as usize;
            if c_len != g.conv.bytes || cur + c_len > bytes.len() { return Err("bad gdp conv".into()); }
            self.cuda.h2d(g.conv.ptr, &bytes[cur..cur + c_len])?;
            cur += c_len;
        }
        for i in 0..n_attn {
            let k_len = read_u64(&mut cur)? as usize;
            if k_len > self.attn_k_caches[i].bytes || cur + k_len > bytes.len() { return Err("bad kv k".into()); }
            if k_len > 0 { self.cuda.h2d(self.attn_k_caches[i].ptr, &bytes[cur..cur + k_len])?; }
            cur += k_len;
            let v_len = read_u64(&mut cur)? as usize;
            if v_len > self.attn_v_caches[i].bytes || cur + v_len > bytes.len() { return Err("bad kv v".into()); }
            if v_len > 0 { self.cuda.h2d(self.attn_v_caches[i].ptr, &bytes[cur..cur + v_len])?; }
            cur += v_len;
        }
        for i in 0..n_idx {
            let i_len = read_u64(&mut cur)? as usize;
            if i_len > self.idx_k_caches[i].bytes || cur + i_len > bytes.len() { return Err("bad idx k".into()); }
            if i_len > 0 { self.cuda.h2d(self.idx_k_caches[i].ptr, &bytes[cur..cur + i_len])?; }
            cur += i_len;
        }
        let ph_len = read_u64(&mut cur)? as usize;
        if ph_len == self.scratch.pending_h.bytes && cur + ph_len <= bytes.len() {
            self.cuda.h2d(self.scratch.pending_h.ptr, &bytes[cur..cur + ph_len])?;
        }
        self.kv_pos = pos;
        self.tok_history.clear();
        self.tok_history.extend_from_slice(tokens);
        Ok(())
    }

    pub fn reset_cache(&mut self) -> Result<(), String> {
        self.release_borrowed_prefill();
        let _ = self.flush_pending_demote();
        self.kv_pos = 0;
        self.tok_history.clear();
        self.committed_image_hashes.clear();
        for g in &self.gdp_states {
            self.cuda.memset_zero(g.s_state.ptr, g.s_state.bytes)?;
            self.cuda.memset_zero(g.conv.ptr, g.conv.bytes)?;
        }
        self.cuda.memset_zero(self.scratch.pending_h.ptr, self.scratch.pending_h.bytes)?;
        if let Some(ref mut m) = self.mtp {
            m.kv_pos = 0;
        }
        Ok(())
    }

    fn fetch_tok_embeds(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.fetch_tok_embeds_mm(tokens, None)
    }

    fn fetch_tok_embeds_mm(&mut self, tokens: &[u32], mm: Option<(&MultimodalPrompt, usize)>) -> Result<(), String> {
        let dim = self.cfg.dim;
        let row_bytes = self.tok_emb_raw_buf.len();
        let shard_idx = self.tok_emb_info.shard_idx;
        let base_off = self.tok_emb_info.file_offset;
        let ty = self.tok_emb_info.ggml_type;
        let h_emb = self.scratch.h_emb.as_f32_mut_slice();
        for (bi, &tid) in tokens.iter().enumerate() {
            if let Some((prompt, abs_base)) = mm {
                if let Some(vis_emb) = prompt.embedding_at(abs_base + bi) {
                    h_emb[bi * dim..(bi + 1) * dim].copy_from_slice(vis_emb);
                    continue;
                }
            }
            if let Some(cached) = self.tok_emb_cache.get(&tid) {
                h_emb[bi * dim..(bi + 1) * dim].copy_from_slice(cached);
            } else {
                let off = base_off + (tid as u64) * (row_bytes as u64);
                self.tok_emb_reader.read_exact_bytes(shard_idx, off, &mut self.tok_emb_raw_buf)?;
                let mut dec = vec![0.0f32; dim];
                dequantize_row(ty, &self.tok_emb_raw_buf, &mut dec);
                h_emb[bi * dim..(bi + 1) * dim].copy_from_slice(&dec);
                if self.tok_emb_cache.len() > 4096 {
                    self.tok_emb_cache.clear();
                }
                self.tok_emb_cache.insert(tid, dec);
            }
        }
        Ok(())
    }

    fn flush_pending_demote(&mut self) -> Result<(), String> {
        let Some((ram_slot, ev_key, ev_loc)) = self.pending_demote.take() else {
            return Ok(());
        };
        self.vram_exp_cache.sync_copy_stream(&self.cuda)?;
        let (dg, du, dd) = self.vram_exp_cache.demote_slices(0, ev_loc.up_bytes, ev_loc.down_bytes);
        self.ram_exp_cache.commit_demoted_slot(ram_slot, ev_key, dg, du, dd);
        Ok(())
    }

    #[inline]
    fn poke_p0_if_needed(&self, last_poke: &mut Instant) -> Result<(), String> {
        if last_poke.elapsed().as_secs_f64() >= 0.004 {
            let iters = ((0.60 * self.p0_iters_per_ms) as i32).clamp(10_000, 75_000);
            self.kernels.p0_keepalive(&self.cuda, self.scratch.p0_sink.ptr, iters, 20, self.cuda.compute_stream)?;
            let _ = self.cuda.stream_kick(self.cuda.compute_stream);
            *last_poke = Instant::now();
        }
        Ok(())
    }

    /// Execute CPU subset of ungated 2-matrix Latent MoE experts (`768 -> 4096 -> 768`, clamped ReLU²)
    /// Supports arbitrary prefill batch sizes (`b_cnt` up to 512) by sub-batching into L3-friendly
    /// `cpu_q8_mid` windows and tiling >16 token routes per expert in chunks of 16.
    #[allow(clippy::too_many_arguments)]
    fn run_cpu_latent_moe_jobs(
        cpu_pool: &CpuPool,
        ram_cache: &RamExpertCache,
        locs: &[NemoExpertDiskLoc],
        u_ty: GgmlType,
        d_ty: GgmlType,
        latent_dim: usize,
        effn: usize,
        relu_clamp: f32,
        b_cnt: usize,
        h_latent_in: &[f32],
        cpu_q8_x: &mut [Vec<CpuQ8Block>],
        cpu_q8_mid: &mut [Vec<CpuQ8Block>],
        cpu_mid: &mut [f32],
        h_delta: &mut [f32],
        subset: &[(usize, usize, Vec<(usize, f32)>)],
        zero_delta: bool,
        quantize_x: bool,
    ) {
        if subset.is_empty() {
            return;
        }
        if quantize_x {
            for bi in 0..b_cnt {
                quantize_f32_to_cpu_q8(&h_latent_in[bi * latent_dim..(bi + 1) * latent_dim], &mut cpu_q8_x[bi]);
            }
        }
        let u_rb = u_ty.row_bytes(latent_dim);
        let d_rb = d_ty.row_bytes(effn);
        let has_vnni = cpu_pool.has_vnni;
        let max_mids = cpu_q8_mid.len();

        struct Job<'a> {
            u: &'a [u8],
            d: &'a [u8],
            routes: &'a [(usize, f32)],
            mid_base: usize,
        }

        let mut cur_sub = 0usize;
        let mut need_zero = zero_delta;
        while cur_sub < subset.len() {
            let mut jobs: Vec<Job<'_>> = Vec::new();
            let mut total_mids = 0usize;
            while cur_sub < subset.len() {
                let (eid, slot, ref routes) = subset[cur_sub];
                if !jobs.is_empty() && total_mids + routes.len() > max_mids {
                    break;
                }
                let loc = locs[eid];
                let (_, u, d) = ram_cache.slot_slices_sized(slot, 0, loc.up_bytes, loc.down_bytes);
                jobs.push(Job { u, d, routes: routes.as_slice(), mid_base: total_mids });
                total_mids += routes.len();
                cur_sub += 1;
            }
            if jobs.is_empty() || total_mids > max_mids {
                break;
            }

            // Barrier 1: Up projection + Clamped ReLU² (tiling >16 routes per expert in 16-token strips!)
            let total_u_rows = jobs.len() * effn;
            let mid_ptr = cpu_mid.as_mut_ptr() as usize;
            let q8x_ref: &[Vec<CpuQ8Block>] = cpu_q8_x;
            cpu_pool.parallel_for(|tid, nt| {
                let chunk = (total_u_rows + nt - 1) / nt;
                let idx0 = tid * chunk;
                let idx1 = (idx0 + chunk).min(total_u_rows);
                if idx0 >= idx1 { return; }
                let mid_base_ptr = mid_ptr as *mut f32;
                let mut u_tmp = [0.0f32; 16];
                let mut xs_f32: [&[f32]; 16] = [&[]; 16];
                let mut xs_q8: [&[CpuQ8Block]; 16] = [&[]; 16];

                let mut cur = idx0;
                while cur < idx1 {
                    let ji = cur / effn;
                    let r_start = cur % effn;
                    let r_end = (idx1 - ji * effn).min(effn);
                    let job = &jobs[ji];
                    let n_tok = job.routes.len();
                    if n_tok == 1 {
                        let bi = job.routes[0].0;
                        let xf0 = &h_latent_in[bi * latent_dim..(bi + 1) * latent_dim];
                        let xq0 = q8x_ref[bi].as_slice();
                        let mut r = r_start;
                        while r + 2 <= r_end {
                            let uw0 = &job.u[r * u_rb..(r + 1) * u_rb];
                            let uw1 = &job.u[(r + 1) * u_rb..(r + 2) * u_rb];
                            let (v0, v1) = vec_dot_quant_2row_b1_dispatched(has_vnni, u_ty, uw0, uw1, xf0, xq0);
                            unsafe {
                                *mid_base_ptr.add(job.mid_base * effn + r) = clamped_relu2_scalar(v0, relu_clamp);
                                *mid_base_ptr.add(job.mid_base * effn + r + 1) = clamped_relu2_scalar(v1, relu_clamp);
                            }
                            r += 2;
                        }
                        if r < r_end {
                            let uw = &job.u[r * u_rb..(r + 1) * u_rb];
                            vec_dot_quant_multi_dispatched(has_vnni, u_ty, uw, &[xf0], &[xq0], &mut u_tmp[..1]);
                            unsafe {
                                *mid_base_ptr.add(job.mid_base * effn + r) = clamped_relu2_scalar(u_tmp[0], relu_clamp);
                            }
                        }
                    } else {
                        let mut t0 = 0usize;
                        while t0 < n_tok {
                            let tc = (n_tok - t0).min(16);
                            for t in 0..tc {
                                let bi = job.routes[t0 + t].0;
                                xs_f32[t] = &h_latent_in[bi * latent_dim..(bi + 1) * latent_dim];
                                xs_q8[t] = q8x_ref[bi].as_slice();
                            }
                            let xf = &xs_f32[..tc];
                            let xq = &xs_q8[..tc];
                            for r in r_start..r_end {
                                let uw = &job.u[r * u_rb..(r + 1) * u_rb];
                                vec_dot_quant_multi_dispatched(has_vnni, u_ty, uw, xf, xq, &mut u_tmp[..tc]);
                                for t in 0..tc {
                                    unsafe {
                                        *mid_base_ptr.add((job.mid_base + t0 + t) * effn + r) =
                                            clamped_relu2_scalar(u_tmp[t], relu_clamp);
                                    }
                                }
                            }
                            t0 += tc;
                        }
                    }
                    cur = ji * effn + r_end;
                }
            });

            if total_mids >= 8 {
                let q8m_ptr = cpu_q8_mid.as_mut_ptr() as usize;
                let mid_ro: &[f32] = cpu_mid;
                cpu_pool.parallel_for(|tid, nt| {
                    let chunk = (total_mids + nt - 1) / nt;
                    let m0 = tid * chunk;
                    let m1 = (m0 + chunk).min(total_mids);
                    if m0 >= m1 { return; }
                    let q8m_base = q8m_ptr as *mut Vec<CpuQ8Block>;
                    for m in m0..m1 {
                        let dst = unsafe { &mut *q8m_base.add(m) };
                        quantize_f32_to_cpu_q8(&mid_ro[m * effn..(m + 1) * effn], dst);
                    }
                });
            } else {
                for m in 0..total_mids {
                    quantize_f32_to_cpu_q8(&cpu_mid[m * effn..(m + 1) * effn], &mut cpu_q8_mid[m]);
                }
            }

            // Barrier 2: Down projection + weighted accumulate into latent_delta [B, latent_dim]
            let delta_ptr = h_delta.as_mut_ptr() as usize;
            let mid_ref: &[f32] = cpu_mid;
            let q8m_ref: &[Vec<CpuQ8Block>] = cpu_q8_mid;
            let do_zero = need_zero;
            cpu_pool.parallel_for(|tid, nt| {
                let chunk = (latent_dim + nt - 1) / nt;
                let r0 = tid * chunk;
                let r1 = (r0 + chunk).min(latent_dim);
                if r0 >= r1 { return; }
                let delta_base = delta_ptr as *mut f32;
                if do_zero {
                    for bi in 0..b_cnt {
                        for r in r0..r1 {
                            unsafe { *delta_base.add(bi * latent_dim + r) = 0.0; }
                        }
                    }
                }
                let mut d_tmp = [0.0f32; 16];
                let mut mf: [&[f32]; 16] = [&[]; 16];
                let mut mq: [&[CpuQ8Block]; 16] = [&[]; 16];
                for job in &jobs {
                    let n_tok = job.routes.len();
                    if n_tok == 1 {
                        let (bi, w) = job.routes[0];
                        let m = job.mid_base;
                        let mf0 = &mid_ref[m * effn..(m + 1) * effn];
                        let mq0 = q8m_ref[m].as_slice();
                        let mut r = r0;
                        while r + 2 <= r1 {
                            let dw0 = &job.d[r * d_rb..(r + 1) * d_rb];
                            let dw1 = &job.d[(r + 1) * d_rb..(r + 2) * d_rb];
                            let (v0, v1) = vec_dot_quant_2row_b1_dispatched(has_vnni, d_ty, dw0, dw1, mf0, mq0);
                            unsafe {
                                *delta_base.add(bi * latent_dim + r) += w * v0;
                                *delta_base.add(bi * latent_dim + r + 1) += w * v1;
                            }
                            r += 2;
                        }
                        if r < r1 {
                            let dw = &job.d[r * d_rb..(r + 1) * d_rb];
                            vec_dot_quant_multi_dispatched(has_vnni, d_ty, dw, &[mf0], &[mq0], &mut d_tmp[..1]);
                            unsafe { *delta_base.add(bi * latent_dim + r) += w * d_tmp[0]; }
                        }
                    } else {
                        let mut t0 = 0usize;
                        while t0 < n_tok {
                            let tc = (n_tok - t0).min(16);
                            for t in 0..tc {
                                let m = job.mid_base + t0 + t;
                                mf[t] = &mid_ref[m * effn..(m + 1) * effn];
                                mq[t] = q8m_ref[m].as_slice();
                            }
                            for r in r0..r1 {
                                let dw = &job.d[r * d_rb..(r + 1) * d_rb];
                                vec_dot_quant_multi_dispatched(has_vnni, d_ty, dw, &mf[..tc], &mq[..tc], &mut d_tmp[..tc]);
                                for t in 0..tc {
                                    let (bi, w) = job.routes[t0 + t];
                                    unsafe { *delta_base.add(bi * latent_dim + r) += w * d_tmp[t]; }
                                }
                            }
                            t0 += tc;
                        }
                    }
                }
            });
            need_zero = false;
        }
    }

    /// Launch GPU VRAM-cached routed experts into `scratch.latent_acc [B, latent_dim]`
    fn launch_gpu_latent_moe_jobs(
        &self,
        up_ty: GgmlType,
        down_ty: GgmlType,
        effn: usize,
        b_cnt: usize,
        gpu_jobs: &[(usize, VramExpertPtrs, Vec<(usize, f32)>)],
    ) -> Result<(), String> {
        if gpu_jobs.is_empty() {
            return Ok(());
        }
        let stream = self.cuda.compute_stream;
        let latent = self.cfg.moe_latent_dim as i32;
        let effn_i32 = effn as i32;

        // Flatten into (up_ptr, down_ptr, tok_bi, weight)
        let mut flat: Vec<(CuDevicePtr, CuDevicePtr, usize, f32)> = Vec::with_capacity(gpu_jobs.len() * 2);
        for &(_, ptrs, ref routes) in gpu_jobs {
            for &(bi, w) in routes {
                flat.push((ptrs.up, ptrs.down, bi, w));
            }
        }

        if up_ty == GgmlType::MXFP4 && down_ty == GgmlType::MXFP4 {
            // Fast batched MXFP4 path: up to 16 expert jobs per kernel pair!
            for chunk in flat.chunks(16) {
                let mut u_args = NemoMoeUpArgs16 { up: [0; 16], tok_bi: [0; 16], n_jobs: chunk.len() as i32, _pad: 0 };
                let mut d_args = NemoMoeDownArgs16 { down: [0; 16], weight: [0.0; 16], tok_bi: [0; 16], n_jobs: chunk.len() as i32, batch_b: b_cnt as i32 };
                for (j, &(up_p, dn_p, bi, w)) in chunk.iter().enumerate() {
                    u_args.up[j] = up_p;
                    u_args.tok_bi[j] = bi as i32;
                    d_args.down[j] = dn_p;
                    d_args.weight[j] = w;
                    d_args.tok_bi[j] = bi as i32;
                }
                self.kernels.nc_moe_up_act_mxfp4(
                    &self.cuda, u_args, self.scratch.latent_in.ptr, self.scratch.moe_mid.ptr,
                    effn_i32, latent, self.cfg.relu_clamp, stream,
                )?;
                self.kernels.nc_moe_down_add_mxfp4(
                    &self.cuda, d_args, self.scratch.moe_mid.ptr, self.scratch.latent_acc.ptr,
                    latent, effn_i32, stream,
                )?;
            }
        } else {
            // Generic fallback supporting ANY GgmlType (Q4_K, Q6_K, Q8_0, BF16, F16, Q2_K, etc.)
            let q8_latent_stride = (self.cfg.moe_latent_dim / 32) * 40;
            for &(up_p, dn_p, bi, w) in &flat {
                let xf = self.scratch.latent_in.ptr + (bi * self.cfg.moe_latent_dim * 4) as u64;
                let xq = self.scratch.latent_in_q8.ptr + (bi * q8_latent_stride) as u64;
                self.kernels.gemv(&self.cuda, up_ty, up_p, xf, xq, self.scratch.moe_mid.ptr, 0, effn_i32, latent, 1, false, stream)?;
                let mid_q8 = if down_ty.uses_q8_1_gpu() { self.scratch.moe_mid_q8.ptr } else { 0 };
                self.kernels.nc_clamped_relu2_q8_1(
                    &self.cuda, self.scratch.moe_mid.ptr, self.scratch.moe_mid.ptr, mid_q8,
                    effn_i32, self.cfg.relu_clamp, 1, stream,
                )?;
                self.kernels.gemv(&self.cuda, down_ty, dn_p, self.scratch.moe_mid.ptr, mid_q8, self.scratch.moe_tmp.ptr, 0, latent, effn_i32, 1, false, stream)?;
                let dst = self.scratch.latent_acc.ptr + (bi * self.cfg.moe_latent_dim * 4) as u64;
                self.kernels.vec_axpy(&self.cuda, dst, self.scratch.moe_tmp.ptr, w, latent, stream)?;
            }
        }
        Ok(())
    }

    /// Execute full Latent Shortcut MoE block for trunk layer `il`:
    /// - Input `scratch.cur` = post-mixer `read(hc_ffn_read, ffn_norm)` (for shared expert!)
    /// - Input `scratch.shortcut` = pre-mixer `read(hc_moe_read, ffn_pre_exp_norm)` (for router + latent_down!)
    /// - Output `scratch.blk_out` = `shared_expert(cur) + latent_up(RMSNorm(routed_experts(latent_down(shortcut))))`
    fn execute_trunk_latent_moe(
        &mut self,
        il: usize,
        b_cnt: usize,
        is_decode: bool,
        stats: &mut RunStats,
    ) -> Result<(), String> {
        let stream = self.cuda.compute_stream;
        let dim = self.cfg.dim;
        let latent = self.cfg.moe_latent_dim;
        let n_exp = self.cfg.n_experts;
        let top_k = self.cfg.n_experts_used;
        let b_i32 = b_cnt as i32;

        // 1. Router + Latent Down + D2H + Shared Expert on GPU
        let t_tr = Instant::now();
        let (effn, up_ty, down_ty, exp_bytes) = {
            let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else {
                return Err(format!("Layer {il} is not LatentMoe"));
            };
            self.kernels.gemv(
                &self.cuda, moe.router.ty, moe.router.buf.ptr,
                self.scratch.shortcut.ptr, self.scratch.shortcut_q8.ptr, self.scratch.router.ptr,
                0, n_exp as i32, dim as i32, b_i32, false, stream,
            )?;
            self.kernels.gemv(
                &self.cuda, moe.latent_down.ty, moe.latent_down.buf.ptr,
                self.scratch.shortcut.ptr, self.scratch.shortcut_q8.ptr, self.scratch.latent_in.ptr,
                0, latent as i32, dim as i32, b_i32, false, stream,
            )?;
            if moe.up_ty.uses_q8_1_gpu() {
                self.kernels.quantize_q8_1(&self.cuda, self.scratch.latent_in.ptr, self.scratch.latent_in_q8.ptr, latent as i32, b_i32, stream)?;
            }
            self.cuda.d2h_async(self.scratch.h_router.ptr, self.scratch.router.ptr, b_cnt * n_exp * 4, stream)?;
            self.cuda.d2h_async(self.scratch.h_latent_in.ptr, self.scratch.latent_in.ptr, b_cnt * latent * 4, stream)?;

            // Shared expert: cur -> shexp_up -> clamped_relu2 -> shexp_down -> shexp_out
            self.kernels.gemv(
                &self.cuda, moe.shexp_up.ty, moe.shexp_up.buf.ptr,
                self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.ffn_mid.ptr,
                0, moe.exp_ffn_dim as i32, dim as i32, b_i32, false, stream,
            )?;
            let sh_q8 = if moe.shexp_down.ty.uses_q8_1_gpu() { self.scratch.ffn_mid_q8.ptr } else { 0 };
            self.kernels.nc_clamped_relu2_q8_1(
                &self.cuda, self.scratch.ffn_mid.ptr, self.scratch.ffn_mid.ptr, sh_q8,
                moe.exp_ffn_dim as i32, self.cfg.relu_clamp, b_i32, stream,
            )?;
            self.kernels.gemv(
                &self.cuda, moe.shexp_down.ty, moe.shexp_down.buf.ptr,
                self.scratch.ffn_mid.ptr, sh_q8, self.scratch.shexp_out.ptr,
                0, dim as i32, moe.exp_ffn_dim as i32, b_i32, false, stream,
            )?;
            self.kernels.vec_zero(&self.cuda, self.scratch.latent_acc.ptr, (b_cnt * latent) as i32, stream)?;
            (moe.exp_ffn_dim, moe.up_ty, moe.down_ty, moe.expert_locs[0].total_bytes() as u64)
        };
        self.cuda.sync_stream(stream)?;
        if is_decode {
            stats.t_gpu_trunk_s += dur_s(t_tr.elapsed());
            stats.pcie_bytes_xfer += (b_cnt * (n_exp + latent) * 4) as u64;
        }

        // 2. Route top-K experts on CPU (sigmoid + router bias in score/logit space + scale 3.16)
        let expert_routes = {
            let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
            route_nemochonk_topk(
                self.scratch.h_router.as_f32_slice(),
                &moe.exp_probs_b_cpu,
                n_exp,
                top_k,
                b_cnt,
                self.cfg.router_bias_on_logits,
                self.cfg.expert_weights_norm,
                self.cfg.expert_weights_scale,
            )
        };

        if matches!(self.pending_demote, Some((_, ek, _)) if ek.layer as usize == il) {
            self.flush_pending_demote()?;
        }

        let mut gpu_jobs: Vec<(usize, VramExpertPtrs, Vec<(usize, f32)>)> = Vec::new();
        let mut cpu_ram_hits: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::new();
        let mut nvme_misses: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
        let mut protected_ram_slots: Vec<usize> = Vec::new();

        for (eid, routes) in expert_routes {
            let key = ExpertKey { layer: il as u16, expert: eid as u16 };
            for _ in 0..routes.len() {
                self.vram_exp_cache.record_hit(key);
            }
            if let Some(ptrs) = self.vram_exp_cache.get(key) {
                if is_decode {
                    stats.tier0_vram_hits += 1;
                    stats.vram_bytes_read += exp_bytes;
                }
                gpu_jobs.push((eid, ptrs, routes));
            } else if let Some(slot) = self.ram_exp_cache.touch(key) {
                if is_decode {
                    stats.tier1_ram_hits += 1;
                    stats.ram_bytes_read += exp_bytes;
                }
                protected_ram_slots.push(slot);
                cpu_ram_hits.push((eid, slot, routes));
            } else {
                if is_decode {
                    stats.tier2_nvme_misses += 1;
                    stats.ram_bytes_read += exp_bytes;
                }
                nvme_misses.push((eid, routes));
            }
        }

        // 3. Launch Tier-0 VRAM experts asynchronously on GPU (overlaps behind CPU RAM + NVMe!)
        let t_gpu_exp = Instant::now();
        self.launch_gpu_latent_moe_jobs(up_ty, down_ty, effn, b_cnt, &gpu_jobs)?;
        if is_decode && !gpu_jobs.is_empty() {
            stats.t_gpu_experts_s += dur_s(t_gpu_exp.elapsed());
        }

        // 4. Overlap Tier-2 NVMe wave 0 behind Tier-1 RAM CPU execution!
        //    Allocates RAM slots wave-by-wave (<=16 slots per wave) so large prefill batches
        //    only recycle the coldest ~32 slots instead of evicting all ~4,500 hot RAM experts!
        let has_any_cpu = !cpu_ram_hits.is_empty() || !nvme_misses.is_empty();
        let mut t_cpu_s = 0.0f64;
        let mut last_gpu_poke = Instant::now();
        let mut promo_candidates: Vec<(usize, usize)> = Vec::new(); // (eid, route_count)

        if nvme_misses.is_empty() {
            if !cpu_ram_hits.is_empty() {
                let tc = Instant::now();
                let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
                Self::run_cpu_latent_moe_jobs(
                    &self.cpu_pool, &self.ram_exp_cache, &moe.expert_locs,
                    up_ty, down_ty, latent, effn, self.cfg.relu_clamp, b_cnt,
                    self.scratch.h_latent_in.as_f32_slice(), &mut self.cpu_q8_x, &mut self.cpu_q8_mid,
                    &mut self.cpu_mid, self.scratch.h_latent_delta.as_f32_mut_slice(),
                    &cpu_ram_hits, true, true,
                );
                t_cpu_s += dur_s(tc.elapsed());
                for &(eid, _, ref routes) in &cpu_ram_hits {
                    promo_candidates.push((eid, routes.len()));
                }
            }
        } else {
            // Up to 16 experts per wave (2 matrices/expert <= MAX_QD=32!)
            let max_exp_per_wave = 16usize;

            let alloc_and_submit_wave = |e0: usize, e1: usize,
                                         prot: &[usize],
                                         hit_counts: &[u32],
                                         nvme: &mut MultiShardNvmeReader,
                                         ram: &mut RamExpertCache,
                                         locs: &[NemoExpertDiskLoc],
                                         misses: &[(usize, Vec<(usize, f32)>)],
                                         il_u16: u16,
                                         n_exp: usize| -> Result<Vec<usize>, String> {
                let mut wave_prot: Vec<usize> = Vec::with_capacity(prot.len() + (e1 - e0));
                wave_prot.extend_from_slice(prot);
                let mut slots = Vec::with_capacity(e1 - e0);
                let mut reqs: Vec<ShardDirectReadRaw> = Vec::with_capacity((e1 - e0) * 2);
                for k in e0..e1 {
                    let eid = misses[k].0;
                    let key = ExpertKey { layer: il_u16, expert: eid as u16 };
                    let slot = ram.alloc_slot_lfu(key, &wave_prot, hit_counts, n_exp);
                    wave_prot.push(slot);
                    slots.push(slot);
                    let loc = locs[eid];
                    let (_, _, up, uc, dp, dc) = ram.slot_direct_raw_ptrs(slot);
                    reqs.push(ShardDirectReadRaw {
                        shard_idx: loc.up_shard,
                        req: DirectReadRaw { file_offset: loc.up_off, raw_dst: up, raw_cap: uc, exact_len: loc.up_bytes },
                    });
                    reqs.push(ShardDirectReadRaw {
                        shard_idx: loc.down_shard,
                        req: DirectReadRaw { file_offset: loc.down_off, raw_dst: dp, raw_cap: dc, exact_len: loc.down_bytes },
                    });
                }
                let skips = nvme.submit_direct_wave(&reqs)?;
                for (i, &slot) in slots.iter().enumerate() {
                    ram.set_head_skips(slot, [0, skips[i * 2], skips[i * 2 + 1]]);
                }
                Ok(slots)
            };

            let mut t_io_wait_s = 0.0f64;
            let mut io_bytes_total = 0u64;
            let mut cur_e0 = 0usize;
            let mut cur_e1 = max_exp_per_wave.min(nvme_misses.len());

            // Submit Wave 0 while protecting `cpu_ram_hits`!
            let mut cur_slots = {
                let t_sub = Instant::now();
                let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
                let s = alloc_and_submit_wave(
                    cur_e0, cur_e1, &protected_ram_slots, &self.vram_exp_cache.hit_counts,
                    &mut self.nvme_reader, &mut self.ram_exp_cache,
                    &moe.expert_locs, &nvme_misses, il as u16, n_exp,
                )?;
                t_io_wait_s += dur_s(t_sub.elapsed());
                s
            };

            let mut x_quantized = false;
            let mut delta_initialized = false;
            if !cpu_ram_hits.is_empty() {
                let tc = Instant::now();
                let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
                Self::run_cpu_latent_moe_jobs(
                    &self.cpu_pool, &self.ram_exp_cache, &moe.expert_locs,
                    up_ty, down_ty, latent, effn, self.cfg.relu_clamp, b_cnt,
                    self.scratch.h_latent_in.as_f32_slice(), &mut self.cpu_q8_x, &mut self.cpu_q8_mid,
                    &mut self.cpu_mid, self.scratch.h_latent_delta.as_f32_mut_slice(),
                    &cpu_ram_hits, true, true,
                );
                x_quantized = true;
                delta_initialized = true;
                t_cpu_s += dur_s(tc.elapsed());
                for &(eid, _, ref routes) in &cpu_ram_hits {
                    promo_candidates.push((eid, routes.len()));
                }
                self.poke_p0_if_needed(&mut last_gpu_poke)?;
            }

            // `cpu_ram_hits` are now finished -> future waves only need to protect `cur_slots`!
            loop {
                let tw = Instant::now();
                io_bytes_total += self.nvme_reader.finish_direct_wave()?;
                t_io_wait_s += dur_s(tw.elapsed());

                let next_e0 = cur_e1;
                let next_e1 = (cur_e1 + max_exp_per_wave).min(nvme_misses.len());
                let has_next_wave = next_e0 < next_e1;
                let next_slots = if has_next_wave {
                    let t_sub = Instant::now();
                    let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
                    let s = alloc_and_submit_wave(
                        next_e0, next_e1, &cur_slots, &self.vram_exp_cache.hit_counts,
                        &mut self.nvme_reader, &mut self.ram_exp_cache,
                        &moe.expert_locs, &nvme_misses, il as u16, n_exp,
                    )?;
                    t_io_wait_s += dur_s(t_sub.elapsed());
                    s
                } else {
                    Vec::new()
                };

                let mut wave_jobs: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::with_capacity(cur_e1 - cur_e0);
                for (i, k) in (cur_e0..cur_e1).enumerate() {
                    let eid = nvme_misses[k].0;
                    let routes = std::mem::take(&mut nvme_misses[k].1);
                    promo_candidates.push((eid, routes.len()));
                    wave_jobs.push((eid, cur_slots[i], routes));
                }
                let tc2 = Instant::now();
                let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
                Self::run_cpu_latent_moe_jobs(
                    &self.cpu_pool, &self.ram_exp_cache, &moe.expert_locs,
                    up_ty, down_ty, latent, effn, self.cfg.relu_clamp, b_cnt,
                    self.scratch.h_latent_in.as_f32_slice(), &mut self.cpu_q8_x, &mut self.cpu_q8_mid,
                    &mut self.cpu_mid, self.scratch.h_latent_delta.as_f32_mut_slice(),
                    &wave_jobs, !delta_initialized, !x_quantized,
                );
                x_quantized = true;
                delta_initialized = true;
                t_cpu_s += dur_s(tc2.elapsed());

                if !has_next_wave {
                    break;
                }
                self.poke_p0_if_needed(&mut last_gpu_poke)?;
                cur_e0 = next_e0;
                cur_e1 = next_e1;
                cur_slots = next_slots;
            }

            if is_decode {
                stats.t_nvme_io_s += t_io_wait_s;
                stats.nvme_bytes_read += io_bytes_total;
            }
        }

        // 5. Merge CPU latent delta -> GPU `latent_acc`, then RMSNorm(routed_norm) -> latent_up -> + shexp_out!
        if has_any_cpu {
            if is_decode {
                stats.t_cpu_experts_s += t_cpu_s;
                stats.pcie_bytes_xfer += (b_cnt * latent * 4) as u64;
            }
            self.cuda.h2d_async(self.scratch.moe_tmp.ptr, self.scratch.h_latent_delta.ptr, b_cnt * latent * 4, stream)?;
            self.kernels.vec_add(&self.cuda, self.scratch.latent_acc.ptr, self.scratch.moe_tmp.ptr, (b_cnt * latent) as i32, stream)?;
        }

        let t_post = Instant::now();
        {
            let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
            let lu_q8 = if moe.latent_up.ty.uses_q8_1_gpu() { self.scratch.latent_norm_q8.ptr } else { 0 };
            if lu_q8 != 0 {
                self.kernels.rms_norm_and_q8_1(
                    &self.cuda, self.scratch.latent_acc.ptr, moe.routed_norm.ptr,
                    self.scratch.latent_norm.ptr, lu_q8, latent as i32, self.cfg.rms_eps, b_i32, stream,
                )?;
            } else {
                self.kernels.rms_norm(
                    &self.cuda, self.scratch.latent_acc.ptr, moe.routed_norm.ptr,
                    self.scratch.latent_norm.ptr, latent as i32, self.cfg.rms_eps, b_i32, stream,
                )?;
            }
            self.kernels.gemv(
                &self.cuda, moe.latent_up.ty, moe.latent_up.buf.ptr,
                self.scratch.latent_norm.ptr, lu_q8, self.scratch.blk_out.ptr,
                0, dim as i32, latent as i32, b_i32, false, stream,
            )?;
            self.kernels.vec_add(&self.cuda, self.scratch.blk_out.ptr, self.scratch.shexp_out.ptr, (b_cnt * dim) as i32, stream)?;
        }
        if is_decode {
            stats.t_gpu_trunk_s += dur_s(t_post.elapsed());
        }

        // 6. Dynamic Async Hot-Expert VRAM Promotion + Pipelined Swap-Demote
        if !promo_candidates.is_empty() && self.vram_exp_cache.num_slots > 0 {
            let t_prom = Instant::now();
            if b_cnt > 1 && promo_candidates.len() > 1 {
                promo_candidates.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            }
            let max_promos = if self.vram_exp_cache.has_empty_slots() {
                8
            } else if is_decode {
                1
            } else {
                4
            };
            let mut promoted_cnt = 0usize;
            for &(eid, _) in &promo_candidates {
                if promoted_cnt >= max_promos {
                    break;
                }
                let key = ExpertKey { layer: il as u16, expert: eid as u16 };
                let Some(slot) = self.ram_exp_cache.touch(key) else {
                    continue;
                };
                if self.pending_demote.is_some() && !self.vram_exp_cache.has_empty_slots() {
                    self.flush_pending_demote()?;
                }
                let loc = {
                    let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
                    moe.expert_locs[eid]
                };
                let (gb, ub, db) = self.ram_exp_cache.slot_slices_sized(slot, 0, loc.up_bytes, loc.down_bytes);
                let (promoted, evicted) = self.vram_exp_cache.maybe_promote_or_swap(&self.cuda, key, gb, ub, db)?;
                if promoted {
                    if let Some(ev_key) = evicted {
                        let ev_loc = {
                            let NemoFfn::LatentMoe(ref moe) = self.layers[ev_key.layer as usize].ffn else { unreachable!() };
                            moe.expert_locs[ev_key.expert as usize]
                        };
                        self.ram_exp_cache.reserve_for_demote(slot, key);
                        self.pending_demote = Some((slot, ev_key, ev_loc));
                        if is_decode {
                            stats.pcie_bytes_xfer += ev_loc.total_bytes() as u64;
                        }
                    } else {
                        self.ram_exp_cache.remove(key);
                    }
                    promoted_cnt += 1;
                    if is_decode {
                        stats.vram_promotions += 1;
                        stats.pcie_bytes_xfer += loc.total_bytes() as u64;
                    }
                }
            }
            if is_decode && promoted_cnt > 0 {
                stats.t_vram_promote_s += dur_s(t_prom.elapsed());
            }
        }
        Ok(())
    }

    /// Execute DSA / MQA Attention layer (NoPE, H=16, H_kv=1, HD=256).
    /// Automatically bypasses indexer scoring when `start_pos + b_cnt <= indexer_top_k` (`2048`).
    fn run_dsa_mqa_layer(
        &self,
        il: usize,
        b_cnt: usize,
        start_pos: usize,
    ) -> Result<(), String> {
        let stream = self.cuda.compute_stream;
        let dim = self.cfg.dim as i32;
        let h = self.cfg.n_heads as i32;
        let hkv = self.cfg.n_kv_heads_per_layer[il] as i32;
        let hd = self.cfg.head_dim as i32;
        let q_dim = h * hd;
        let kv_dim = hkv * hd;
        let b_i32 = b_cnt as i32;

        let NemoMixer::DsaMqa {
            attn_idx, ref wq, ref wk, ref wv, ref wo,
            ref idx_q_norm, ref idx_q_norm_b, ref idx_k_norm, ref idx_k_norm_b,
            ref idx_q_b, ref idx_k, ref idx_proj,
        } = self.layers[il].mixer else {
            return Err(format!("Layer {il} is not DsaMqa"));
        };

        // 1. Q, K, V projections (NoPE — no RoPE!)
        self.kernels.gemv(&self.cuda, wq.ty, wq.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_q.ptr, 0, q_dim, dim, b_i32, false, stream)?;
        self.kernels.gemv(&self.cuda, wk.ty, wk.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_k.ptr, 0, kv_dim, dim, b_i32, false, stream)?;
        self.kernels.gemv(&self.cuda, wv.ty, wv.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_v.ptr, 0, kv_dim, dim, b_i32, false, stream)?;

        // 2. Append K, V into KV cache
        self.kernels.kv_update_f16(
            &self.cuda, self.scratch.gdp_k.ptr, self.scratch.gdp_v.ptr,
            self.attn_k_caches[attn_idx].ptr, self.attn_v_caches[attn_idx].ptr,
            hkv, hd, start_pos as i32, 0, self.max_seq as i32, b_i32,
            self.kv_type_k.code(), self.kv_type_v.code(), stream,
        )?;

        // 3. If max_seq > indexer_top_k, ALWAYS store indexer key `ik = LayerNorm(idx_k @ cur)` into idx_k_cache!
        let use_dsa_cache = !self.idx_k_caches.is_empty();
        if use_dsa_cache {
            if let (Some(ik_w), Some(kn), Some(knb), Some(ik_buf)) = (idx_k, idx_k_norm, idx_k_norm_b, self.scratch.idx_k.as_ref()) {
                let d_idx = self.cfg.indexer_head_dim as i32;
                self.kernels.gemv(&self.cuda, ik_w.ty, ik_w.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, ik_buf.ptr, 0, d_idx, dim, b_i32, false, stream)?;
                self.kernels.nc_layer_norm_q8_1(
                    &self.cuda, ik_buf.ptr, kn.ptr, knb.ptr, 0, 0, self.idx_k_caches[attn_idx].ptr,
                    d_idx, self.cfg.norm_eps, start_pos as i32, 0, self.max_seq as i32, b_i32, stream,
                )?;
            }
        }

        let scale = 1.0f32 / (hd as f32).sqrt();
        let wo_q8 = if wo.ty.uses_q8_1_gpu() { self.scratch.gdp_out_q8.ptr } else { 0 };
        let wo_f32 = if wo.ty.uses_q8_1_gpu() { 0 } else { self.scratch.gdp_out.ptr };

        let max_vis = start_pos + b_cnt;
        if !use_dsa_cache || max_vis <= self.cfg.indexer_top_k {
            // Every visible cell is within top-K -> exact dense MQA (zero indexer overhead!)
            self.kernels.gqa_attention_f16(
                &self.cuda, self.scratch.gdp_q.ptr,
                self.attn_k_caches[attn_idx].ptr, self.attn_v_caches[attn_idx].ptr,
                0, 0, wo_f32, wo_q8,
                h, hkv, hd, start_pos as i32, 0, 0, scale, b_i32,
                self.kv_type_k.code(), self.kv_type_v.code(), stream,
            )?;
        } else {
            // Long-context DSA (> 2048): score all visible keys with Lightning Indexer -> select top-K -> sparse MQA!
            let h_idx = self.cfg.indexer_n_head as i32;
            let d_idx = self.cfg.indexer_head_dim as i32;
            let top_k = self.cfg.indexer_top_k;
            let qn = idx_q_norm.as_ref().unwrap();
            let qnb = idx_q_norm_b.as_ref().unwrap();
            let qb_w = idx_q_b.as_ref().unwrap();
            let ip_w = idx_proj.as_ref().unwrap();
            let qn_f32 = self.scratch.idx_qn_f32.as_ref().unwrap();
            let qn_q8 = self.scratch.idx_qn_q8.as_ref().unwrap();
            let iq_buf = self.scratch.idx_q.as_ref().unwrap();
            let iw_buf = self.scratch.idx_w.as_ref().unwrap();
            let sc_buf = self.scratch.idx_scores.as_ref().unwrap();
            let tk_buf = self.scratch.idx_topk.as_ref().unwrap();
            let h_sc = self.scratch.h_idx_scores.as_ref().unwrap();
            let h_tk = self.scratch.h_idx_topk.as_ref().unwrap();

            let qn_q8_ptr = if qb_w.ty.uses_q8_1_gpu() { qn_q8.ptr } else { 0 };
            self.kernels.nc_layer_norm_q8_1(
                &self.cuda, self.scratch.cur.ptr, qn.ptr, qnb.ptr, qn_f32.ptr, qn_q8_ptr, 0,
                dim, self.cfg.norm_eps, 0, 0, self.max_seq as i32, b_i32, stream,
            )?;
            self.kernels.gemv(&self.cuda, qb_w.ty, qb_w.buf.ptr, qn_f32.ptr, qn_q8_ptr, iq_buf.ptr, 0, h_idx * d_idx, dim, b_i32, false, stream)?;
            self.kernels.gemv(&self.cuda, ip_w.ty, ip_w.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, iw_buf.ptr, 0, h_idx, dim, b_i32, false, stream)?;

            let iw_scale = 1.0f32 / ((h_idx * d_idx) as f32).sqrt();
            let dsa_chunk = self.scratch.dsa_chunk;
            let q_dim_usize = q_dim as usize;
            let q_q8_row_bytes = (q_dim_usize / 32) * 40;
            let iq_row_bytes = (h_idx * d_idx) as usize * 4;
            let iw_row_bytes = h_idx as usize * 4;

            let mut bi0 = 0usize;
            while bi0 < b_cnt {
                let sub_b = (b_cnt - bi0).min(dsa_chunk);
                let sub_start_pos = start_pos + bi0;
                let score_stride = sub_start_pos + sub_b;

                let sub_iq_ptr = iq_buf.ptr + (bi0 * iq_row_bytes) as u64;
                let sub_iw_ptr = iw_buf.ptr + (bi0 * iw_row_bytes) as u64;
                let sub_q_ptr = self.scratch.gdp_q.ptr + (bi0 * q_dim_usize * 4) as u64;
                let sub_wo_f32 = if wo_f32 != 0 { wo_f32 + (bi0 * q_dim_usize * 4) as u64 } else { 0 };
                let sub_wo_q8 = if wo_q8 != 0 { wo_q8 + (bi0 * q_q8_row_bytes) as u64 } else { 0 };

                self.kernels.nc_dsa_indexer_scores(
                    &self.cuda, sub_iq_ptr, sub_iw_ptr, self.idx_k_caches[attn_idx].ptr, sc_buf.ptr,
                    h_idx, d_idx, sub_start_pos as i32, score_stride as i32, iw_scale, sub_b as i32, stream,
                )?;
                self.cuda.d2h_async(h_sc.ptr, sc_buf.ptr, sub_b * score_stride * 4, stream)?;
                self.cuda.sync_stream(stream)?;

                // Exact O(N) top-K selection per token in sub-chunk (parallelized when sub_b >= 4!)
                let scores_host = h_sc.as_f32_slice();
                let topk_ptr = h_tk.ptr as usize;
                if sub_b >= 4 && score_stride > top_k {
                    self.cpu_pool.parallel_for(|tid, nt| {
                        let mut pairs: Vec<(i32, f32)> = Vec::with_capacity(score_stride);
                        let mut bi = tid;
                        while bi < sub_b {
                            let n_vis = sub_start_pos + bi + 1;
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut((topk_ptr as *mut i32).add(bi * top_k), top_k)
                            };
                            if n_vis <= top_k {
                                for t in 0..n_vis { dst[t] = t as i32; }
                                for t in n_vis..top_k { dst[t] = -1; }
                            } else {
                                pairs.clear();
                                let row = &scores_host[bi * score_stride..bi * score_stride + n_vis];
                                for (t, &sc) in row.iter().enumerate() {
                                    pairs.push((t as i32, sc));
                                }
                                pairs.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
                                for j in 0..top_k {
                                    dst[j] = pairs[j].0;
                                }
                            }
                            bi += nt;
                        }
                    });
                } else {
                    let topk_host = unsafe { std::slice::from_raw_parts_mut(h_tk.ptr as *mut i32, sub_b * top_k) };
                    let mut pairs: Vec<(i32, f32)> = Vec::with_capacity(score_stride);
                    for bi in 0..sub_b {
                        let n_vis = sub_start_pos + bi + 1;
                        let dst = &mut topk_host[bi * top_k..(bi + 1) * top_k];
                        if n_vis <= top_k {
                            for t in 0..n_vis { dst[t] = t as i32; }
                            for t in n_vis..top_k { dst[t] = -1; }
                        } else {
                            pairs.clear();
                            let row = &scores_host[bi * score_stride..bi * score_stride + n_vis];
                            for (t, &sc) in row.iter().enumerate() {
                                pairs.push((t as i32, sc));
                            }
                            pairs.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
                            for j in 0..top_k {
                                dst[j] = pairs[j].0;
                            }
                        }
                    }
                }
                self.cuda.h2d_async(tk_buf.ptr, h_tk.ptr, sub_b * top_k * 4, stream)?;
                self.kernels.nc_dsa_sparse_mqa_f16(
                    &self.cuda, sub_q_ptr,
                    self.attn_k_caches[attn_idx].ptr, self.attn_v_caches[attn_idx].ptr,
                    tk_buf.ptr, sub_wo_f32, sub_wo_q8,
                    h, hkv, hd, top_k as i32, top_k as i32, scale, sub_b as i32,
                    self.kv_type_k.code(), self.kv_type_v.code(), stream,
                )?;
                bi0 += sub_b;
            }
        }

        // 4. Output projection `wo`
        self.kernels.gemv(&self.cuda, wo.ty, wo.buf.ptr, wo_f32, wo_q8, self.scratch.blk_out.ptr, 0, dim, q_dim, b_i32, false, stream)?;
        Ok(())
    }

    /// Forward `tokens` (`B = 1..max_batch`) through trunk `blk.0..39` + `hc_head_read` + `output_norm` + `lm_head`.
    /// When `commit == false`, GDP states & conv states stay UNMODIFIED (pending updates saved for `commit_speculative`!).
    /// Saves post-`output_norm` hidden state into `scratch.h_nextn [B, dim]` for MTP!
    pub fn forward_tokens(
        &mut self,
        tokens: &[u32],
        is_decode: bool,
        greedy_gpu_only: bool,
        commit: bool,
        compute_logits: bool,
        stats: &mut RunStats,
    ) -> Result<(Option<u32>, usize), String> {
        self.forward_tokens_mm(tokens, None, is_decode, greedy_gpu_only, commit, compute_logits, stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_tokens_mm(
        &mut self,
        tokens: &[u32],
        mm: Option<(&MultimodalPrompt, usize)>,
        is_decode: bool,
        greedy_gpu_only: bool,
        commit: bool,
        compute_logits: bool,
        stats: &mut RunStats,
    ) -> Result<(Option<u32>, usize), String> {
        let b_cnt = tokens.len();
        if b_cnt == 0 || b_cnt > self.scratch.max_batch {
            return Err(format!("NemoChonk batch size {b_cnt} out of range 1..={}", self.scratch.max_batch));
        }
        if !commit && b_cnt > self.scratch.spec_batch {
            return Err(format!("NemoChonk speculative batch size {b_cnt} exceeds {}", self.scratch.spec_batch));
        }
        let start_pos = self.kv_pos;
        if start_pos + b_cnt > self.max_seq {
            return Err(format!("NemoChonk context overflow: {} + {} > {}", start_pos, b_cnt, self.max_seq));
        }

        self.vram_exp_cache.begin_step(&self.cuda)?;
        let stream = self.cuda.compute_stream;
        let dim = self.cfg.dim;
        let hc = self.cfg.hc_mult;
        let b_i32 = b_cnt as i32;

        // 1. Token (or Visual) embeddings -> repeat into 3 wide residual streams [B, 3, dim]
        let t_tr0 = Instant::now();
        self.fetch_tok_embeds_mm(tokens, mm)?;
        self.cuda.h2d_async(self.scratch.cur.ptr, self.scratch.h_emb.ptr, b_cnt * dim * 4, stream)?;
        self.kernels.q4_hc_init(&self.cuda, self.scratch.cur.ptr, self.scratch.streams.ptr, dim as i32, hc as i32, b_i32, stream)?;
        if is_decode {
            stats.t_gpu_trunk_s += dur_s(t_tr0.elapsed());
        }

        // 2. Trunk layers blk.0..39
        let d_q = (self.cfg.ssm_n_group * self.cfg.ssm_d_state) as i32;
        let d_k = (self.cfg.ssm_householder_count * self.cfg.ssm_n_group * self.cfg.ssm_d_state) as i32;
        let d_v = (self.cfg.ssm_householder_count * self.cfg.ssm_d_inner) as i32;

        for il in 0..self.cfg.n_layers {
            let t_tr = Instant::now();
            // 2A. Read mixer input `cur` AND (if LatentMoe) pre-mixer `shortcut` from `streams`!
            self.kernels.nc_hc_read_rms_q8_1(
                &self.cuda, self.scratch.streams.ptr,
                self.layers[il].hc_attn.read.ptr, self.layers[il].attn_norm.ptr,
                self.scratch.cur.ptr, self.scratch.cur_q8.ptr,
                dim as i32, hc as i32, self.cfg.rms_eps, b_i32, stream,
            )?;
            if let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn {
                if let (Some(hc_moe_r), Some(pre_norm)) = (&moe.hc_moe_read, &moe.pre_exp_norm) {
                    self.kernels.nc_hc_read_rms_q8_1(
                        &self.cuda, self.scratch.streams.ptr,
                        hc_moe_r.ptr, pre_norm.ptr,
                        self.scratch.shortcut.ptr, self.scratch.shortcut_q8.ptr,
                        dim as i32, hc as i32, self.cfg.rms_eps, b_i32, stream,
                    )?;
                }
            }

            // 2B. Token Mixer: GDP or NoPE MQA+DSA
            match &self.layers[il].mixer {
                NemoMixer::Gdp {
                    gdp_idx, wq, wk, wv, wo, wg, conv1d, ssm_alpha, ssm_beta, ssm_a, ssm_dt_b, ssm_norm,
                } => {
                    let st = &self.gdp_states[*gdp_idx];
                    self.kernels.gemv(&self.cuda, wq.ty, wq.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_q.ptr, 0, d_q, dim as i32, b_i32, false, stream)?;
                    self.kernels.gemv(&self.cuda, wk.ty, wk.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_k.ptr, 0, d_k, dim as i32, b_i32, false, stream)?;
                    self.kernels.gemv(&self.cuda, wv.ty, wv.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_v.ptr, 0, d_v, dim as i32, b_i32, false, stream)?;
                    self.kernels.gemv(&self.cuda, wg.ty, wg.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_gate.ptr, 0, self.cfg.ssm_d_inner as i32, dim as i32, b_i32, false, stream)?;
                    self.kernels.gemv(&self.cuda, ssm_alpha.ty, ssm_alpha.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_alpha.ptr, 0, self.cfg.ssm_n_group as i32, dim as i32, b_i32, false, stream)?;
                    self.kernels.gemv(&self.cuda, ssm_beta.ty, ssm_beta.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_beta.ptr, 0, (self.cfg.ssm_householder_count * self.cfg.ssm_n_group) as i32, dim as i32, b_i32, false, stream)?;

                    self.kernels.nc_gdp_conv1d_silu(
                        &self.cuda, self.scratch.gdp_q.ptr, self.scratch.gdp_k.ptr, self.scratch.gdp_v.ptr,
                        conv1d.ptr, st.conv.ptr, st.conv_pend.ptr, self.scratch.conv_out.ptr,
                        d_q, d_k, d_v, b_i32, commit, stream,
                    )?;
                    self.kernels.nc_gdp_step(
                        &self.cuda, self.scratch.conv_out.ptr, self.scratch.gdp_alpha.ptr, self.scratch.gdp_beta.ptr,
                        ssm_dt_b.ptr, ssm_a.ptr, st.s_state.ptr,
                        st.pend_k.ptr, st.pend_v.ptr, st.pend_gb.ptr, self.scratch.gdp_out.ptr,
                        self.cfg.ssm_n_group as i32, self.cfg.ssm_householder_count as i32, b_i32,
                        self.cfg.ssm_decay_min, commit, stream,
                    )?;
                    let wo_q8 = if wo.ty.uses_q8_1_gpu() { self.scratch.gdp_out_q8.ptr } else { 0 };
                    self.kernels.nc_gdp_gate_norm_q8_1(
                        &self.cuda, self.scratch.gdp_out.ptr, self.scratch.gdp_gate.ptr, ssm_norm.ptr,
                        self.scratch.gdp_out.ptr, wo_q8, self.cfg.ssm_n_group as i32, self.cfg.rms_eps, b_i32, stream,
                    )?;
                    self.kernels.gemv(
                        &self.cuda, wo.ty, wo.buf.ptr, self.scratch.gdp_out.ptr, wo_q8,
                        self.scratch.blk_out.ptr, 0, dim as i32, self.cfg.ssm_d_inner as i32, b_i32, false, stream,
                    )?;
                }
                NemoMixer::DsaMqa { .. } => {
                    self.run_dsa_mqa_layer(il, b_cnt, start_pos)?;
                }
            }

            // 2C. Write mixer update back into 3-stream wide residual
            self.kernels.nc_hc_write(
                &self.cuda, self.scratch.streams.ptr,
                self.layers[il].hc_attn.mix.ptr, self.layers[il].hc_attn.write.ptr,
                self.scratch.blk_out.ptr, dim as i32, hc as i32, b_i32, stream,
            )?;
            if is_decode {
                stats.t_gpu_trunk_s += dur_s(t_tr.elapsed());
            }

            // 2D. Optional FFN (None, Dense, or Latent Shortcut MoE)
            let is_latent_moe = matches!(self.layers[il].ffn, NemoFfn::LatentMoe(_));
            if is_latent_moe {
                let t_r = Instant::now();
                {
                    let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
                    let hc_ffn = moe.hc_ffn.as_ref().unwrap();
                    self.kernels.nc_hc_read_rms_q8_1(
                        &self.cuda, self.scratch.streams.ptr,
                        hc_ffn.read.ptr, moe.ffn_norm.ptr,
                        self.scratch.cur.ptr, self.scratch.cur_q8.ptr,
                        dim as i32, hc as i32, self.cfg.rms_eps, b_i32, stream,
                    )?;
                }
                if is_decode {
                    stats.t_gpu_trunk_s += dur_s(t_r.elapsed());
                }
                self.execute_trunk_latent_moe(il, b_cnt, is_decode, stats)?;
                let t_w = Instant::now();
                {
                    let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
                    let hc_ffn = moe.hc_ffn.as_ref().unwrap();
                    self.kernels.nc_hc_write(
                        &self.cuda, self.scratch.streams.ptr,
                        hc_ffn.mix.ptr, hc_ffn.write.ptr,
                        self.scratch.blk_out.ptr, dim as i32, hc as i32, b_i32, stream,
                    )?;
                }
                if is_decode {
                    stats.t_gpu_trunk_s += dur_s(t_w.elapsed());
                }
            } else if let NemoFfn::Dense { ref ffn_norm, ref hc_ffn, ref up, ref down, ffn_dim } = self.layers[il].ffn {
                let t_ffn = Instant::now();
                self.kernels.nc_hc_read_rms_q8_1(
                    &self.cuda, self.scratch.streams.ptr,
                    hc_ffn.read.ptr, ffn_norm.ptr,
                    self.scratch.cur.ptr, self.scratch.cur_q8.ptr,
                    dim as i32, hc as i32, self.cfg.rms_eps, b_i32, stream,
                )?;
                self.kernels.gemv(
                    &self.cuda, up.ty, up.buf.ptr,
                    self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.ffn_mid.ptr,
                    0, ffn_dim as i32, dim as i32, b_i32, false, stream,
                )?;
                let dn_q8 = if down.ty.uses_q8_1_gpu() { self.scratch.ffn_mid_q8.ptr } else { 0 };
                self.kernels.nc_clamped_relu2_q8_1(
                    &self.cuda, self.scratch.ffn_mid.ptr, self.scratch.ffn_mid.ptr, dn_q8,
                    ffn_dim as i32, self.cfg.relu_clamp, b_i32, stream,
                )?;
                self.kernels.gemv(
                    &self.cuda, down.ty, down.buf.ptr,
                    self.scratch.ffn_mid.ptr, dn_q8, self.scratch.blk_out.ptr,
                    0, dim as i32, ffn_dim as i32, b_i32, false, stream,
                )?;
                self.kernels.nc_hc_write(
                    &self.cuda, self.scratch.streams.ptr,
                    hc_ffn.mix.ptr, hc_ffn.write.ptr,
                    self.scratch.blk_out.ptr, dim as i32, hc as i32, b_i32, stream,
                )?;
                if is_decode {
                    stats.t_gpu_trunk_s += dur_s(t_ffn.elapsed());
                }
            }
        }

        // 3. Final readout `x = read(hc_head_read, output_norm)` -> save to `h_nextn` + compute logits!
        let t_head = Instant::now();
        if commit {
            self.kv_pos = start_pos + b_cnt;
            self.tok_history.extend_from_slice(tokens);
        }
        if is_decode {
            stats.vram_bytes_read += self.trunk_vram_bytes_per_tok;
            let kv_read = ((start_pos + b_cnt).min(self.cfg.indexer_top_k) * self.cfg.head_dim * 4 * self.attn_k_caches.len()) as u64;
            let gdp_read = (self.gdp_states.len() * self.cfg.ssm_n_group * self.cfg.ssm_v_head_dim * self.cfg.ssm_d_state * 4 * 2) as u64;
            stats.vram_bytes_read += kv_read + gdp_read;
        }

        let head_q8 = if self.lm_head.ty.uses_q8_1_gpu() { self.scratch.cur_q8.ptr } else { 0 };
        if compute_logits || self.mtp.is_some() {
            self.kernels.nc_hc_read_rms_q8_1(
                &self.cuda, self.scratch.streams.ptr,
                self.hc_head_read.ptr, self.output_norm.ptr,
                self.scratch.h_nextn.ptr, head_q8,
                dim as i32, hc as i32, self.cfg.rms_eps, b_i32, stream,
            )?;
        }

        if !compute_logits {
            self.cuda.sync_stream(stream)?;
            return Ok((None, 0));
        }

        let n_logit_rows = if !is_decode && b_cnt > 1 { 1 } else { b_cnt };
        let head_f32_ptr = if !is_decode && b_cnt > 1 {
            self.scratch.h_nextn.ptr + ((b_cnt - 1) * dim * 4) as u64
        } else {
            self.scratch.h_nextn.ptr
        };
        let head_q8_ptr = if head_q8 != 0 && !is_decode && b_cnt > 1 {
            head_q8 + ((b_cnt - 1) * (dim / 32) * 40) as u64
        } else {
            head_q8
        };

        self.kernels.gemv(
            &self.cuda, self.lm_head.ty, self.lm_head.buf.ptr,
            head_f32_ptr, head_q8_ptr, self.scratch.logits.ptr,
            0, self.cfg.vocab_size as i32, dim as i32, n_logit_rows as i32, false, stream,
        )?;

        if greedy_gpu_only {
            self.kernels.argmax(&self.cuda, self.scratch.logits.ptr, self.scratch.argmax_out.ptr, self.cfg.vocab_size as i32, n_logit_rows as i32, stream)?;
            self.cuda.d2h_async(self.scratch.h_argmax.ptr, self.scratch.argmax_out.ptr, n_logit_rows * 4, stream)?;
            self.cuda.sync_stream(stream)?;
            if is_decode {
                stats.t_gpu_trunk_s += dur_s(t_head.elapsed());
                stats.pcie_bytes_xfer += (n_logit_rows * 4) as u64;
            }
            let tok = unsafe { *(self.scratch.h_argmax.ptr as *const i32) } as u32;
            return Ok((Some(tok), n_logit_rows));
        }

        let logit_bytes = n_logit_rows * self.cfg.vocab_size * 4;
        self.cuda.d2h_async(self.scratch.h_logits.ptr, self.scratch.logits.ptr, logit_bytes, stream)?;
        self.cuda.sync_stream(stream)?;
        if is_decode {
            stats.t_gpu_trunk_s += dur_s(t_head.elapsed());
            stats.pcie_bytes_xfer += logit_bytes as u64;
        }
        Ok((None, n_logit_rows))
    }

    /// Execute one MXFP4 expert `(up_ptr, down_ptr)` on GPU for ALL `routes: &[(u32, f32)]`
    /// in the current macro-window, tiling `routes` in chunks of `ll.max_m_chunk` (512).
    #[allow(clippy::too_many_arguments)]
    fn run_mxfp4_expert_gpu(
        &self,
        ll: &LongPrefillScratch,
        up_ptr: CuDevicePtr,
        down_ptr: CuDevicePtr,
        routes: &[(u32, f32)],
        effn: usize,
        latent: usize,
        buf_slot: usize,
    ) -> Result<(), String> {
        if routes.is_empty() {
            return Ok(());
        }
        let stream = self.cuda.compute_stream;
        let effn_i32 = effn as i32;
        let latent_i32 = latent as i32;
        for (ci, chunk) in routes.chunks(ll.max_m_chunk).enumerate() {
            if ci > 0 {
                self.cuda.sync_stream(stream)?;
            }
            let m = chunk.len();
            let h_ti = unsafe { std::slice::from_raw_parts_mut(ll.h_tok_idx[buf_slot].ptr as *mut i32, m) };
            let h_w = unsafe { std::slice::from_raw_parts_mut(ll.h_weights[buf_slot].ptr as *mut f32, m) };
            for (j, &(ti, w)) in chunk.iter().enumerate() {
                h_ti[j] = ti as i32;
                h_w[j] = w;
            }
            self.cuda.h2d_async(ll.tok_idx[buf_slot].ptr, ll.h_tok_idx[buf_slot].ptr, m * 4, stream)?;
            self.cuda.h2d_async(ll.weights[buf_slot].ptr, ll.h_weights[buf_slot].ptr, m * 4, stream)?;
            self.kernels.nc_expert_gemm_up_act_mxfp4(
                &self.cuda, up_ptr, ll.latent_in.ptr, ll.tok_idx[buf_slot].ptr,
                ll.moe_mid.ptr, effn_i32, latent_i32, m as i32, self.cfg.relu_clamp, stream,
            )?;
            self.kernels.nc_expert_gemm_down_scatter_mxfp4(
                &self.cuda, down_ptr, ll.moe_mid.ptr, ll.tok_idx[buf_slot].ptr,
                ll.weights[buf_slot].ptr, ll.latent_acc.ptr, latent_i32, effn_i32, m as i32, stream,
            )?;
        }
        Ok(())
    }

    /// Run a single GDP or DSA-MQA mixer layer for micro-batch `b_cnt` at `start_pos` with `commit = true`.
    fn run_mixer_commit(
        &self,
        il: usize,
        b_cnt: usize,
        start_pos: usize,
    ) -> Result<(), String> {
        let stream = self.cuda.compute_stream;
        let dim = self.cfg.dim as i32;
        let b_i32 = b_cnt as i32;
        let d_q = (self.cfg.ssm_n_group * self.cfg.ssm_d_state) as i32;
        let d_k = (self.cfg.ssm_householder_count * self.cfg.ssm_n_group * self.cfg.ssm_d_state) as i32;
        let d_v = (self.cfg.ssm_householder_count * self.cfg.ssm_d_inner) as i32;

        match &self.layers[il].mixer {
            NemoMixer::Gdp {
                gdp_idx, wq, wk, wv, wo, wg, conv1d, ssm_alpha, ssm_beta, ssm_a, ssm_dt_b, ssm_norm,
            } => {
                let st = &self.gdp_states[*gdp_idx];
                self.kernels.gemv(&self.cuda, wq.ty, wq.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_q.ptr, 0, d_q, dim, b_i32, false, stream)?;
                self.kernels.gemv(&self.cuda, wk.ty, wk.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_k.ptr, 0, d_k, dim, b_i32, false, stream)?;
                self.kernels.gemv(&self.cuda, wv.ty, wv.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_v.ptr, 0, d_v, dim, b_i32, false, stream)?;
                self.kernels.gemv(&self.cuda, wg.ty, wg.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_gate.ptr, 0, self.cfg.ssm_d_inner as i32, dim, b_i32, false, stream)?;
                self.kernels.gemv(&self.cuda, ssm_alpha.ty, ssm_alpha.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_alpha.ptr, 0, self.cfg.ssm_n_group as i32, dim, b_i32, false, stream)?;
                self.kernels.gemv(&self.cuda, ssm_beta.ty, ssm_beta.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_beta.ptr, 0, (self.cfg.ssm_householder_count * self.cfg.ssm_n_group) as i32, dim, b_i32, false, stream)?;

                self.kernels.nc_gdp_conv1d_silu(
                    &self.cuda, self.scratch.gdp_q.ptr, self.scratch.gdp_k.ptr, self.scratch.gdp_v.ptr,
                    conv1d.ptr, st.conv.ptr, st.conv_pend.ptr, self.scratch.conv_out.ptr,
                    d_q, d_k, d_v, b_i32, true, stream,
                )?;
                self.kernels.nc_gdp_step(
                    &self.cuda, self.scratch.conv_out.ptr, self.scratch.gdp_alpha.ptr, self.scratch.gdp_beta.ptr,
                    ssm_dt_b.ptr, ssm_a.ptr, st.s_state.ptr,
                    st.pend_k.ptr, st.pend_v.ptr, st.pend_gb.ptr, self.scratch.gdp_out.ptr,
                    self.cfg.ssm_n_group as i32, self.cfg.ssm_householder_count as i32, b_i32,
                    self.cfg.ssm_decay_min, true, stream,
                )?;
                let wo_q8 = if wo.ty.uses_q8_1_gpu() { self.scratch.gdp_out_q8.ptr } else { 0 };
                self.kernels.nc_gdp_gate_norm_q8_1(
                    &self.cuda, self.scratch.gdp_out.ptr, self.scratch.gdp_gate.ptr, ssm_norm.ptr,
                    self.scratch.gdp_out.ptr, wo_q8, self.cfg.ssm_n_group as i32, self.cfg.rms_eps, b_i32, stream,
                )?;
                self.kernels.gemv(
                    &self.cuda, wo.ty, wo.buf.ptr, self.scratch.gdp_out.ptr, wo_q8,
                    self.scratch.blk_out.ptr, 0, dim, self.cfg.ssm_d_inner as i32, b_i32, false, stream,
                )?;
            }
            NemoMixer::DsaMqa { .. } => {
                self.run_dsa_mqa_layer(il, b_cnt, start_pos)?;
            }
        }
        Ok(())
    }

    /// Layer-by-Layer GPU-Streamed Long-Prompt Prefill!
    ///
    /// Flips the prefill loop to `layer-outer, micro-batch-inner` over a macro-window of up to
    /// `12,288` tokens (`ll.max_win`). Every cold SSD expert is read **ONCE** per macro-window
    /// instead of once per micro-batch, and computed on the GPU via 8-token tiled MXFP4 GEMM
    /// overlapped behind async NVMe Direct I/O!
    ///
    /// Returns `Ok((gpu_argmax_if_last_and_greedy, aborted))`.
    #[allow(clippy::too_many_arguments)]
    fn forward_long_prefill<P>(
        &mut self,
        tokens: &[u32],
        mm: Option<(&MultimodalPrompt, usize)>,
        win_base: usize,
        total_delta: usize,
        reused: usize,
        greedy_gpu_only: bool,
        compute_logits: bool,
        use_mtp: bool,
        on_prefill: &mut P,
    ) -> Result<(Option<u32>, bool), String>
    where
        P: FnMut(usize, usize, usize) -> bool,
    {
        self.release_borrowed_prefill();
        let ll = self.ll_scratch.take().ok_or_else(|| "LongPrefillScratch not allocated".to_string())?;
        let res = self.forward_long_prefill_inner(
            &ll, tokens, mm, win_base, total_delta, reused, greedy_gpu_only, compute_logits, use_mtp, on_prefill,
        );
        self.ll_scratch = Some(ll);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_long_prefill_inner<P>(
        &mut self,
        ll: &LongPrefillScratch,
        tokens: &[u32],
        mm: Option<(&MultimodalPrompt, usize)>,
        win_base: usize,
        total_delta: usize,
        reused: usize,
        greedy_gpu_only: bool,
        compute_logits: bool,
        use_mtp: bool,
        on_prefill: &mut P,
    ) -> Result<(Option<u32>, bool), String>
    where
        P: FnMut(usize, usize, usize) -> bool,
    {
        let win_len = tokens.len();
        if win_len == 0 || win_len > ll.max_win {
            return Err(format!("Long prefill window {win_len} out of range 1..={}", ll.max_win));
        }
        let start_pos = self.kv_pos;
        if start_pos + win_len > self.max_seq {
            return Err(format!("NemoChonk context overflow: {} + {} > {}", start_pos, win_len, self.max_seq));
        }

        let stream = self.cuda.compute_stream;
        let dim = self.cfg.dim;
        let hc = self.cfg.hc_mult;
        let stride_s = hc * dim;
        let latent = self.cfg.moe_latent_dim;
        let n_exp = self.cfg.n_experts;
        let top_k = self.cfg.n_experts_used;
        let mb = self.scratch.max_batch;

        // 1. Initialize wide residual streams [win_len, HC=3, D=3072] on host from token/visual embeddings
        let mut streams_host: Vec<f32> = vec![0.0f32; win_len * stride_s];
        let mut off = 0usize;
        while off < win_len {
            let b = (win_len - off).min(mb);
            self.fetch_tok_embeds_mm(&tokens[off..off + b], mm.map(|(p, base)| (p, base + off)))?;
            let h_emb = self.scratch.h_emb.as_f32_slice();
            for bi in 0..b {
                let src = &h_emb[bi * dim..(bi + 1) * dim];
                let dst_tok = &mut streams_host[(off + bi) * stride_s..(off + bi + 1) * stride_s];
                for s in 0..hc {
                    dst_tok[s * dim..(s + 1) * dim].copy_from_slice(src);
                }
            }
            off += b;
        }

        let mut last_gpu_poke = Instant::now();

        // 2. Layer-by-Layer Forward across all 40 trunk layers!
        for il in 0..self.cfg.n_layers {
            self.vram_exp_cache.begin_step(&self.cuda)?;
            if matches!(self.pending_demote, Some((_, ek, _)) if ek.layer as usize == il) {
                self.flush_pending_demote()?;
            }

            let is_latent_moe = matches!(self.layers[il].ffn, NemoFfn::LatentMoe(_));
            if !is_latent_moe {
                // Dense or Mixer-only layer (no MoE / no SSD)
                let mut m_off = 0usize;
                while m_off < win_len {
                    let b = (win_len - m_off).min(mb);
                    let b_i32 = b as i32;
                    let n_floats = b * stride_s;
                    let stage_slice = unsafe {
                        std::slice::from_raw_parts_mut(ll.h_streams_stage.ptr as *mut f32, n_floats)
                    };
                    stage_slice.copy_from_slice(&streams_host[m_off * stride_s..m_off * stride_s + n_floats]);
                    self.cuda.h2d_async(self.scratch.streams.ptr, ll.h_streams_stage.ptr, n_floats * 4, stream)?;

                    self.kernels.nc_hc_read_rms_q8_1(
                        &self.cuda, self.scratch.streams.ptr,
                        self.layers[il].hc_attn.read.ptr, self.layers[il].attn_norm.ptr,
                        self.scratch.cur.ptr, self.scratch.cur_q8.ptr,
                        dim as i32, hc as i32, self.cfg.rms_eps, b_i32, stream,
                    )?;
                    self.run_mixer_commit(il, b, start_pos + m_off)?;
                    self.kernels.nc_hc_write(
                        &self.cuda, self.scratch.streams.ptr,
                        self.layers[il].hc_attn.mix.ptr, self.layers[il].hc_attn.write.ptr,
                        self.scratch.blk_out.ptr, dim as i32, hc as i32, b_i32, stream,
                    )?;

                    if let NemoFfn::Dense { ref ffn_norm, ref hc_ffn, ref up, ref down, ffn_dim } = self.layers[il].ffn {
                        self.kernels.nc_hc_read_rms_q8_1(
                            &self.cuda, self.scratch.streams.ptr,
                            hc_ffn.read.ptr, ffn_norm.ptr,
                            self.scratch.cur.ptr, self.scratch.cur_q8.ptr,
                            dim as i32, hc as i32, self.cfg.rms_eps, b_i32, stream,
                        )?;
                        self.kernels.gemv(
                            &self.cuda, up.ty, up.buf.ptr,
                            self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.ffn_mid.ptr,
                            0, ffn_dim as i32, dim as i32, b_i32, false, stream,
                        )?;
                        let dn_q8 = if down.ty.uses_q8_1_gpu() { self.scratch.ffn_mid_q8.ptr } else { 0 };
                        self.kernels.nc_clamped_relu2_q8_1(
                            &self.cuda, self.scratch.ffn_mid.ptr, self.scratch.ffn_mid.ptr, dn_q8,
                            ffn_dim as i32, self.cfg.relu_clamp, b_i32, stream,
                        )?;
                        self.kernels.gemv(
                            &self.cuda, down.ty, down.buf.ptr,
                            self.scratch.ffn_mid.ptr, dn_q8, self.scratch.blk_out.ptr,
                            0, dim as i32, ffn_dim as i32, b_i32, false, stream,
                        )?;
                        self.kernels.nc_hc_write(
                            &self.cuda, self.scratch.streams.ptr,
                            hc_ffn.mix.ptr, hc_ffn.write.ptr,
                            self.scratch.blk_out.ptr, dim as i32, hc as i32, b_i32, stream,
                        )?;
                    }

                    self.cuda.d2h_async(ll.h_streams_stage.ptr, self.scratch.streams.ptr, n_floats * 4, stream)?;
                    self.cuda.sync_stream(stream)?;
                    let out_slice = unsafe {
                        std::slice::from_raw_parts(ll.h_streams_stage.ptr as *const f32, n_floats)
                    };
                    streams_host[m_off * stride_s..m_off * stride_s + n_floats].copy_from_slice(out_slice);
                    m_off += b;
                }
            } else {
                // Latent Shortcut MoE Layer: Pass A (Mixer + Router + LatentDown) -> Pass B (GPU-Streamed MoE) -> Pass C (SharedExp + LatentUp + HCWrite)
                let do_prof = (il == 5 || il == 20) && std::env::var("FERROUS_LL_PROFILE").is_ok();
                let t_pa = Instant::now();
                let mut routes_by_exp: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n_exp];

                // --- Pass A: micro-batch over `win_len` ---
                let mut m_off = 0usize;
                while m_off < win_len {
                    let b = (win_len - m_off).min(mb);
                    let b_i32 = b as i32;
                    let n_floats = b * stride_s;
                    let stage_slice = unsafe {
                        std::slice::from_raw_parts_mut(ll.h_streams_stage.ptr as *mut f32, n_floats)
                    };
                    stage_slice.copy_from_slice(&streams_host[m_off * stride_s..m_off * stride_s + n_floats]);
                    self.cuda.h2d_async(self.scratch.streams.ptr, ll.h_streams_stage.ptr, n_floats * 4, stream)?;

                    self.kernels.nc_hc_read_rms_q8_1(
                        &self.cuda, self.scratch.streams.ptr,
                        self.layers[il].hc_attn.read.ptr, self.layers[il].attn_norm.ptr,
                        self.scratch.cur.ptr, self.scratch.cur_q8.ptr,
                        dim as i32, hc as i32, self.cfg.rms_eps, b_i32, stream,
                    )?;
                    if let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn {
                        if let (Some(hc_moe_r), Some(pre_norm)) = (&moe.hc_moe_read, &moe.pre_exp_norm) {
                            self.kernels.nc_hc_read_rms_q8_1(
                                &self.cuda, self.scratch.streams.ptr,
                                hc_moe_r.ptr, pre_norm.ptr,
                                self.scratch.shortcut.ptr, self.scratch.shortcut_q8.ptr,
                                dim as i32, hc as i32, self.cfg.rms_eps, b_i32, stream,
                            )?;
                        }
                        self.kernels.gemv(
                            &self.cuda, moe.router.ty, moe.router.buf.ptr,
                            self.scratch.shortcut.ptr, self.scratch.shortcut_q8.ptr, self.scratch.router.ptr,
                            0, n_exp as i32, dim as i32, b_i32, false, stream,
                        )?;
                        let lat_dst = ll.latent_in.ptr + (m_off * latent * 4) as u64;
                        self.kernels.gemv(
                            &self.cuda, moe.latent_down.ty, moe.latent_down.buf.ptr,
                            self.scratch.shortcut.ptr, self.scratch.shortcut_q8.ptr, lat_dst,
                            0, latent as i32, dim as i32, b_i32, false, stream,
                        )?;
                        self.cuda.d2h_async(self.scratch.h_router.ptr, self.scratch.router.ptr, b * n_exp * 4, stream)?;
                    }

                    self.run_mixer_commit(il, b, start_pos + m_off)?;
                    self.kernels.nc_hc_write(
                        &self.cuda, self.scratch.streams.ptr,
                        self.layers[il].hc_attn.mix.ptr, self.layers[il].hc_attn.write.ptr,
                        self.scratch.blk_out.ptr, dim as i32, hc as i32, b_i32, stream,
                    )?;
                    self.cuda.d2h_async(ll.h_streams_stage.ptr, self.scratch.streams.ptr, n_floats * 4, stream)?;
                    self.cuda.sync_stream(stream)?;

                    let out_slice = unsafe {
                        std::slice::from_raw_parts(ll.h_streams_stage.ptr as *const f32, n_floats)
                    };
                    streams_host[m_off * stride_s..m_off * stride_s + n_floats].copy_from_slice(out_slice);

                    let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
                    let batch_routes = route_nemochonk_topk(
                        self.scratch.h_router.as_f32_slice(),
                        &moe.exp_probs_b_cpu,
                        n_exp,
                        top_k,
                        b,
                        self.cfg.router_bias_on_logits,
                        self.cfg.expert_weights_norm,
                        self.cfg.expert_weights_scale,
                    );
                    for (eid, rts) in batch_routes {
                        let bucket = &mut routes_by_exp[eid];
                        for (bi, w) in rts {
                            bucket.push(((m_off + bi) as u32, w));
                        }
                    }
                    m_off += b;
                }

                // --- Pass B: Stream EVERY active expert ONCE for all `win_len` tokens on GPU! ---
                let dt_pa = dur_s(t_pa.elapsed());
                let t_pb = Instant::now();
                let mut dt_nvme_wait = 0.0f64;
                let mut dt_gpu_moe = 0.0f64;
                let effn = {
                    let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
                    moe.exp_ffn_dim
                };
                self.kernels.vec_zero(&self.cuda, ll.latent_acc.ptr, (win_len * latent) as i32, stream)?;

                let mut vram_hits: Vec<(usize, VramExpertPtrs, Vec<(u32, f32)>)> = Vec::new();
                let mut ram_hits: Vec<(usize, usize, Vec<(u32, f32)>)> = Vec::new();
                let mut nvme_misses: Vec<(usize, Vec<(u32, f32)>)> = Vec::new();
                let mut protected_ram_slots: Vec<usize> = Vec::new();
                let mut promo_candidates: Vec<(usize, usize)> = Vec::new();

                for (eid, routes) in routes_by_exp.into_iter().enumerate() {
                    if routes.is_empty() {
                        continue;
                    }
                    let key = ExpertKey { layer: il as u16, expert: eid as u16 };
                    for _ in 0..routes.len() {
                        self.vram_exp_cache.record_hit(key);
                    }
                    if let Some(ptrs) = self.vram_exp_cache.get(key) {
                        vram_hits.push((eid, ptrs, routes));
                    } else if let Some(slot) = self.ram_exp_cache.touch(key) {
                        promo_candidates.push((eid, routes.len()));
                        protected_ram_slots.push(slot);
                        ram_hits.push((eid, slot, routes));
                    } else {
                        promo_candidates.push((eid, routes.len()));
                        nvme_misses.push((eid, routes));
                    }
                }

                let max_exp_per_wave = 16usize;
                let alloc_and_submit_wave = |e0: usize, e1: usize,
                                             prot: &[usize],
                                             hit_counts: &[u32],
                                             nvme: &mut MultiShardNvmeReader,
                                             ram: &mut RamExpertCache,
                                             locs: &[NemoExpertDiskLoc],
                                             misses: &[(usize, Vec<(u32, f32)>)],
                                             il_u16: u16,
                                             n_exp: usize| -> Result<Vec<usize>, String> {
                    let mut wave_prot: Vec<usize> = Vec::with_capacity(prot.len() + (e1 - e0));
                    wave_prot.extend_from_slice(prot);
                    let mut slots = Vec::with_capacity(e1 - e0);
                    let mut reqs: Vec<ShardDirectReadRaw> = Vec::with_capacity((e1 - e0) * 2);
                    for k in e0..e1 {
                        let eid = misses[k].0;
                        let key = ExpertKey { layer: il_u16, expert: eid as u16 };
                        let slot = ram.alloc_slot_lfu(key, &wave_prot, hit_counts, n_exp);
                        wave_prot.push(slot);
                        slots.push(slot);
                        let loc = locs[eid];
                        let (_, _, up, uc, dp, dc) = ram.slot_direct_raw_ptrs(slot);
                        reqs.push(ShardDirectReadRaw {
                            shard_idx: loc.up_shard,
                            req: DirectReadRaw { file_offset: loc.up_off, raw_dst: up, raw_cap: uc, exact_len: loc.up_bytes },
                        });
                        reqs.push(ShardDirectReadRaw {
                            shard_idx: loc.down_shard,
                            req: DirectReadRaw { file_offset: loc.down_off, raw_dst: dp, raw_cap: dc, exact_len: loc.down_bytes },
                        });
                    }
                    let skips = nvme.submit_direct_wave(&reqs)?;
                    for (i, &slot) in slots.iter().enumerate() {
                        ram.set_head_skips(slot, [0, skips[i * 2], skips[i * 2 + 1]]);
                    }
                    Ok(slots)
                };

                // 1. Kick off NVMe Wave 0 immediately BEFORE running VRAM + RAM hits!
                let mut cur_e0 = 0usize;
                let mut cur_e1 = max_exp_per_wave.min(nvme_misses.len());
                let mut cur_slots = if !nvme_misses.is_empty() {
                    let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
                    alloc_and_submit_wave(
                        cur_e0, cur_e1, &protected_ram_slots, &self.vram_exp_cache.hit_counts,
                        &mut self.nvme_reader, &mut self.ram_exp_cache,
                        &moe.expert_locs, &nvme_misses, il as u16, n_exp,
                    )?
                } else {
                    Vec::new()
                };

                // 2. Run all Tier-0 VRAM hits directly on GPU (0 PCIe copies, 0 SSD!)
                let mut launch_idx = 0usize;
                for &(_, ptrs, ref routes) in &vram_hits {
                    let buf_slot = launch_idx & 1;
                    if buf_slot == 0 && launch_idx > 0 {
                        self.cuda.sync_stream(stream)?;
                    }
                    self.run_mxfp4_expert_gpu(ll, ptrs.up, ptrs.down, routes, effn, latent, buf_slot)?;
                    launch_idx += 1;
                }

                // 3. Stream & run all Tier-1 RAM hits on GPU via double-buffered pinned DMA!
                for &(eid, slot, ref routes) in &ram_hits {
                    let buf_slot = launch_idx & 1;
                    if buf_slot == 0 && launch_idx > 0 {
                        self.cuda.sync_stream(stream)?;
                    }
                    let loc = {
                        let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
                        moe.expert_locs[eid]
                    };
                    let (_, ub, db) = self.ram_exp_cache.slot_slices_sized(slot, 0, loc.up_bytes, loc.down_bytes);
                    unsafe {
                        std::ptr::copy_nonoverlapping(ub.as_ptr(), ll.h_exp_up[buf_slot].ptr, loc.up_bytes);
                        std::ptr::copy_nonoverlapping(db.as_ptr(), ll.h_exp_down[buf_slot].ptr, loc.down_bytes);
                    }
                    self.cuda.h2d_async(ll.exp_up[buf_slot].ptr, ll.h_exp_up[buf_slot].ptr, loc.up_bytes, stream)?;
                    self.cuda.h2d_async(ll.exp_down[buf_slot].ptr, ll.h_exp_down[buf_slot].ptr, loc.down_bytes, stream)?;
                    self.run_mxfp4_expert_gpu(ll, ll.exp_up[buf_slot].ptr, ll.exp_down[buf_slot].ptr, routes, effn, latent, buf_slot)?;
                    launch_idx += 1;
                }

                // 4. Stream Tier-2 NVMe waves (16 experts/wave) -> PCIe DMA -> RTX GPU GEMM overlapped behind next NVMe wave!
                if !nvme_misses.is_empty() {
                    loop {
                        let tw = Instant::now();
                        let _io_b = self.nvme_reader.finish_direct_wave()?;
                        dt_nvme_wait += dur_s(tw.elapsed());
                        let next_e0 = cur_e1;
                        let next_e1 = (cur_e1 + max_exp_per_wave).min(nvme_misses.len());
                        let has_next_wave = next_e0 < next_e1;
                        let next_slots = if has_next_wave {
                            let ts = Instant::now();
                            let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
                            let s = alloc_and_submit_wave(
                                next_e0, next_e1, &cur_slots, &self.vram_exp_cache.hit_counts,
                                &mut self.nvme_reader, &mut self.ram_exp_cache,
                                &moe.expert_locs, &nvme_misses, il as u16, n_exp,
                            )?;
                            dt_nvme_wait += dur_s(ts.elapsed());
                            s
                        } else {
                            Vec::new()
                        };

                        let tg = Instant::now();
                        for (i, k) in (cur_e0..cur_e1).enumerate() {
                            let eid = nvme_misses[k].0;
                            let slot = cur_slots[i];
                            let routes = &nvme_misses[k].1;
                            let buf_slot = launch_idx & 1;
                            if buf_slot == 0 && launch_idx > 0 {
                                self.cuda.sync_stream(stream)?;
                            }
                            let loc = {
                                let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
                                moe.expert_locs[eid]
                            };
                            let (_, ub, db) = self.ram_exp_cache.slot_slices_sized(slot, 0, loc.up_bytes, loc.down_bytes);
                            unsafe {
                                std::ptr::copy_nonoverlapping(ub.as_ptr(), ll.h_exp_up[buf_slot].ptr, loc.up_bytes);
                                std::ptr::copy_nonoverlapping(db.as_ptr(), ll.h_exp_down[buf_slot].ptr, loc.down_bytes);
                            }
                            self.cuda.h2d_async(ll.exp_up[buf_slot].ptr, ll.h_exp_up[buf_slot].ptr, loc.up_bytes, stream)?;
                            self.cuda.h2d_async(ll.exp_down[buf_slot].ptr, ll.h_exp_down[buf_slot].ptr, loc.down_bytes, stream)?;
                            self.run_mxfp4_expert_gpu(ll, ll.exp_up[buf_slot].ptr, ll.exp_down[buf_slot].ptr, routes, effn, latent, buf_slot)?;
                            launch_idx += 1;
                        }
                        self.cuda.sync_stream(stream)?;
                        dt_gpu_moe += dur_s(tg.elapsed());

                        if !has_next_wave {
                            break;
                        }
                        self.poke_p0_if_needed(&mut last_gpu_poke)?;
                        cur_e0 = next_e0;
                        cur_e1 = next_e1;
                        cur_slots = next_slots;
                    }
                } else {
                    self.cuda.sync_stream(stream)?;
                }

                // 5. Promote top-4 hottest RAM experts into Tier-0 VRAM so decode starts warm!
                if !promo_candidates.is_empty() && self.vram_exp_cache.num_slots > 0 {
                    promo_candidates.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                    let max_promos = if self.vram_exp_cache.has_empty_slots() { 8 } else { 4 };
                    let mut promoted_cnt = 0usize;
                    for &(eid, _) in &promo_candidates {
                        if promoted_cnt >= max_promos {
                            break;
                        }
                        let key = ExpertKey { layer: il as u16, expert: eid as u16 };
                        let Some(slot) = self.ram_exp_cache.touch(key) else {
                            continue;
                        };
                        if self.pending_demote.is_some() && !self.vram_exp_cache.has_empty_slots() {
                            self.flush_pending_demote()?;
                        }
                        let loc = {
                            let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
                            moe.expert_locs[eid]
                        };
                        let (gb, ub, db) = self.ram_exp_cache.slot_slices_sized(slot, 0, loc.up_bytes, loc.down_bytes);
                        let (promoted, evicted) = self.vram_exp_cache.maybe_promote_or_swap(&self.cuda, key, gb, ub, db)?;
                        if promoted {
                            if let Some(ev_key) = evicted {
                                let ev_loc = {
                                    let NemoFfn::LatentMoe(ref moe) = self.layers[ev_key.layer as usize].ffn else { unreachable!() };
                                    moe.expert_locs[ev_key.expert as usize]
                                };
                                self.ram_exp_cache.reserve_for_demote(slot, key);
                                self.pending_demote = Some((slot, ev_key, ev_loc));
                            } else {
                                self.ram_exp_cache.remove(key);
                            }
                            promoted_cnt += 1;
                        }
                    }
                }

                // --- Pass C: Shared Expert + RMSNorm(ll.latent_acc) -> LatentUp -> HCWrite ---
                let dt_pb = dur_s(t_pb.elapsed());
                let t_pc = Instant::now();
                let mut m_off = 0usize;
                while m_off < win_len {
                    let b = (win_len - m_off).min(mb);
                    let b_i32 = b as i32;
                    let n_floats = b * stride_s;
                    let stage_slice = unsafe {
                        std::slice::from_raw_parts_mut(ll.h_streams_stage.ptr as *mut f32, n_floats)
                    };
                    stage_slice.copy_from_slice(&streams_host[m_off * stride_s..m_off * stride_s + n_floats]);
                    self.cuda.h2d_async(self.scratch.streams.ptr, ll.h_streams_stage.ptr, n_floats * 4, stream)?;

                    let NemoFfn::LatentMoe(ref moe) = self.layers[il].ffn else { unreachable!() };
                    let hc_ffn = moe.hc_ffn.as_ref().unwrap();
                    self.kernels.nc_hc_read_rms_q8_1(
                        &self.cuda, self.scratch.streams.ptr,
                        hc_ffn.read.ptr, moe.ffn_norm.ptr,
                        self.scratch.cur.ptr, self.scratch.cur_q8.ptr,
                        dim as i32, hc as i32, self.cfg.rms_eps, b_i32, stream,
                    )?;
                    self.kernels.gemv(
                        &self.cuda, moe.shexp_up.ty, moe.shexp_up.buf.ptr,
                        self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.ffn_mid.ptr,
                        0, moe.exp_ffn_dim as i32, dim as i32, b_i32, false, stream,
                    )?;
                    let sh_q8 = if moe.shexp_down.ty.uses_q8_1_gpu() { self.scratch.ffn_mid_q8.ptr } else { 0 };
                    self.kernels.nc_clamped_relu2_q8_1(
                        &self.cuda, self.scratch.ffn_mid.ptr, self.scratch.ffn_mid.ptr, sh_q8,
                        moe.exp_ffn_dim as i32, self.cfg.relu_clamp, b_i32, stream,
                    )?;
                    self.kernels.gemv(
                        &self.cuda, moe.shexp_down.ty, moe.shexp_down.buf.ptr,
                        self.scratch.ffn_mid.ptr, sh_q8, self.scratch.shexp_out.ptr,
                        0, dim as i32, moe.exp_ffn_dim as i32, b_i32, false, stream,
                    )?;

                    let lat_acc_slice = ll.latent_acc.ptr + (m_off * latent * 4) as u64;
                    let lu_q8 = if moe.latent_up.ty.uses_q8_1_gpu() { self.scratch.latent_norm_q8.ptr } else { 0 };
                    if lu_q8 != 0 {
                        self.kernels.rms_norm_and_q8_1(
                            &self.cuda, lat_acc_slice, moe.routed_norm.ptr,
                            self.scratch.latent_norm.ptr, lu_q8, latent as i32, self.cfg.rms_eps, b_i32, stream,
                        )?;
                    } else {
                        self.kernels.rms_norm(
                            &self.cuda, lat_acc_slice, moe.routed_norm.ptr,
                            self.scratch.latent_norm.ptr, latent as i32, self.cfg.rms_eps, b_i32, stream,
                        )?;
                    }
                    self.kernels.gemv(
                        &self.cuda, moe.latent_up.ty, moe.latent_up.buf.ptr,
                        self.scratch.latent_norm.ptr, lu_q8, self.scratch.blk_out.ptr,
                        0, dim as i32, latent as i32, b_i32, false, stream,
                    )?;
                    self.kernels.vec_add(&self.cuda, self.scratch.blk_out.ptr, self.scratch.shexp_out.ptr, (b * dim) as i32, stream)?;
                    self.kernels.nc_hc_write(
                        &self.cuda, self.scratch.streams.ptr,
                        hc_ffn.mix.ptr, hc_ffn.write.ptr,
                        self.scratch.blk_out.ptr, dim as i32, hc as i32, b_i32, stream,
                    )?;
                    self.cuda.d2h_async(ll.h_streams_stage.ptr, self.scratch.streams.ptr, n_floats * 4, stream)?;
                    self.cuda.sync_stream(stream)?;
                    let out_slice = unsafe {
                        std::slice::from_raw_parts(ll.h_streams_stage.ptr as *const f32, n_floats)
                    };
                    streams_host[m_off * stride_s..m_off * stride_s + n_floats].copy_from_slice(out_slice);
                    m_off += b;
                }
                if do_prof {
                    let dt_pc = dur_s(t_pc.elapsed());
                    eprintln!(
                        "[ll_prof blk.{il}] W={win_len} | PassA={:.0}ms | PassB={:.0}ms (nvme_wait={:.0}ms, wave_gpu={:.0}ms, vram={} ram={} nvme={}) | PassC={:.0}ms",
                        dt_pa * 1000.0, dt_pb * 1000.0, dt_nvme_wait * 1000.0, dt_gpu_moe * 1000.0,
                        vram_hits.len(), ram_hits.len(), nvme_misses.len(), dt_pc * 1000.0,
                    );
                }
            }

            // Live per-layer progress & SSE keep-alive / disconnect abort!
            let is_final_layer = il + 1 == self.cfg.n_layers;
            let raw_done = win_base + ((il + 1) * win_len) / self.cfg.n_layers;
            let report_done = if is_final_layer && compute_logits {
                raw_done.min(total_delta.saturating_sub(1))
            } else {
                raw_done.min(total_delta.saturating_sub(1))
            };
            if report_done > 0 && !on_prefill(report_done, total_delta, reused) {
                self.reset_cache()?;
                return Ok((None, true));
            }
        }

        // 3. Commit window tokens + batched MTP KV-only catchup (0 MoE / 0 NVMe!) + final logits!
        self.kv_pos = start_pos + win_len;
        self.tok_history.extend_from_slice(tokens);

        if use_mtp && self.mtp.is_some() {
            let dim_bytes = dim * 4;
            let mut dummy_stats = RunStats::default();
            let mut m_off = 0usize;
            while m_off < win_len {
                let b = (win_len - m_off).min(mb);
                let b_i32 = b as i32;
                let n_floats = b * stride_s;
                let stage_slice = unsafe {
                    std::slice::from_raw_parts_mut(ll.h_streams_stage.ptr as *mut f32, n_floats)
                };
                stage_slice.copy_from_slice(&streams_host[m_off * stride_s..m_off * stride_s + n_floats]);
                self.cuda.h2d_async(self.scratch.streams.ptr, ll.h_streams_stage.ptr, n_floats * 4, stream)?;
                self.kernels.nc_hc_read_rms_q8_1(
                    &self.cuda, self.scratch.streams.ptr,
                    self.hc_head_read.ptr, self.output_norm.ptr,
                    self.scratch.h_nextn.ptr, 0,
                    dim as i32, hc as i32, self.cfg.rms_eps, b_i32, stream,
                )?;
                self.cuda.d2d_async(self.scratch.mtp_attn_res.ptr, self.scratch.pending_h.ptr, dim_bytes, stream)?;
                if b > 1 {
                    self.cuda.d2d_async(
                        self.scratch.mtp_attn_res.ptr + dim_bytes as u64,
                        self.scratch.h_nextn.ptr,
                        (b - 1) * dim_bytes,
                        stream,
                    )?;
                }
                self.cuda.d2d_async(
                    self.scratch.pending_h.ptr,
                    self.scratch.h_nextn.ptr + ((b - 1) * dim_bytes) as u64,
                    dim_bytes,
                    stream,
                )?;
                self.cuda.sync_stream(stream)?;
                let _ = self.forward_mtp_tokens(
                    &tokens[m_off..m_off + b],
                    self.scratch.mtp_attn_res.ptr,
                    start_pos + m_off,
                    false,
                    &mut dummy_stats,
                )?;
                self.cuda.sync_stream(stream)?;
                m_off += b;
            }
        }

        if !compute_logits {
            if !on_prefill(win_base + win_len, total_delta, reused) {
                return Ok((None, true));
            }
            return Ok((None, false));
        }

        let last_off = (win_len - 1) * stride_s;
        let stage_last = unsafe {
            std::slice::from_raw_parts_mut(ll.h_streams_stage.ptr as *mut f32, stride_s)
        };
        stage_last.copy_from_slice(&streams_host[last_off..last_off + stride_s]);
        self.cuda.h2d_async(self.scratch.streams.ptr, ll.h_streams_stage.ptr, stride_s * 4, stream)?;

        let head_q8 = if self.lm_head.ty.uses_q8_1_gpu() { self.scratch.cur_q8.ptr } else { 0 };
        self.kernels.nc_hc_read_rms_q8_1(
            &self.cuda, self.scratch.streams.ptr,
            self.hc_head_read.ptr, self.output_norm.ptr,
            self.scratch.h_nextn.ptr, head_q8,
            dim as i32, hc as i32, self.cfg.rms_eps, 1, stream,
        )?;
        self.kernels.gemv(
            &self.cuda, self.lm_head.ty, self.lm_head.buf.ptr,
            self.scratch.h_nextn.ptr, head_q8, self.scratch.logits.ptr,
            0, self.cfg.vocab_size as i32, dim as i32, 1, false, stream,
        )?;

        let gpu_arg = if greedy_gpu_only {
            self.kernels.argmax(&self.cuda, self.scratch.logits.ptr, self.scratch.argmax_out.ptr, self.cfg.vocab_size as i32, 1, stream)?;
            self.cuda.d2h_async(self.scratch.h_argmax.ptr, self.scratch.argmax_out.ptr, 4, stream)?;
            self.cuda.sync_stream(stream)?;
            Some(unsafe { *(self.scratch.h_argmax.ptr as *const i32) } as u32)
        } else {
            self.cuda.d2h_async(self.scratch.h_logits.ptr, self.scratch.logits.ptr, self.cfg.vocab_size * 4, stream)?;
            self.cuda.sync_stream(stream)?;
            None
        };

        let aborted = !on_prefill(win_base + win_len, total_delta, reused);
        Ok((gpu_arg, aborted))
    }

    /// Zero-copy speculative rollback commit: replays ONLY `n_keep * 3` pending updates into all 32 GDP states!
    pub fn commit_speculative(&mut self, accepted_tokens: &[u32]) -> Result<(), String> {
        let n_keep = accepted_tokens.len();
        if n_keep == 0 {
            return Ok(());
        }
        let stream = self.cuda.compute_stream;
        let conv_c = self.cfg.gdp_conv_channels() as i32;
        let n_steps = (n_keep * self.cfg.ssm_householder_count) as i32;
        for st in &self.gdp_states {
            self.kernels.q4_conv_commit(
                &self.cuda, st.conv.ptr, st.conv_pend.ptr,
                n_keep as i32, (self.cfg.ssm_conv_kernel - 1) as i32, conv_c, stream,
            )?;
            self.kernels.nc_gdp_commit(
                &self.cuda, st.s_state.ptr, st.pend_k.ptr, st.pend_v.ptr, st.pend_gb.ptr,
                self.cfg.ssm_n_group as i32, n_steps, stream,
            )?;
        }
        self.cuda.sync_stream(stream)?;
        self.kv_pos += n_keep;
        self.tok_history.extend_from_slice(accepted_tokens);
        Ok(())
    }

    /// Forward `tokens` through built-in `blk.40` MTP head!
    /// - When `compute_logits == false`: ultra-fast KV-only catchup (0 MoE / 0 NVMe)!
    /// - When `compute_logits == true`: full MTP MQA + Latent MoE -> returns `(draft_tok, prob)` and leaves
    ///   post-`shared_head_norm` hidden state in `scratch.mtp_h_out` for chaining multi-step MTP drafts!
    fn forward_mtp_tokens(
        &mut self,
        tokens: &[u32],
        h_in_ptr: CuDevicePtr,
        mtp_start_pos: usize,
        compute_logits: bool,
        stats: &mut RunStats,
    ) -> Result<Option<(u32, f32)>, String> {
        if self.mtp.is_none() {
            return Ok(None);
        }
        let b_cnt = tokens.len();
        let dim = self.cfg.dim;
        let latent = self.cfg.moe_latent_dim;
        let n_exp = self.cfg.n_experts;
        let top_k = self.cfg.n_experts_used;
        let b_i32 = b_cnt as i32;
        let stream = self.cuda.compute_stream;
        let h = self.cfg.n_heads as i32;
        let hkv = self.cfg.n_kv_heads_per_layer.get(self.cfg.n_layers).copied().unwrap_or(1) as i32;
        let hd = self.cfg.head_dim as i32;

        self.fetch_tok_embeds(tokens)?;
        self.cuda.h2d_async(self.scratch.cur.ptr, self.scratch.h_emb.ptr, b_cnt * dim * 4, stream)?;

        // 1. [enorm(e) ; hnorm(h)] -> eh_proj -> mtp_x
        {
            let m = self.mtp.as_ref().unwrap();
            let eh_q8 = if m.eh_proj.ty.uses_q8_1_gpu() { self.scratch.mtp_eh_q8.ptr } else { 0 };
            self.kernels.nc_mtp_eh_concat_q8_1(
                &self.cuda, self.scratch.cur.ptr, h_in_ptr, m.enorm.ptr, m.hnorm.ptr,
                self.scratch.mtp_eh_f32.ptr, eh_q8, dim as i32, self.cfg.rms_eps, b_i32, stream,
            )?;
            self.kernels.gemv(
                &self.cuda, m.eh_proj.ty, m.eh_proj.buf.ptr,
                self.scratch.mtp_eh_f32.ptr, eh_q8, self.scratch.mtp_x.ptr,
                0, dim as i32, (2 * dim) as i32, b_i32, false, stream,
            )?;

            // 2. attn_norm(mtp_x) -> K, V -> KV cache update
            self.kernels.rms_norm_and_q8_1(
                &self.cuda, self.scratch.mtp_x.ptr, m.attn_norm.ptr,
                self.scratch.cur.ptr, self.scratch.cur_q8.ptr, dim as i32, self.cfg.rms_eps, b_i32, stream,
            )?;
            self.kernels.gemv(&self.cuda, m.wk.ty, m.wk.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_k.ptr, 0, hkv * hd, dim as i32, b_i32, false, stream)?;
            self.kernels.gemv(&self.cuda, m.wv.ty, m.wv.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_v.ptr, 0, hkv * hd, dim as i32, b_i32, false, stream)?;
            self.kernels.kv_update_f16(
                &self.cuda, self.scratch.gdp_k.ptr, self.scratch.gdp_v.ptr,
                m.k_cache.ptr, m.v_cache.ptr,
                hkv, hd, mtp_start_pos as i32, 0, self.max_seq as i32, b_i32,
                self.kv_type_k.code(), self.kv_type_v.code(), stream,
            )?;
        }

        if !compute_logits {
            if let Some(ref mut m) = self.mtp {
                m.kv_pos = mtp_start_pos + b_cnt;
            }
            return Ok(None);
        }

        // 3. Full dense NoPE MQA -> attn_res = mtp_x + mqa_out
        let (effn, up_ty, down_ty) = {
            let m = self.mtp.as_ref().unwrap();
            let q_dim = h * hd;
            self.kernels.gemv(&self.cuda, m.wq.ty, m.wq.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.gdp_q.ptr, 0, q_dim, dim as i32, b_i32, false, stream)?;
            let scale = 1.0f32 / (hd as f32).sqrt();
            let wo_q8 = if m.wo.ty.uses_q8_1_gpu() { self.scratch.gdp_out_q8.ptr } else { 0 };
            let wo_f32 = if m.wo.ty.uses_q8_1_gpu() { 0 } else { self.scratch.gdp_out.ptr };
            self.kernels.gqa_attention_f16(
                &self.cuda, self.scratch.gdp_q.ptr, m.k_cache.ptr, m.v_cache.ptr,
                0, 0, wo_f32, wo_q8, h, hkv, hd, mtp_start_pos as i32, 0, 0, scale, b_i32,
                self.kv_type_k.code(), self.kv_type_v.code(), stream,
            )?;
            self.kernels.gemv(&self.cuda, m.wo.ty, m.wo.buf.ptr, wo_f32, wo_q8, self.scratch.blk_out.ptr, 0, dim as i32, q_dim, b_i32, false, stream)?;
            self.cuda.d2d_async(self.scratch.mtp_attn_res.ptr, self.scratch.mtp_x.ptr, b_cnt * dim * 4, stream)?;
            self.kernels.vec_add(&self.cuda, self.scratch.mtp_attn_res.ptr, self.scratch.blk_out.ptr, (b_cnt * dim) as i32, stream)?;

            // 4. FFN norm + optional shortcut norm + router + latent_down + shared expert
            self.kernels.rms_norm_and_q8_1(
                &self.cuda, self.scratch.mtp_attn_res.ptr, m.moe.ffn_norm.ptr,
                self.scratch.cur.ptr, self.scratch.cur_q8.ptr, dim as i32, self.cfg.rms_eps, b_i32, stream,
            )?;
            let (sc_f32, sc_q8) = if let Some(ref pre_norm) = m.moe.pre_exp_norm {
                self.kernels.rms_norm_and_q8_1(
                    &self.cuda, self.scratch.mtp_x.ptr, pre_norm.ptr,
                    self.scratch.shortcut.ptr, self.scratch.shortcut_q8.ptr, dim as i32, self.cfg.rms_eps, b_i32, stream,
                )?;
                (self.scratch.shortcut.ptr, self.scratch.shortcut_q8.ptr)
            } else {
                (self.scratch.cur.ptr, self.scratch.cur_q8.ptr)
            };
            self.kernels.gemv(&self.cuda, m.moe.router.ty, m.moe.router.buf.ptr, sc_f32, sc_q8, self.scratch.router.ptr, 0, n_exp as i32, dim as i32, b_i32, false, stream)?;
            self.kernels.gemv(&self.cuda, m.moe.latent_down.ty, m.moe.latent_down.buf.ptr, sc_f32, sc_q8, self.scratch.latent_in.ptr, 0, latent as i32, dim as i32, b_i32, false, stream)?;
            if m.moe.up_ty.uses_q8_1_gpu() {
                self.kernels.quantize_q8_1(&self.cuda, self.scratch.latent_in.ptr, self.scratch.latent_in_q8.ptr, latent as i32, b_i32, stream)?;
            }
            self.cuda.d2h_async(self.scratch.h_router.ptr, self.scratch.router.ptr, b_cnt * n_exp * 4, stream)?;
            self.cuda.d2h_async(self.scratch.h_latent_in.ptr, self.scratch.latent_in.ptr, b_cnt * latent * 4, stream)?;

            self.kernels.gemv(&self.cuda, m.moe.shexp_up.ty, m.moe.shexp_up.buf.ptr, self.scratch.cur.ptr, self.scratch.cur_q8.ptr, self.scratch.ffn_mid.ptr, 0, m.moe.exp_ffn_dim as i32, dim as i32, b_i32, false, stream)?;
            let sh_q8 = if m.moe.shexp_down.ty.uses_q8_1_gpu() { self.scratch.ffn_mid_q8.ptr } else { 0 };
            self.kernels.nc_clamped_relu2_q8_1(&self.cuda, self.scratch.ffn_mid.ptr, self.scratch.ffn_mid.ptr, sh_q8, m.moe.exp_ffn_dim as i32, self.cfg.relu_clamp, b_i32, stream)?;
            self.kernels.gemv(&self.cuda, m.moe.shexp_down.ty, m.moe.shexp_down.buf.ptr, self.scratch.ffn_mid.ptr, sh_q8, self.scratch.shexp_out.ptr, 0, dim as i32, m.moe.exp_ffn_dim as i32, b_i32, false, stream)?;
            self.kernels.vec_zero(&self.cuda, self.scratch.latent_acc.ptr, (b_cnt * latent) as i32, stream)?;
            (m.moe.exp_ffn_dim, m.moe.up_ty, m.moe.down_ty)
        };
        self.cuda.sync_stream(stream)?;

        // 5. Run MTP routed experts via Tier-0 VRAM + Tier-1 RAM + Tier-2 NVMe!
        let expert_routes = {
            let m = self.mtp.as_ref().unwrap();
            route_nemochonk_topk(
                self.scratch.h_router.as_f32_slice(),
                &m.moe.exp_probs_b_cpu,
                n_exp,
                top_k,
                b_cnt,
                self.cfg.router_bias_on_logits,
                self.cfg.expert_weights_norm,
                self.cfg.expert_weights_scale,
            )
        };
        let mut gpu_jobs: Vec<(usize, VramExpertPtrs, Vec<(usize, f32)>)> = Vec::new();
        let mut ram_hits: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::new();
        let mut misses: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
        let mut prot: Vec<usize> = Vec::new();
        {
            let m = self.mtp.as_mut().unwrap();
            m.vram_cache.begin_step(&self.cuda)?;
            for (eid, routes) in expert_routes {
                let key = ExpertKey { layer: 0, expert: eid as u16 };
                m.vram_cache.record_hit(key);
                if let Some(ptrs) = m.vram_cache.get(key) {
                    gpu_jobs.push((eid, ptrs, routes));
                } else if let Some(slot) = m.ram_cache.touch(key) {
                    prot.push(slot);
                    ram_hits.push((eid, slot, routes));
                } else {
                    misses.push((eid, routes));
                }
            }
        }
        if !gpu_jobs.is_empty() {
            self.launch_gpu_latent_moe_jobs(up_ty, down_ty, effn, b_cnt, &gpu_jobs)?;
        }
        let has_cpu = !ram_hits.is_empty() || !misses.is_empty();
        {
            let m = self.mtp.as_mut().unwrap();
            if !misses.is_empty() {
                let mut m_slots = Vec::with_capacity(misses.len());
                for &(eid, _) in &misses {
                    let key = ExpertKey { layer: 0, expert: eid as u16 };
                    let slot = m.ram_cache.alloc_slot(key, &prot);
                    prot.push(slot);
                    m_slots.push(slot);
                }
                for chunk_start in (0..misses.len()).step_by(16) {
                    let chunk_end = (chunk_start + 16).min(misses.len());
                    let mut reqs = Vec::with_capacity((chunk_end - chunk_start) * 2);
                    for k in chunk_start..chunk_end {
                        let loc = m.moe.expert_locs[misses[k].0];
                        let (_, _, up, uc, dp, dc) = m.ram_cache.slot_direct_raw_ptrs(m_slots[k]);
                        reqs.push(ShardDirectReadRaw {
                            shard_idx: loc.up_shard,
                            req: DirectReadRaw { file_offset: loc.up_off, raw_dst: up, raw_cap: uc, exact_len: loc.up_bytes },
                        });
                        reqs.push(ShardDirectReadRaw {
                            shard_idx: loc.down_shard,
                            req: DirectReadRaw { file_offset: loc.down_off, raw_dst: dp, raw_cap: dc, exact_len: loc.down_bytes },
                        });
                    }
                    let skips = m.nvme_reader.submit_direct_wave(&reqs)?;
                    let io_bytes = m.nvme_reader.finish_direct_wave()?;
                    stats.nvme_bytes_read += io_bytes;
                    for (i, k) in (chunk_start..chunk_end).enumerate() {
                        m.ram_cache.set_head_skips(m_slots[k], [0, skips[i * 2], skips[i * 2 + 1]]);
                    }
                }
                for (k, (eid, routes)) in misses.into_iter().enumerate() {
                    ram_hits.push((eid, m_slots[k], routes));
                }
            }
            if has_cpu {
                Self::run_cpu_latent_moe_jobs(
                    &self.cpu_pool, &m.ram_cache, &m.moe.expert_locs,
                    up_ty, down_ty, latent, effn, self.cfg.relu_clamp, b_cnt,
                    self.scratch.h_latent_in.as_f32_slice(), &mut self.cpu_q8_x, &mut self.cpu_q8_mid,
                    &mut self.cpu_mid, self.scratch.h_latent_delta.as_f32_mut_slice(),
                    &ram_hits, true, true,
                );
                // Promote hot MTP experts from RAM into dedicated MTP Tier-0 VRAM cache!
                if m.vram_cache.num_slots > 0 {
                    for &(eid, slot, _) in &ram_hits {
                        let key = ExpertKey { layer: 0, expert: eid as u16 };
                        let loc = m.moe.expert_locs[eid];
                        let (_, u_sl, d_sl) = m.ram_cache.slot_slices_sized(slot, 0, loc.up_bytes, loc.down_bytes);
                        if let Ok((true, evicted)) = m.vram_cache.maybe_promote_or_swap(&self.cuda, key, &[], u_sl, d_sl) {
                            if let Some(ev_key) = evicted {
                                m.vram_cache.sync_copy_stream(&self.cuda)?;
                                let ev_loc = m.moe.expert_locs[ev_key.expert as usize];
                                let (_, ev_u, ev_d) = m.vram_cache.demote_slices(0, ev_loc.up_bytes, ev_loc.down_bytes);
                                m.ram_cache.replace_slot_with_demoted(slot, key, ev_key, &[], ev_u, ev_d);
                            } else {
                                m.ram_cache.remove(key);
                            }
                        }
                    }
                }
            }
            m.kv_pos = mtp_start_pos + b_cnt;
        }

        // 6. Merge GPU + CPU latent_acc -> RMSNorm(routed_norm) -> latent_up -> + shexp_out + mtp_attn_res -> shared_head_norm -> lm_head!
        let m = self.mtp.as_ref().unwrap();
        if has_cpu {
            if gpu_jobs.is_empty() {
                self.cuda.h2d_async(self.scratch.latent_acc.ptr, self.scratch.h_latent_delta.ptr, b_cnt * latent * 4, stream)?;
            } else {
                self.cuda.h2d_async(self.scratch.moe_tmp.ptr, self.scratch.h_latent_delta.ptr, b_cnt * latent * 4, stream)?;
                self.kernels.vec_add(&self.cuda, self.scratch.latent_acc.ptr, self.scratch.moe_tmp.ptr, (b_cnt * latent) as i32, stream)?;
            }
        }
        let lu_q8 = if m.moe.latent_up.ty.uses_q8_1_gpu() { self.scratch.latent_norm_q8.ptr } else { 0 };
        if lu_q8 != 0 {
            self.kernels.rms_norm_and_q8_1(
                &self.cuda, self.scratch.latent_acc.ptr, m.moe.routed_norm.ptr,
                self.scratch.latent_norm.ptr, lu_q8, latent as i32, self.cfg.rms_eps, b_i32, stream,
            )?;
        } else {
            self.kernels.rms_norm(
                &self.cuda, self.scratch.latent_acc.ptr, m.moe.routed_norm.ptr,
                self.scratch.latent_norm.ptr, latent as i32, self.cfg.rms_eps, b_i32, stream,
            )?;
        }
        self.kernels.gemv(
            &self.cuda, m.moe.latent_up.ty, m.moe.latent_up.buf.ptr,
            self.scratch.latent_norm.ptr, lu_q8, self.scratch.blk_out.ptr,
            0, dim as i32, latent as i32, b_i32, false, stream,
        )?;
        self.kernels.vec_add(&self.cuda, self.scratch.blk_out.ptr, self.scratch.shexp_out.ptr, (b_cnt * dim) as i32, stream)?;
        self.kernels.vec_add(&self.cuda, self.scratch.blk_out.ptr, self.scratch.mtp_attn_res.ptr, (b_cnt * dim) as i32, stream)?;

        let head_q8 = if self.lm_head.ty.uses_q8_1_gpu() { self.scratch.cur_q8.ptr } else { 0 };
        if head_q8 != 0 {
            self.kernels.rms_norm_and_q8_1(
                &self.cuda, self.scratch.blk_out.ptr, m.shared_head_norm.ptr,
                self.scratch.mtp_h_out.ptr, head_q8, dim as i32, self.cfg.rms_eps, b_i32, stream,
            )?;
        } else {
            self.kernels.rms_norm(
                &self.cuda, self.scratch.blk_out.ptr, m.shared_head_norm.ptr,
                self.scratch.mtp_h_out.ptr, dim as i32, self.cfg.rms_eps, b_i32, stream,
            )?;
        }
        self.kernels.gemv(
            &self.cuda, self.lm_head.ty, self.lm_head.buf.ptr,
            self.scratch.mtp_h_out.ptr, head_q8, self.scratch.logits.ptr,
            0, self.cfg.vocab_size as i32, dim as i32, b_i32, false, stream,
        )?;
        self.kernels.q4_argmax_prob(
            &self.cuda, self.scratch.logits.ptr, self.scratch.argmax_out.ptr, self.scratch.argmax_prob.ptr,
            self.cfg.vocab_size as i32, b_i32, stream,
        )?;
        self.cuda.d2h_async(self.scratch.h_argmax.ptr, self.scratch.argmax_out.ptr, 4, stream)?;
        self.cuda.d2h_async(self.scratch.h_argmax_prob.ptr, self.scratch.argmax_prob.ptr, 4, stream)?;
        self.cuda.sync_stream(stream)?;
        let tok = unsafe { *(self.scratch.h_argmax.ptr as *const i32) } as u32;
        let prob = unsafe { *(self.scratch.h_argmax_prob.ptr as *const f32) };
        Ok(Some((tok, prob)))
    }

    #[inline]
    fn logits_row_mut(&mut self, bi: usize) -> &mut [f32] {
        let v = self.cfg.vocab_size;
        &mut self.scratch.h_logits.as_f32_mut_slice()[bi * v..(bi + 1) * v]
    }

    #[inline]
    fn argmax_row(&self, bi: usize) -> u32 {
        unsafe { *((self.scratch.h_argmax.ptr as *const i32).add(bi)) as u32 }
    }

    pub fn generate<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampler: &mut Sampler,
        spec_mode: SpecMode,
        on_token: F,
    ) -> Result<(Vec<u32>, RunStats), String>
    where
        F: FnMut(u32, &Tokenizer),
    {
        let mm = MultimodalPrompt::text_only(prompt_tokens.to_vec());
        self.generate_mm(&mm, max_new_tokens, sampler, spec_mode, on_token)
    }

    pub fn generate_mm<F>(
        &mut self,
        prompt: &MultimodalPrompt,
        max_new_tokens: usize,
        sampler: &mut Sampler,
        spec_mode: SpecMode,
        mut on_token: F,
    ) -> Result<(Vec<u32>, RunStats), String>
    where
        F: FnMut(u32, &Tokenizer),
    {
        self.reset_cache()?;
        let (toks, _reused, stats) = self.generate_incremental_mm(
            prompt,
            max_new_tokens,
            sampler,
            spec_mode,
            |_, _, _| true,
            |tok, tkr| {
                on_token(tok, tkr);
                true
            },
        )?;
        Ok((toks, stats))
    }

    /// Incremental generation with exact prefix KV/GDP cache reuse and early-abort support.
    pub fn generate_incremental<P, F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampler: &mut Sampler,
        spec_mode: SpecMode,
        on_prefill: P,
        on_token: F,
    ) -> Result<(Vec<u32>, usize, RunStats), String>
    where
        P: FnMut(usize, usize, usize) -> bool,
        F: FnMut(u32, &Tokenizer) -> bool,
    {
        let mm = MultimodalPrompt::text_only(prompt_tokens.to_vec());
        self.generate_incremental_mm(&mm, max_new_tokens, sampler, spec_mode, on_prefill, on_token)
    }

    /// Multimodal incremental generation with visual embedding injection and exact prefix cache reuse.
    pub fn generate_incremental_mm<P, F>(
        &mut self,
        prompt: &MultimodalPrompt,
        max_new_tokens: usize,
        sampler: &mut Sampler,
        spec_mode: SpecMode,
        mut on_prefill: P,
        mut on_token: F,
    ) -> Result<(Vec<u32>, usize, RunStats), String>
    where
        P: FnMut(usize, usize, usize) -> bool,
        F: FnMut(u32, &Tokenizer) -> bool,
    {
        let prompt_tokens = prompt.tokens.as_slice();
        if prompt_tokens.is_empty() {
            return Err("Empty prompt".into());
        }
        if prompt_tokens.len() >= self.max_seq {
            return Err(format!(
                "Prompt length ({} tokens) exceeds context limit ({})",
                prompt_tokens.len(),
                self.max_seq
            ));
        }

        let prefix_images_match = self.committed_image_hashes.iter().all(|&(pos, hash)| {
            prompt.image_hashes.iter().any(|&(p2, h2)| p2 == pos && h2 == hash)
        }) && prompt
            .image_hashes
            .iter()
            .filter(|&&(p, _)| p < self.tok_history.len())
            .count()
            == self.committed_image_hashes.len();

        let reused = if !self.tok_history.is_empty()
            && self.kv_pos == self.tok_history.len()
            && prompt_tokens.len() > self.tok_history.len()
            && prompt_tokens.starts_with(&self.tok_history)
            && prefix_images_match
        {
            self.tok_history.len()
        } else {
            self.reset_cache()?;
            0
        };

        let delta_tokens = &prompt_tokens[reused..];
        let mut stats = RunStats::default();
        let greedy_fast = sampler.cfg.is_greedy_fast();
        let use_mtp = matches!(spec_mode, SpecMode::Mtp { .. } | SpecMode::NgramThenMtp { .. })
            && self.mtp.is_some()
            && !prompt.has_images();
        let dim_bytes = self.cfg.dim * 4;
        let mut history: Vec<u32> = Vec::with_capacity(prompt_tokens.len() + max_new_tokens);
        history.extend_from_slice(prompt_tokens);

        // 1. Batched Prefill (uses Layer-by-Layer GPU-Streamed Prefill for long prompts!)
        let t_prompt = Instant::now();
        let mut first_tok = 0u32;
        let use_layer_prefill = self.ll_scratch.is_some()
            && self.all_moe_mxfp4
            && delta_tokens.len() > self.scratch.max_batch;
        let mm_arg = if prompt.has_images() { Some(prompt) } else { None };

        if use_layer_prefill {
            let max_win = self.ll_scratch.as_ref().unwrap().max_win;
            let mut idx = 0usize;
            while idx < delta_tokens.len() {
                let end = (idx + max_win).min(delta_tokens.len());
                let win = &delta_tokens[idx..end];
                let is_last = end == delta_tokens.len();
                let (gpu_arg, aborted) = self.forward_long_prefill(
                    win,
                    mm_arg.map(|p| (p, reused + idx)),
                    idx,
                    delta_tokens.len(),
                    reused,
                    greedy_fast && is_last,
                    is_last,
                    use_mtp,
                    &mut on_prefill,
                )?;
                if aborted {
                    let t_p = dur_s(t_prompt.elapsed());
                    stats.prompt_tokens = idx;
                    stats.prompt_time_s = t_p;
                    stats.ttft_ms = t_p * 1000.0;
                    stats.peak_vram_bytes = self.cuda.peak_allocated_bytes();
                    stats.peak_ram_bytes = get_process_ram_bytes().1;
                    return Ok((Vec::new(), reused, stats));
                }
                if is_last {
                    first_tok = if let Some(t) = gpu_arg {
                        t
                    } else {
                        let logits = self.logits_row_mut(0);
                        sampler.sample(logits, &history)
                    };
                }
                idx = end;
            }
        } else {
            let mut idx = 0usize;
            while idx < delta_tokens.len() {
                let end = (idx + self.scratch.max_batch).min(delta_tokens.len());
                let chunk = &delta_tokens[idx..end];
                let is_last = end == delta_tokens.len();
                let (gpu_arg, _) = self.forward_tokens_mm(
                    chunk,
                    mm_arg.map(|p| (p, reused + idx)),
                    false,
                    greedy_fast && is_last,
                    true,
                    is_last,
                    &mut stats,
                )?;
                if use_mtp {
                    // Feed MTP KV catchup in full `max_batch` chunks!
                    let stream = self.cuda.compute_stream;
                    let mut m0 = 0usize;
                    while m0 < chunk.len() {
                        let m1 = (m0 + self.scratch.max_batch).min(chunk.len());
                        let sub = &chunk[m0..m1];
                        self.cuda.d2d_async(self.scratch.mtp_attn_res.ptr, self.scratch.pending_h.ptr, dim_bytes, stream)?;
                        if sub.len() > 1 {
                            self.cuda.d2d_async(
                                self.scratch.mtp_attn_res.ptr + dim_bytes as u64,
                                self.scratch.h_nextn.ptr + (m0 * dim_bytes) as u64,
                                (sub.len() - 1) * dim_bytes,
                                stream,
                            )?;
                        }
                        self.cuda.d2d_async(
                            self.scratch.pending_h.ptr,
                            self.scratch.h_nextn.ptr + ((m1 - 1) * dim_bytes) as u64,
                            dim_bytes,
                            stream,
                        )?;
                        self.cuda.sync_stream(stream)?;
                        let _ = self.forward_mtp_tokens(sub, self.scratch.mtp_attn_res.ptr, reused + idx + m0, false, &mut stats)?;
                        m0 = m1;
                    }
                }
                if is_last {
                    first_tok = if let Some(t) = gpu_arg {
                        t
                    } else {
                        let logits = self.logits_row_mut(0);
                        sampler.sample(logits, &history)
                    };
                }
                idx = end;
                if !on_prefill(idx, delta_tokens.len(), reused) {
                    let t_p = dur_s(t_prompt.elapsed());
                    stats.prompt_tokens = idx;
                    stats.prompt_time_s = t_p;
                    stats.ttft_ms = t_p * 1000.0;
                    stats.peak_vram_bytes = self.cuda.peak_allocated_bytes();
                    stats.peak_ram_bytes = get_process_ram_bytes().1;
                    return Ok((Vec::new(), reused, stats));
                }
            }
        }
        self.committed_image_hashes = prompt.image_hashes.clone();
        let t_p = dur_s(t_prompt.elapsed());
        stats.prompt_tokens = delta_tokens.len();
        stats.prompt_time_s = t_p;
        stats.ttft_ms = t_p * 1000.0;

        let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 {
            stats.peak_vram_bytes = self.cuda.peak_allocated_bytes();
            stats.peak_ram_bytes = get_process_ram_bytes().1;
            return Ok((generated, reused, stats));
        }

        let mut cur_tok = first_tok;
        generated.push(cur_tok);
        history.push(cur_tok);
        let keep_going = on_token(cur_tok, &self.tokenizer);
        if !keep_going || self.tokenizer.is_stop(cur_tok) || generated.len() >= max_new_tokens {
            stats.peak_vram_bytes = self.cuda.peak_allocated_bytes();
            stats.peak_ram_bytes = get_process_ram_bytes().1;
            return Ok((generated, reused, stats));
        }

        // 2. Decode Loop (supports none, ngram, ngram-mod, native/sidecar MTP, and chained ngram->MTP!)
        // Borrow idle LongPrefillScratch VRAM buffers as extra Tier-0 expert cache slots during decode!
        let _borrowed_slots = self.borrow_prefill_for_decode();
        let t_dec = Instant::now();
        let mut first5_done = false;
        let mut first5_elapsed = 0.0f64;

        while generated.len() < max_new_tokens && self.kv_pos + 1 < self.max_seq {
            let remaining = max_new_tokens - generated.len();
            let avail_ctx = self.max_seq.saturating_sub(self.kv_pos + 1);
            let max_k = remaining.saturating_sub(1).min(avail_ctx.saturating_sub(1)).min(self.scratch.spec_batch - 1);

            let mut drafted: Vec<u32> = Vec::new();
            let mut mtp_ran_cur_tok = false;

            if max_k >= 1 {
                match spec_mode {
                    SpecMode::Mtp { k } if use_mtp => {
                        let k_eff = k.min(max_k).min(3); // NemoChonk MTP trained at depth=3
                        let t_dr = Instant::now();
                        let pos0 = self.kv_pos;
                        let stream = self.cuda.compute_stream;
                        let mut tok_in = cur_tok;
                        self.cuda.d2d_async(self.scratch.mtp_attn_res.ptr, self.scratch.pending_h.ptr, dim_bytes, stream)?;
                        let p_min_env: Option<f32> = std::env::var("FERROUS_MTP_PMIN").ok().and_then(|s| s.parse().ok());
                        for step in 0..k_eff {
                            let h_ptr = if step == 0 { self.scratch.mtp_attn_res.ptr } else { self.scratch.mtp_h_out.ptr };
                            if let Some((dtok, prob)) = self.forward_mtp_tokens(&[tok_in], h_ptr, pos0 + step, true, &mut stats)? {
                                if step == 0 {
                                    mtp_ran_cur_tok = true;
                                }
                                let p_min = p_min_env.unwrap_or(if step == 0 { 0.45 } else { 0.50 });
                                if self.tokenizer.is_stop(dtok) || prob < p_min {
                                    break;
                                }
                                drafted.push(dtok);
                                tok_in = dtok;
                            } else {
                                break;
                            }
                        }
                        stats.t_spec_draft_s += dur_s(t_dr.elapsed());
                    }
                    SpecMode::Ngram { n, k } => {
                        drafted = propose_ngram(&history, n, k.min(max_k));
                    }
                    SpecMode::NgramMod { n_match, n_min, n_max } => {
                        drafted = propose_ngram_mod(&history, n_match, n_min.min(max_k), n_max.min(max_k));
                    }
                    SpecMode::NgramThenMtp { n_match, k_ngram, k_mtp } => {
                        drafted = propose_ngram_chained(&history, n_match, k_ngram.min(max_k));
                        if drafted.is_empty() && use_mtp {
                            let k_eff = k_mtp.min(max_k).min(3);
                            let t_dr = Instant::now();
                            let pos0 = self.kv_pos;
                            let stream = self.cuda.compute_stream;
                            let mut tok_in = cur_tok;
                            self.cuda.d2d_async(self.scratch.mtp_attn_res.ptr, self.scratch.pending_h.ptr, dim_bytes, stream)?;
                            let p_min_env: Option<f32> = std::env::var("FERROUS_MTP_PMIN").ok().and_then(|s| s.parse().ok());
                            for step in 0..k_eff {
                                let h_ptr = if step == 0 { self.scratch.mtp_attn_res.ptr } else { self.scratch.mtp_h_out.ptr };
                                if let Some((dtok, prob)) = self.forward_mtp_tokens(&[tok_in], h_ptr, pos0 + step, true, &mut stats)? {
                                    if step == 0 { mtp_ran_cur_tok = true; }
                                    let p_min = p_min_env.unwrap_or(if step == 0 { 0.45 } else { 0.50 });
                                    if self.tokenizer.is_stop(dtok) || prob < p_min { break; }
                                    drafted.push(dtok);
                                    tok_in = dtok;
                                } else {
                                    break;
                                }
                            }
                            stats.t_spec_draft_s += dur_s(t_dr.elapsed());
                        }
                    }
                    _ => {}
                }
            }

            if drafted.is_empty() {
                let pos0 = self.kv_pos;
                let (gpu_arg, _) = self.forward_tokens(&[cur_tok], true, greedy_fast, true, true, &mut stats)?;
                let next_tok = if let Some(t) = gpu_arg {
                    t
                } else {
                    let logits = self.logits_row_mut(0);
                    sampler.sample(logits, &history)
                };
                if use_mtp {
                    let stream = self.cuda.compute_stream;
                    if !mtp_ran_cur_tok {
                        self.cuda.d2d_async(self.scratch.mtp_attn_res.ptr, self.scratch.pending_h.ptr, dim_bytes, stream)?;
                        let _ = self.forward_mtp_tokens(&[cur_tok], self.scratch.mtp_attn_res.ptr, pos0, false, &mut stats)?;
                    }
                    self.cuda.d2d_async(self.scratch.pending_h.ptr, self.scratch.h_nextn.ptr, dim_bytes, stream)?;
                }
                generated.push(next_tok);
                history.push(next_tok);
                let cont = on_token(next_tok, &self.tokenizer);
                cur_tok = next_tok;
                if !first5_done && (generated.len() - 1) >= 5 {
                    first5_done = true;
                    first5_elapsed = dur_s(t_dec.elapsed());
                    stats.first5_tokens = generated.len() - 1;
                    stats.first5_time_s = first5_elapsed;
                }
                if !cont || self.tokenizer.is_stop(cur_tok) {
                    break;
                }
            } else {
                let pos0 = self.kv_pos;
                let mut verify_in = Vec::with_capacity(1 + drafted.len());
                verify_in.push(cur_tok);
                verify_in.extend_from_slice(&drafted);

                let _ = self.forward_tokens(&verify_in, true, greedy_fast, false, true, &mut stats)?;
                stats.spec_steps += 1;
                stats.spec_drafted += drafted.len() as u64;

                let mut accepted = 0usize;
                let mut final_tok = 0u32;
                let mut hit_stop = false;
                let mut committed_slice: Vec<u32> = Vec::with_capacity(verify_in.len());
                committed_slice.push(cur_tok);

                for (j, &dtok) in drafted.iter().enumerate() {
                    let tgt_tok = if greedy_fast {
                        self.argmax_row(j)
                    } else {
                        let logits = self.logits_row_mut(j);
                        sampler.sample(logits, &history)
                    };
                    if tgt_tok == dtok {
                        accepted += 1;
                        stats.spec_accepted += 1;
                        generated.push(tgt_tok);
                        history.push(tgt_tok);
                        committed_slice.push(dtok);
                        let cont = on_token(tgt_tok, &self.tokenizer);
                        if !cont || self.tokenizer.is_stop(tgt_tok) || generated.len() >= max_new_tokens {
                            final_tok = tgt_tok;
                            hit_stop = true;
                            break;
                        }
                    } else {
                        generated.push(tgt_tok);
                        history.push(tgt_tok);
                        let cont = on_token(tgt_tok, &self.tokenizer);
                        final_tok = tgt_tok;
                        if !cont || self.tokenizer.is_stop(tgt_tok) || generated.len() >= max_new_tokens {
                            hit_stop = true;
                        }
                        break;
                    }
                }
                if !hit_stop && accepted == drafted.len() && generated.len() < max_new_tokens {
                    let bonus = if greedy_fast {
                        self.argmax_row(drafted.len())
                    } else {
                        let logits = self.logits_row_mut(drafted.len());
                        sampler.sample(logits, &history)
                    };
                    generated.push(bonus);
                    history.push(bonus);
                    let cont = on_token(bonus, &self.tokenizer);
                    final_tok = bonus;
                    if !cont || self.tokenizer.is_stop(bonus) {
                        hit_stop = true;
                    }
                }

                self.commit_speculative(&committed_slice)?;

                if use_mtp {
                    let t_sync = Instant::now();
                    let stream = self.cuda.compute_stream;
                    self.cuda.d2d_async(
                        self.scratch.pending_h.ptr,
                        self.scratch.h_nextn.ptr + (accepted * dim_bytes) as u64,
                        dim_bytes,
                        stream,
                    )?;
                    if accepted > 0 {
                        self.cuda.d2d_async(self.scratch.mtp_attn_res.ptr, self.scratch.h_nextn.ptr, accepted * dim_bytes, stream)?;
                        let _ = self.forward_mtp_tokens(&drafted[..accepted], self.scratch.mtp_attn_res.ptr, pos0 + 1, false, &mut stats)?;
                    } else if let Some(ref mut m) = self.mtp {
                        m.kv_pos = pos0 + 1;
                    }
                    stats.t_spec_draft_s += dur_s(t_sync.elapsed());
                }

                cur_tok = final_tok;
                if !first5_done && (generated.len() - 1) >= 5 {
                    first5_done = true;
                    first5_elapsed = dur_s(t_dec.elapsed());
                    stats.first5_tokens = generated.len() - 1;
                    stats.first5_time_s = first5_elapsed;
                }
                if hit_stop {
                    break;
                }
            }
        }

        let total_dec_s = dur_s(t_dec.elapsed());
        self.release_borrowed_prefill();
        let dec_n = generated.len().saturating_sub(1);
        stats.decode_tokens = dec_n;
        stats.decode_time_s = total_dec_s;
        if first5_done && dec_n > stats.first5_tokens {
            stats.steady_tokens = dec_n - stats.first5_tokens;
            stats.steady_time_s = (total_dec_s - first5_elapsed).max(1e-9);
        } else {
            stats.first5_tokens = dec_n;
            stats.first5_time_s = total_dec_s;
        }
        stats.peak_vram_bytes = self.cuda.peak_allocated_bytes();
        stats.peak_ram_bytes = get_process_ram_bytes().1;
        Ok((generated, reused, stats))
    }
}

impl Drop for NemoChonkModel {
    fn drop(&mut self) {
        let _ = self.flush_pending_demote();
        let _ = self.cuda.sync_stream(self.cuda.compute_stream);
        let _ = self.cuda.sync_stream(self.cuda.copy_stream);
        self.vram_exp_cache.free_with(&self.cuda);
        let ll_taken = self.ll_scratch.take();
        if let Some(mut ll) = ll_taken {
            ll.free_with(&self.cuda);
        }
        self.scratch.free_with(&self.cuda);
        self.hc_head_read.free_with(&self.cuda);
        self.output_norm.free_with(&self.cuda);
        self.lm_head.buf.free_with(&self.cuda);
        for st in &mut self.gdp_states {
            st.s_state.free_with(&self.cuda);
            st.conv.free_with(&self.cuda);
            st.conv_pend.free_with(&self.cuda);
            st.pend_k.free_with(&self.cuda);
            st.pend_v.free_with(&self.cuda);
            st.pend_gb.free_with(&self.cuda);
        }
        for kc in &mut self.attn_k_caches { kc.free_with(&self.cuda); }
        for vc in &mut self.attn_v_caches { vc.free_with(&self.cuda); }
        for ik in &mut self.idx_k_caches { ik.free_with(&self.cuda); }
        for l in &mut self.layers {
            l.attn_norm.free_with(&self.cuda);
            l.hc_attn.free_with(&self.cuda);
            match &mut l.mixer {
                NemoMixer::Gdp { wq, wk, wv, wo, wg, conv1d, ssm_alpha, ssm_beta, ssm_a, ssm_dt_b, ssm_norm, .. } => {
                    wq.buf.free_with(&self.cuda);
                    wk.buf.free_with(&self.cuda);
                    wv.buf.free_with(&self.cuda);
                    wo.buf.free_with(&self.cuda);
                    wg.buf.free_with(&self.cuda);
                    conv1d.free_with(&self.cuda);
                    ssm_alpha.buf.free_with(&self.cuda);
                    ssm_beta.buf.free_with(&self.cuda);
                    ssm_a.free_with(&self.cuda);
                    ssm_dt_b.free_with(&self.cuda);
                    ssm_norm.free_with(&self.cuda);
                }
                NemoMixer::DsaMqa { wq, wk, wv, wo, idx_q_norm, idx_q_norm_b, idx_k_norm, idx_k_norm_b, idx_q_b, idx_k, idx_proj, .. } => {
                    wq.buf.free_with(&self.cuda);
                    wk.buf.free_with(&self.cuda);
                    wv.buf.free_with(&self.cuda);
                    wo.buf.free_with(&self.cuda);
                    if let Some(b) = idx_q_norm { b.free_with(&self.cuda); }
                    if let Some(b) = idx_q_norm_b { b.free_with(&self.cuda); }
                    if let Some(b) = idx_k_norm { b.free_with(&self.cuda); }
                    if let Some(b) = idx_k_norm_b { b.free_with(&self.cuda); }
                    if let Some(w) = idx_q_b { w.buf.free_with(&self.cuda); }
                    if let Some(w) = idx_k { w.buf.free_with(&self.cuda); }
                    if let Some(w) = idx_proj { w.buf.free_with(&self.cuda); }
                }
            }
            match &mut l.ffn {
                NemoFfn::None => {}
                NemoFfn::Dense { ffn_norm, hc_ffn, up, down, .. } => {
                    ffn_norm.free_with(&self.cuda);
                    hc_ffn.free_with(&self.cuda);
                    up.buf.free_with(&self.cuda);
                    down.buf.free_with(&self.cuda);
                }
                NemoFfn::LatentMoe(moe) => moe.free_with(&self.cuda),
            }
        }
        if let Some(ref mut m) = self.mtp {
            m.eh_proj.buf.free_with(&self.cuda);
            m.enorm.free_with(&self.cuda);
            m.hnorm.free_with(&self.cuda);
            m.shared_head_norm.free_with(&self.cuda);
            m.attn_norm.free_with(&self.cuda);
            m.wq.buf.free_with(&self.cuda);
            m.wk.buf.free_with(&self.cuda);
            m.wv.buf.free_with(&self.cuda);
            m.wo.buf.free_with(&self.cuda);
            m.moe.free_with(&self.cuda);
            m.k_cache.free_with(&self.cuda);
            m.v_cache.free_with(&self.cuda);
            m.vram_cache.free_with(&self.cuda);
        }
    }
}
