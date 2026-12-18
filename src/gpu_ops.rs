use std::ffi::c_void;

use crate::cuda::{CuDevicePtr, CuFunction, CuModule, CuStream, CudaContext};
use crate::quant::GgmlType;

const PTX_QUANT_GEMV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quant_gemv.ptx"));
const PTX_OPS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ops.ptx"));
const PTX_ATTENTION: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attention.ptx"));
const PTX_QWEN4: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen4.ptx"));
const PTX_NEMOCHONK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nemochonk.ptx"));
const PTX_VISION: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vision.ptx"));

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NemoMoeUpArgs16 {
    pub up: [u64; 16],
    pub tok_bi: [i32; 16],
    pub n_jobs: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NemoMoeDownArgs16 {
    pub down: [u64; 16],
    pub weight: [f32; 16],
    pub tok_bi: [i32; 16],
    pub n_jobs: i32,
    pub batch_b: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeGateUpArgs16 {
    pub gate: [u64; 16],
    pub up: [u64; 16],
    pub tok_bi: [i32; 16],
    pub n_jobs: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeDownArgs16 {
    pub down: [u64; 16],
    pub weight: [f32; 16],
    pub tok_bi: [i32; 16],
    pub n_jobs: i32,
    pub batch_b: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeIndirectCtrl {
    pub gate: [u64; 16],
    pub up: [u64; 16],
    pub down: [u64; 16],
    pub weight: [f32; 16],
    pub tok_bi: [i32; 16],
    pub n_jobs: i32,
    pub batch_b: i32,
}

pub struct GpuKernels {
    _mod_gemv: CuModule,
    _mod_ops: CuModule,
    _mod_attn: CuModule,
    _mod_qwen4: CuModule,
    _mod_nemochonk: CuModule,
    _mod_vision: CuModule,

    pub fn_quantize_q8_1: CuFunction,
    pub fn_rms_norm_q8_1: CuFunction,
    pub fn_swiglu_q8_1: CuFunction,
    pub fn_swiglu_q8_1_indirect: CuFunction,
    pub fn_embed_q4_k: CuFunction,
    pub fn_embed_q6_k: CuFunction,
    pub fn_embed_q8_0: CuFunction,
    pub fn_embed_q4_0: CuFunction,
    pub fn_embed_q5_0: CuFunction,
    pub fn_gate_up_swiglu_q4_k: CuFunction,
    pub fn_gate_up_dual_q4_k_b1: CuFunction,
    pub fn_gate_up_dual_q8_0_b1: CuFunction,
    pub fn_gate_up_swiglu_q2_k: CuFunction,
    pub fn_gate_up_swiglu_q4_0: CuFunction,
    pub fn_qkv_q4_k: CuFunction,
    pub fn_qkv_q6_k: CuFunction,
    pub fn_qkv_q8_0: CuFunction,
    pub fn_qkv_q8_0_b1: CuFunction,
    pub fn_moe_gu_q2_k: CuFunction,
    pub fn_moe_gu_q4_k: CuFunction,
    pub fn_moe_gu_q5_k: CuFunction,
    pub fn_moe_gu_q6_k: CuFunction,
    pub fn_moe_gu_q8_0: CuFunction,
    pub fn_moe_down_q2_k: CuFunction,
    pub fn_moe_down_q3_k: CuFunction,
    pub fn_moe_down_q4_k: CuFunction,
    pub fn_moe_down_q5_k: CuFunction,
    pub fn_moe_down_q6_k: CuFunction,
    pub fn_moe_down_q8_0: CuFunction,
    pub fn_moe_ind_gu_q2_k: CuFunction,
    pub fn_moe_ind_gu_q4_k: CuFunction,
    pub fn_moe_ind_gu_q5_k: CuFunction,
    pub fn_moe_ind_gu_q6_k: CuFunction,
    pub fn_moe_ind_gu_q8_0: CuFunction,
    pub fn_moe_ind_down_q2_k: CuFunction,
    pub fn_moe_ind_down_q3_k: CuFunction,
    pub fn_moe_ind_down_q4_k: CuFunction,
    pub fn_moe_ind_down_q5_k: CuFunction,
    pub fn_moe_ind_down_q6_k: CuFunction,
    pub fn_moe_ind_down_q8_0: CuFunction,
    pub fn_gemv_q4_0: CuFunction,
    pub fn_gemv_q5_0: CuFunction,
    pub fn_gemv_q8_0: CuFunction,
    pub fn_gemv_q8_0_b1: CuFunction,
    pub fn_gemv_mxfp4: CuFunction,
    pub fn_gemv_q2_k: CuFunction,
    pub fn_gemv_q2_k_b1: CuFunction,
    pub fn_gemv_q3_k: CuFunction,
    pub fn_gemv_q3_k_b1: CuFunction,
    pub fn_gemv_q4_k: CuFunction,
    pub fn_gemv_q4_k_b1: CuFunction,
    pub fn_gemv_q5_k: CuFunction,
    pub fn_gemv_q5_k_b1: CuFunction,
    pub fn_gemv_q6_k: CuFunction,
    pub fn_gemv_q6_k_b1: CuFunction,
    pub fn_gemv_f32: CuFunction,
    pub fn_gemv_f16: CuFunction,
    pub fn_gemv_bf16: CuFunction,
    pub fn_gemv_bf16_b1: CuFunction,

    pub fn_rms_norm: CuFunction,
    pub fn_rms_norm_heads: CuFunction,
    pub fn_rope_apply: CuFunction,
    pub fn_swiglu: CuFunction,
    pub fn_swiglu_oai: CuFunction,
    pub fn_vec_add: CuFunction,
    pub fn_vec_axpy: CuFunction,
    pub fn_vec_zero: CuFunction,
    pub fn_lfm2_shortconv: CuFunction,
    pub fn_argmax: CuFunction,
    pub fn_p0_keepalive: CuFunction,
    pub fn_signal_host_flag: CuFunction,
    pub fn_vec_add_if_flag: CuFunction,
    pub fn_qk_norm_rope_kv_update_f16: CuFunction,
    pub fn_qk_norm_imrope_kv_update_f16: CuFunction,

    pub fn_kv_update_f16: CuFunction,
    pub fn_gqa_attn_f16: CuFunction,
    pub fn_gqa_attn_prefill: CuFunction,

    pub fn_q4_hc_init: CuFunction,
    pub fn_q4_hc_pre_norm: CuFunction,
    pub fn_q4_hc_split_silu: CuFunction,
    pub fn_q4_hc_mix: CuFunction,
    pub fn_q4_hc_post_combine: CuFunction,
    pub fn_q4_q_gate_deint: CuFunction,
    pub fn_q4_ssm_conv1d: CuFunction,
    pub fn_q4_conv_commit: CuFunction,
    pub fn_q4_gdn_step: CuFunction,
    pub fn_q4_gdn_commit: CuFunction,
    pub fn_q4_ssm_norm_gate: CuFunction,
    pub fn_q4_ple_gate_norm: CuFunction,
    pub fn_q4_ple_conv_add: CuFunction,
    pub fn_q4_shexp_gate_add: CuFunction,
    pub fn_q4_mtp_eh_concat: CuFunction,
    pub fn_q4_argmax_prob: CuFunction,
    pub fn_q4_hc_stream_mean: CuFunction,
    pub fn_df2_dyn_conv: CuFunction,
    pub fn_df2_topk16: CuFunction,
    pub fn_q4_exp_gemm_gather: CuFunction,
    pub fn_q4_exp_gemm_down: CuFunction,

    pub fn_nc_hc_read_rms: CuFunction,
    pub fn_nc_hc_write: CuFunction,
    pub fn_nc_gdp_conv1d: CuFunction,
    pub fn_nc_gdp_step: CuFunction,
    pub fn_nc_gdp_commit: CuFunction,
    pub fn_nc_gdp_gate_norm: CuFunction,
    pub fn_nc_clamped_relu2: CuFunction,
    pub fn_nc_moe_up_mxfp4: CuFunction,
    pub fn_nc_moe_down_mxfp4: CuFunction,
    pub fn_nc_layer_norm: CuFunction,
    pub fn_nc_dsa_scores: CuFunction,
    pub fn_nc_dsa_mqa: CuFunction,
    pub fn_nc_mtp_eh_concat: CuFunction,
    pub fn_nc_exp_gemm_up_mxfp4: CuFunction,
    pub fn_nc_exp_gemm_down_mxfp4: CuFunction,

    pub fn_vis_gemm_f32: CuFunction,
    pub fn_vis_gemm_f16: CuFunction,
    pub fn_vis_gemm_bf16: CuFunction,
    pub fn_vis_layer_norm: CuFunction,
    pub fn_vis_rope_2d: CuFunction,
    pub fn_vis_attn_full: CuFunction,
    pub fn_vis_gelu: CuFunction,
}

unsafe impl Send for GpuKernels {}
unsafe impl Sync for GpuKernels {}

fn with_nul(bytes: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(bytes.len() + 1);
    v.extend_from_slice(bytes);
    v.push(0);
    v
}

impl GpuKernels {
    pub fn load(ctx: &CudaContext) -> Result<Self, String> {
        let mod_gemv = ctx.load_ptx(&with_nul(PTX_QUANT_GEMV))?;
        let mod_ops = ctx.load_ptx(&with_nul(PTX_OPS))?;
        let mod_attn = ctx.load_ptx(&with_nul(PTX_ATTENTION))?;
        let mod_qwen4 = ctx.load_ptx(&with_nul(PTX_QWEN4))?;
        let mod_nemochonk = ctx.load_ptx(&with_nul(PTX_NEMOCHONK))?;
        let mod_vision = ctx.load_ptx(&with_nul(PTX_VISION))?;

        Ok(Self {
            fn_quantize_q8_1: ctx.get_fn(mod_gemv, "quantize_f32_to_q8_1")?,
            fn_rms_norm_q8_1: ctx.get_fn(mod_gemv, "rms_norm_and_q8_1")?,
            fn_swiglu_q8_1: ctx.get_fn(mod_gemv, "swiglu_and_q8_1")?,
            fn_swiglu_q8_1_indirect: ctx.get_fn(mod_gemv, "swiglu_and_q8_1_indirect")?,
            fn_embed_q4_k: ctx.get_fn(mod_gemv, "embed_lookup_q4_K")?,
            fn_embed_q6_k: ctx.get_fn(mod_gemv, "embed_lookup_q6_K")?,
            fn_embed_q8_0: ctx.get_fn(mod_gemv, "embed_lookup_q8_0")?,
            fn_embed_q4_0: ctx.get_fn(mod_gemv, "embed_lookup_q4_0")?,
            fn_embed_q5_0: ctx.get_fn(mod_gemv, "embed_lookup_q5_0")?,
            fn_gate_up_swiglu_q4_k: ctx.get_fn(mod_gemv, "gemv_gate_up_swiglu_q4_K")?,
            fn_gate_up_dual_q4_k_b1: ctx.get_fn(mod_gemv, "gemv_gate_up_dual_q4_K_b1")?,
            fn_gate_up_dual_q8_0_b1: ctx.get_fn(mod_gemv, "gemv_gate_up_dual_q8_0_b1")?,
            fn_gate_up_swiglu_q2_k: ctx.get_fn(mod_gemv, "gemv_gate_up_swiglu_q2_K")?,
            fn_gate_up_swiglu_q4_0: ctx.get_fn(mod_gemv, "gemv_gate_up_swiglu_q4_0")?,
            fn_qkv_q4_k: ctx.get_fn(mod_gemv, "gemv_qkv_q4_K")?,
            fn_qkv_q6_k: ctx.get_fn(mod_gemv, "gemv_qkv_q6_K")?,
            fn_qkv_q8_0: ctx.get_fn(mod_gemv, "gemv_qkv_q8_0")?,
            fn_qkv_q8_0_b1: ctx.get_fn(mod_gemv, "gemv_qkv_q8_0_b1")?,
            fn_moe_gu_q2_k: ctx.get_fn(mod_gemv, "moe_batch_gate_up_q2_K_q8_1")?,
            fn_moe_gu_q4_k: ctx.get_fn(mod_gemv, "moe_batch_gate_up_q4_K_q8_1")?,
            fn_moe_gu_q5_k: ctx.get_fn(mod_gemv, "moe_batch_gate_up_q5_K_q8_1")?,
            fn_moe_gu_q6_k: ctx.get_fn(mod_gemv, "moe_batch_gate_up_q6_K_q8_1")?,
            fn_moe_gu_q8_0: ctx.get_fn(mod_gemv, "moe_batch_gate_up_q8_0_q8_1")?,
            fn_moe_down_q2_k: ctx.get_fn(mod_gemv, "moe_batch_down_add_q2_K_q8_1")?,
            fn_moe_down_q3_k: ctx.get_fn(mod_gemv, "moe_batch_down_add_q3_K_q8_1")?,
            fn_moe_down_q4_k: ctx.get_fn(mod_gemv, "moe_batch_down_add_q4_K_q8_1")?,
            fn_moe_down_q5_k: ctx.get_fn(mod_gemv, "moe_batch_down_add_q5_K_q8_1")?,
            fn_moe_down_q6_k: ctx.get_fn(mod_gemv, "moe_batch_down_add_q6_K_q8_1")?,
            fn_moe_down_q8_0: ctx.get_fn(mod_gemv, "moe_batch_down_add_q8_0_q8_1")?,
            fn_moe_ind_gu_q2_k: ctx.get_fn(mod_gemv, "moe_indirect_gate_up_q2_K_q8_1")?,
            fn_moe_ind_gu_q4_k: ctx.get_fn(mod_gemv, "moe_indirect_gate_up_q4_K_q8_1")?,
            fn_moe_ind_gu_q5_k: ctx.get_fn(mod_gemv, "moe_indirect_gate_up_q5_K_q8_1")?,
            fn_moe_ind_gu_q6_k: ctx.get_fn(mod_gemv, "moe_indirect_gate_up_q6_K_q8_1")?,
            fn_moe_ind_gu_q8_0: ctx.get_fn(mod_gemv, "moe_indirect_gate_up_q8_0_q8_1")?,
            fn_moe_ind_down_q2_k: ctx.get_fn(mod_gemv, "moe_indirect_down_add_q2_K_q8_1")?,
            fn_moe_ind_down_q3_k: ctx.get_fn(mod_gemv, "moe_indirect_down_add_q3_K_q8_1")?,
            fn_moe_ind_down_q4_k: ctx.get_fn(mod_gemv, "moe_indirect_down_add_q4_K_q8_1")?,
            fn_moe_ind_down_q5_k: ctx.get_fn(mod_gemv, "moe_indirect_down_add_q5_K_q8_1")?,
            fn_moe_ind_down_q6_k: ctx.get_fn(mod_gemv, "moe_indirect_down_add_q6_K_q8_1")?,
            fn_moe_ind_down_q8_0: ctx.get_fn(mod_gemv, "moe_indirect_down_add_q8_0_q8_1")?,
            fn_gemv_q4_0: ctx.get_fn(mod_gemv, "gemv_q4_0_q8_1")?,
            fn_gemv_q5_0: ctx.get_fn(mod_gemv, "gemv_q5_0_q8_1")?,
            fn_gemv_q8_0: ctx.get_fn(mod_gemv, "gemv_q8_0_q8_1")?,
            fn_gemv_q8_0_b1: ctx.get_fn(mod_gemv, "gemv_q8_0_b1_q8_1")?,
            fn_gemv_mxfp4: ctx.get_fn(mod_gemv, "gemv_mxfp4_f32")?,
            fn_gemv_q2_k: ctx.get_fn(mod_gemv, "gemv_q2_K_q8_1")?,
            fn_gemv_q2_k_b1: ctx.get_fn(mod_gemv, "gemv_q2_K_b1_q8_1")?,
            fn_gemv_q3_k: ctx.get_fn(mod_gemv, "gemv_q3_K_q8_1")?,
            fn_gemv_q3_k_b1: ctx.get_fn(mod_gemv, "gemv_q3_K_b1_q8_1")?,
            fn_gemv_q4_k: ctx.get_fn(mod_gemv, "gemv_q4_K_q8_1")?,
            fn_gemv_q4_k_b1: ctx.get_fn(mod_gemv, "gemv_q4_K_b1_q8_1")?,
            fn_gemv_q5_k: ctx.get_fn(mod_gemv, "gemv_q5_K_q8_1")?,
            fn_gemv_q5_k_b1: ctx.get_fn(mod_gemv, "gemv_q5_K_b1_q8_1")?,
            fn_gemv_q6_k: ctx.get_fn(mod_gemv, "gemv_q6_K_q8_1")?,
            fn_gemv_q6_k_b1: ctx.get_fn(mod_gemv, "gemv_q6_K_b1_q8_1")?,
            fn_gemv_f32: ctx.get_fn(mod_gemv, "gemv_f32")?,
            fn_gemv_f16: ctx.get_fn(mod_gemv, "gemv_f16")?,
            fn_gemv_bf16: ctx.get_fn(mod_gemv, "gemv_bf16")?,
            fn_gemv_bf16_b1: ctx.get_fn(mod_gemv, "gemv_bf16_b1")?,

            fn_rms_norm: ctx.get_fn(mod_ops, "rms_norm")?,
            fn_rms_norm_heads: ctx.get_fn(mod_ops, "rms_norm_heads")?,
            fn_rope_apply: ctx.get_fn(mod_ops, "rope_apply")?,
            fn_swiglu: ctx.get_fn(mod_ops, "swiglu_inplace")?,
            fn_swiglu_oai: ctx.get_fn(mod_ops, "swiglu_oai_inplace")?,
            fn_vec_add: ctx.get_fn(mod_ops, "vec_add_inplace")?,
            fn_vec_axpy: ctx.get_fn(mod_ops, "vec_axpy_inplace")?,
            fn_vec_zero: ctx.get_fn(mod_ops, "vec_zero")?,
            fn_lfm2_shortconv: ctx.get_fn(mod_ops, "lfm2_shortconv_step")?,
            fn_argmax: ctx.get_fn(mod_ops, "argmax_f32")?,
            fn_p0_keepalive: ctx.get_fn(mod_ops, "gpu_p0_keepalive")?,
            fn_signal_host_flag: ctx.get_fn(mod_ops, "signal_host_flag")?,
            fn_vec_add_if_flag: ctx.get_fn(mod_ops, "vec_add_if_flag")?,
            fn_qk_norm_rope_kv_update_f16: ctx.get_fn(mod_ops, "qk_norm_rope_kv_update_f16")?,
            fn_qk_norm_imrope_kv_update_f16: ctx.get_fn(mod_ops, "qk_norm_imrope_kv_update_f16")?,

            fn_kv_update_f16: ctx.get_fn(mod_attn, "kv_cache_update_f16")?,
            fn_gqa_attn_f16: ctx.get_fn(mod_attn, "gqa_attention_f16")?,
            fn_gqa_attn_prefill: ctx.get_fn(mod_attn, "gqa_attention_prefill")?,

            fn_q4_hc_init: ctx.get_fn(mod_qwen4, "qwen4_hc_init_repeat")?,
            fn_q4_hc_pre_norm: ctx.get_fn(mod_qwen4, "qwen4_hc_pre_norm_q8_1")?,
            fn_q4_hc_split_silu: ctx.get_fn(mod_qwen4, "qwen4_hc_split_silu_q8_1")?,
            fn_q4_hc_mix: ctx.get_fn(mod_qwen4, "qwen4_hc_mix_q8_1")?,
            fn_q4_hc_post_combine: ctx.get_fn(mod_qwen4, "qwen4_hc_post_combine")?,
            fn_q4_q_gate_deint: ctx.get_fn(mod_qwen4, "qwen4_q_gate_deinterleave")?,
            fn_q4_ssm_conv1d: ctx.get_fn(mod_qwen4, "qwen4_ssm_conv1d_silu")?,
            fn_q4_conv_commit: ctx.get_fn(mod_qwen4, "qwen4_conv_commit")?,
            fn_q4_gdn_step: ctx.get_fn(mod_qwen4, "qwen4_gated_delta_net_step")?,
            fn_q4_gdn_commit: ctx.get_fn(mod_qwen4, "qwen4_gated_delta_net_commit")?,
            fn_q4_ssm_norm_gate: ctx.get_fn(mod_qwen4, "qwen4_ssm_norm_gate_q8_1")?,
            fn_q4_ple_gate_norm: ctx.get_fn(mod_qwen4, "qwen4_ple_gate_norm")?,
            fn_q4_ple_conv_add: ctx.get_fn(mod_qwen4, "qwen4_ple_dilated_conv_add")?,
            fn_q4_shexp_gate_add: ctx.get_fn(mod_qwen4, "qwen4_shexp_gate_add")?,
            fn_q4_mtp_eh_concat: ctx.get_fn(mod_qwen4, "qwen4_mtp_eh_concat_q8_1")?,
            fn_q4_argmax_prob: ctx.get_fn(mod_qwen4, "qwen4_argmax_prob_f32")?,
            fn_q4_hc_stream_mean: ctx.get_fn(mod_qwen4, "qwen4_hc_stream_mean_pack")?,
            fn_df2_dyn_conv: ctx.get_fn(mod_qwen4, "dflash2_grouped_dyn_conv")?,
            fn_df2_topk16: ctx.get_fn(mod_qwen4, "dflash2_topk16_f32")?,
            fn_q4_exp_gemm_gather: ctx.get_fn(mod_qwen4, "qwen4_expert_gemm_gather")?,
            fn_q4_exp_gemm_down: ctx.get_fn(mod_qwen4, "qwen4_expert_gemm_down_scatter")?,

            fn_nc_hc_read_rms: ctx.get_fn(mod_nemochonk, "nemochonk_hc_read_rms_q8_1")?,
            fn_nc_hc_write: ctx.get_fn(mod_nemochonk, "nemochonk_hc_write")?,
            fn_nc_gdp_conv1d: ctx.get_fn(mod_nemochonk, "nemochonk_gdp_conv1d_silu")?,
            fn_nc_gdp_step: ctx.get_fn(mod_nemochonk, "nemochonk_gdp_step")?,
            fn_nc_gdp_commit: ctx.get_fn(mod_nemochonk, "nemochonk_gdp_commit")?,
            fn_nc_gdp_gate_norm: ctx.get_fn(mod_nemochonk, "nemochonk_gdp_gate_norm_q8_1")?,
            fn_nc_clamped_relu2: ctx.get_fn(mod_nemochonk, "nemochonk_clamped_relu2_q8_1")?,
            fn_nc_moe_up_mxfp4: ctx.get_fn(mod_nemochonk, "nemochonk_moe_up_act_mxfp4")?,
            fn_nc_moe_down_mxfp4: ctx.get_fn(mod_nemochonk, "nemochonk_moe_down_add_mxfp4")?,
            fn_nc_layer_norm: ctx.get_fn(mod_nemochonk, "nemochonk_layer_norm_q8_1")?,
            fn_nc_dsa_scores: ctx.get_fn(mod_nemochonk, "nemochonk_dsa_indexer_scores")?,
            fn_nc_dsa_mqa: ctx.get_fn(mod_nemochonk, "nemochonk_dsa_sparse_mqa_f16")?,
            fn_nc_mtp_eh_concat: ctx.get_fn(mod_nemochonk, "nemochonk_mtp_eh_concat_q8_1")?,
            fn_nc_exp_gemm_up_mxfp4: ctx.get_fn(mod_nemochonk, "nemochonk_expert_gemm_up_act_mxfp4")?,
            fn_nc_exp_gemm_down_mxfp4: ctx.get_fn(mod_nemochonk, "nemochonk_expert_gemm_down_scatter_mxfp4")?,

            fn_vis_gemm_f32: ctx.get_fn(mod_vision, "vision_gemm_f32")?,
            fn_vis_gemm_f16: ctx.get_fn(mod_vision, "vision_gemm_f16")?,
            fn_vis_gemm_bf16: ctx.get_fn(mod_vision, "vision_gemm_bf16")?,
            fn_vis_layer_norm: ctx.get_fn(mod_vision, "vision_layer_norm")?,
            fn_vis_rope_2d: ctx.get_fn(mod_vision, "vision_rope_2d")?,
            fn_vis_attn_full: ctx.get_fn(mod_vision, "vision_attn_full")?,
            fn_vis_gelu: ctx.get_fn(mod_vision, "vision_gelu_inplace")?,

            _mod_gemv: mod_gemv,
            _mod_ops: mod_ops,
            _mod_attn: mod_attn,
            _mod_qwen4: mod_qwen4,
            _mod_nemochonk: mod_nemochonk,
            _mod_vision: mod_vision,
        })
    }

    pub fn quantize_q8_1(
        &self,
        ctx: &CudaContext,
        x_f32: CuDevicePtr,
        y_q8_1: CuDevicePtr,
        k: i32,
        batch: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_x = x_f32;
        let mut p_y = y_q8_1;
        let mut p_k = k;
        let mut args: [*mut c_void; 3] = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_y as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_quantize_q8_1,
            ((k / 32) as u32, batch as u32, 1),
            (32, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn rms_norm_and_q8_1(
        &self,
        ctx: &CudaContext,
        x: CuDevicePtr,
        w: CuDevicePtr,
        out_f32: CuDevicePtr,
        out_q8: CuDevicePtr,
        dim: i32,
        eps: f32,
        batch: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_x = x;
        let mut p_w = w;
        let mut p_of = out_f32;
        let mut p_oq = out_q8;
        let mut p_d = dim;
        let mut p_e = eps;
        let mut args: [*mut c_void; 6] = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_of as *mut _ as *mut c_void,
            &mut p_oq as *mut _ as *mut c_void,
            &mut p_d as *mut _ as *mut c_void,
            &mut p_e as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_rms_norm_q8_1, (batch as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    pub fn swiglu_and_q8_1(
        &self,
        ctx: &CudaContext,
        gate: CuDevicePtr,
        up: CuDevicePtr,
        out_q8: CuDevicePtr,
        k: i32,
        batch: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_g = gate;
        let mut p_u = up;
        let mut p_o = out_q8;
        let mut p_k = k;
        let mut args: [*mut c_void; 4] = [
            &mut p_g as *mut _ as *mut c_void,
            &mut p_u as *mut _ as *mut c_void,
            &mut p_o as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_swiglu_q8_1, ((k / 32) as u32, batch as u32, 1), (32, 1, 1), 0, stream, &mut args)
    }

    pub fn embed_lookup(
        &self,
        ctx: &CudaContext,
        ty: GgmlType,
        table: CuDevicePtr,
        d_tok_id: CuDevicePtr,
        out: CuDevicePtr,
        dim: i32,
        stream: CuStream,
    ) -> Result<bool, String> {
        let func = match ty {
            GgmlType::Q4K => self.fn_embed_q4_k,
            GgmlType::Q6K => self.fn_embed_q6_k,
            GgmlType::Q8_0 => self.fn_embed_q8_0,
            GgmlType::Q4_0 => self.fn_embed_q4_0,
            GgmlType::Q5_0 => self.fn_embed_q5_0,
            _ => return Ok(false),
        };
        let mut p_t = table;
        let mut p_id = d_tok_id;
        let mut p_o = out;
        let mut p_d = dim;
        let mut args: [*mut c_void; 4] = [
            &mut p_t as *mut _ as *mut c_void,
            &mut p_id as *mut _ as *mut c_void,
            &mut p_o as *mut _ as *mut c_void,
            &mut p_d as *mut _ as *mut c_void,
        ];
        ctx.launch(func, (1, 1, 1), (256, 1, 1), 0, stream, &mut args)?;
        Ok(true)
    }

    pub fn gemv_gate_up_swiglu(
        &self,
        ctx: &CudaContext,
        ty: GgmlType,
        wg: CuDevicePtr,
        wu: CuDevicePtr,
        x_q8: CuDevicePtr,
        y: CuDevicePtr,
        n: i32,
        k: i32,
        batch: i32,
        stream: CuStream,
    ) -> Result<bool, String> {
        let func = match ty {
            GgmlType::Q4K => self.fn_gate_up_swiglu_q4_k,
            GgmlType::Q2K => self.fn_gate_up_swiglu_q2_k,
            GgmlType::Q4_0 => self.fn_gate_up_swiglu_q4_0,
            _ => return Ok(false),
        };
        let mut p_wg = wg;
        let mut p_wu = wu;
        let mut p_x = x_q8;
        let mut p_y = y;
        let mut p_n = n;
        let mut p_k = k;
        let mut args: [*mut c_void; 6] = [
            &mut p_wg as *mut _ as *mut c_void,
            &mut p_wu as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_y as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        ctx.launch(func, (((n + 3) / 4) as u32, batch as u32, 1), (128, 1, 1), 0, stream, &mut args)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_qkv_q4_k(
        &self,
        ctx: &CudaContext,
        wq: CuDevicePtr,
        wk: CuDevicePtr,
        wv: CuDevicePtr,
        bq: CuDevicePtr,
        bk: CuDevicePtr,
        bv: CuDevicePtr,
        x_q8: CuDevicePtr,
        q: CuDevicePtr,
        k_out: CuDevicePtr,
        v: CuDevicePtr,
        nq: i32,
        nk: i32,
        nv: i32,
        k: i32,
        batch: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_wq = wq; let mut p_wk = wk; let mut p_wv = wv;
        let mut p_bq = bq; let mut p_bk = bk; let mut p_bv = bv;
        let mut p_x = x_q8;
        let mut p_q = q; let mut p_ko = k_out; let mut p_v = v;
        let mut p_nq = nq; let mut p_nk = nk; let mut p_nv = nv; let mut p_k = k;
        let mut args: [*mut c_void; 14] = [
            &mut p_wq as *mut _ as *mut c_void,
            &mut p_wk as *mut _ as *mut c_void,
            &mut p_wv as *mut _ as *mut c_void,
            &mut p_bq as *mut _ as *mut c_void,
            &mut p_bk as *mut _ as *mut c_void,
            &mut p_bv as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_q as *mut _ as *mut c_void,
            &mut p_ko as *mut _ as *mut c_void,
            &mut p_v as *mut _ as *mut c_void,
            &mut p_nq as *mut _ as *mut c_void,
            &mut p_nk as *mut _ as *mut c_void,
            &mut p_nv as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        let tot = nq + nk + nv;
        ctx.launch(self.fn_qkv_q4_k, (((tot + 3) / 4) as u32, batch as u32, 1), (128, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_qkv_q6_k(
        &self,
        ctx: &CudaContext,
        wq: CuDevicePtr,
        wk: CuDevicePtr,
        wv: CuDevicePtr,
        bq: CuDevicePtr,
        bk: CuDevicePtr,
        bv: CuDevicePtr,
        x_q8: CuDevicePtr,
        q: CuDevicePtr,
        k_out: CuDevicePtr,
        v: CuDevicePtr,
        nq: i32,
        nk: i32,
        nv: i32,
        k: i32,
        batch: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_wq = wq; let mut p_wk = wk; let mut p_wv = wv;
        let mut p_bq = bq; let mut p_bk = bk; let mut p_bv = bv;
        let mut p_x = x_q8;
        let mut p_q = q; let mut p_ko = k_out; let mut p_v = v;
        let mut p_nq = nq; let mut p_nk = nk; let mut p_nv = nv; let mut p_k = k;
        let mut args: [*mut c_void; 14] = [
            &mut p_wq as *mut _ as *mut c_void,
            &mut p_wk as *mut _ as *mut c_void,
            &mut p_wv as *mut _ as *mut c_void,
            &mut p_bq as *mut _ as *mut c_void,
            &mut p_bk as *mut _ as *mut c_void,
            &mut p_bv as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_q as *mut _ as *mut c_void,
            &mut p_ko as *mut _ as *mut c_void,
            &mut p_v as *mut _ as *mut c_void,
            &mut p_nq as *mut _ as *mut c_void,
            &mut p_nk as *mut _ as *mut c_void,
            &mut p_nv as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        let tot = nq + nk + nv;
        ctx.launch(self.fn_qkv_q6_k, (((tot + 3) / 4) as u32, batch as u32, 1), (128, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_qkv_q8_0(
        &self,
        ctx: &CudaContext,
        wq: CuDevicePtr,
        wk: CuDevicePtr,
        wv: CuDevicePtr,
        bq: CuDevicePtr,
        bk: CuDevicePtr,
        bv: CuDevicePtr,
        x_q8: CuDevicePtr,
        q: CuDevicePtr,
        k_out: CuDevicePtr,
        v: CuDevicePtr,
        nq: i32,
        nk: i32,
        nv: i32,
        k: i32,
        batch: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_wq = wq; let mut p_wk = wk; let mut p_wv = wv;
        let mut p_bq = bq; let mut p_bk = bk; let mut p_bv = bv;
        let mut p_x = x_q8;
        let mut p_q = q; let mut p_ko = k_out; let mut p_v = v;
        let mut p_nq = nq; let mut p_nk = nk; let mut p_nv = nv; let mut p_k = k; let mut p_b = batch;
        let mut args: [*mut c_void; 15] = [
            &mut p_wq as *mut _ as *mut c_void,
            &mut p_wk as *mut _ as *mut c_void,
            &mut p_wv as *mut _ as *mut c_void,
            &mut p_bq as *mut _ as *mut c_void,
            &mut p_bk as *mut _ as *mut c_void,
            &mut p_bv as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_q as *mut _ as *mut c_void,
            &mut p_ko as *mut _ as *mut c_void,
            &mut p_v as *mut _ as *mut c_void,
            &mut p_nq as *mut _ as *mut c_void,
            &mut p_nk as *mut _ as *mut c_void,
            &mut p_nv as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_b as *mut _ as *mut c_void,
        ];
        let tot = nq + nk + nv;
        if batch == 1 {
            let mut args14: [*mut c_void; 14] = [
                &mut p_wq as *mut _ as *mut c_void,
                &mut p_wk as *mut _ as *mut c_void,
                &mut p_wv as *mut _ as *mut c_void,
                &mut p_bq as *mut _ as *mut c_void,
                &mut p_bk as *mut _ as *mut c_void,
                &mut p_bv as *mut _ as *mut c_void,
                &mut p_x as *mut _ as *mut c_void,
                &mut p_q as *mut _ as *mut c_void,
                &mut p_ko as *mut _ as *mut c_void,
                &mut p_v as *mut _ as *mut c_void,
                &mut p_nq as *mut _ as *mut c_void,
                &mut p_nk as *mut _ as *mut c_void,
                &mut p_nv as *mut _ as *mut c_void,
                &mut p_k as *mut _ as *mut c_void,
            ];
            return ctx.launch(self.fn_qkv_q8_0_b1, (((tot + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut args14);
        }
        let grid_y = ((batch + 7) / 8) as u32;
        ctx.launch(self.fn_qkv_q8_0, (((tot + 3) / 4) as u32, grid_y, 1), (128, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_indirect_gate_up(
        &self,
        ctx: &CudaContext,
        ty: GgmlType,
        ctrl_dev_ptr: CuDevicePtr,
        x_q8: CuDevicePtr,
        gate_out: CuDevicePtr,
        up_out: CuDevicePtr,
        n: i32,
        k: i32,
        max_jobs: u32,
        stream: CuStream,
    ) -> Result<bool, String> {
        let func = match ty {
            GgmlType::Q2K => self.fn_moe_ind_gu_q2_k,
            GgmlType::Q4K => self.fn_moe_ind_gu_q4_k,
            GgmlType::Q5K => self.fn_moe_ind_gu_q5_k,
            GgmlType::Q6K => self.fn_moe_ind_gu_q6_k,
            GgmlType::Q8_0 => self.fn_moe_ind_gu_q8_0,
            _ => return Ok(false),
        };
        let mut p_c = ctrl_dev_ptr;
        let mut p_x = x_q8;
        let mut p_g = gate_out;
        let mut p_u = up_out;
        let mut p_n = n;
        let mut p_k = k;
        let mut kargs: [*mut c_void; 6] = [
            &mut p_c as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_g as *mut _ as *mut c_void,
            &mut p_u as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        ctx.launch(func, (((n + 3) / 4) as u32, max_jobs, 2), (128, 1, 1), 0, stream, &mut kargs)?;
        Ok(true)
    }

    pub fn swiglu_and_q8_1_indirect(
        &self,
        ctx: &CudaContext,
        ctrl_dev_ptr: CuDevicePtr,
        gate: CuDevicePtr,
        up: CuDevicePtr,
        out_q8: CuDevicePtr,
        k: i32,
        max_jobs: u32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_c = ctrl_dev_ptr;
        let mut p_g = gate;
        let mut p_u = up;
        let mut p_o = out_q8;
        let mut p_k = k;
        let mut args: [*mut c_void; 5] = [
            &mut p_c as *mut _ as *mut c_void,
            &mut p_g as *mut _ as *mut c_void,
            &mut p_u as *mut _ as *mut c_void,
            &mut p_o as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_swiglu_q8_1_indirect, ((k / 32) as u32, max_jobs, 1), (32, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_indirect_down_add(
        &self,
        ctx: &CudaContext,
        ty: GgmlType,
        ctrl_dev_ptr: CuDevicePtr,
        mid_q8: CuDevicePtr,
        x_res: CuDevicePtr,
        n: i32,
        k: i32,
        batch_b: u32,
        stream: CuStream,
    ) -> Result<bool, String> {
        let func = match ty {
            GgmlType::Q2K => self.fn_moe_ind_down_q2_k,
            GgmlType::Q3K => self.fn_moe_ind_down_q3_k,
            GgmlType::Q4K => self.fn_moe_ind_down_q4_k,
            GgmlType::Q5K => self.fn_moe_ind_down_q5_k,
            GgmlType::Q6K => self.fn_moe_ind_down_q6_k,
            GgmlType::Q8_0 => self.fn_moe_ind_down_q8_0,
            _ => return Ok(false),
        };
        let mut p_c = ctrl_dev_ptr;
        let mut p_m = mid_q8;
        let mut p_x = x_res;
        let mut p_n = n;
        let mut p_k = k;
        let mut kargs: [*mut c_void; 5] = [
            &mut p_c as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        ctx.launch(func, (((n + 3) / 4) as u32, batch_b, 1), (128, 1, 1), 0, stream, &mut kargs)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_gate_up_dual_q4_k_b1(
        &self,
        ctx: &CudaContext,
        wg: CuDevicePtr,
        wu: CuDevicePtr,
        x_q8: CuDevicePtr,
        gate_out: CuDevicePtr,
        up_out: CuDevicePtr,
        n: i32,
        k: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_wg = wg;
        let mut p_wu = wu;
        let mut p_x = x_q8;
        let mut p_g = gate_out;
        let mut p_u = up_out;
        let mut p_n = n;
        let mut p_k = k;
        let mut args: [*mut c_void; 7] = [
            &mut p_wg as *mut _ as *mut c_void,
            &mut p_wu as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_g as *mut _ as *mut c_void,
            &mut p_u as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_gate_up_dual_q4_k_b1, (((2 * n + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_gate_up_dual_q8_0_b1(
        &self,
        ctx: &CudaContext,
        wg: CuDevicePtr,
        wu: CuDevicePtr,
        x_q8: CuDevicePtr,
        gate_out: CuDevicePtr,
        up_out: CuDevicePtr,
        n: i32,
        k: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_wg = wg;
        let mut p_wu = wu;
        let mut p_x = x_q8;
        let mut p_g = gate_out;
        let mut p_u = up_out;
        let mut p_n = n;
        let mut p_k = k;
        let mut args: [*mut c_void; 7] = [
            &mut p_wg as *mut _ as *mut c_void,
            &mut p_wu as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_g as *mut _ as *mut c_void,
            &mut p_u as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_gate_up_dual_q8_0_b1, (((2 * n + 7) / 8) as u32, 1, 1), (128, 1, 1), 0, stream, &mut args)
    }

    pub fn moe_batch_gate_up(
        &self,
        ctx: &CudaContext,
        ty: GgmlType,
        mut args_pod: MoeGateUpArgs16,
        x_q8: CuDevicePtr,
        gate_out: CuDevicePtr,
        up_out: CuDevicePtr,
        n: i32,
        k: i32,
        stream: CuStream,
    ) -> Result<bool, String> {
        let func = match ty {
            GgmlType::Q2K => self.fn_moe_gu_q2_k,
            GgmlType::Q4K => self.fn_moe_gu_q4_k,
            GgmlType::Q5K => self.fn_moe_gu_q5_k,
            GgmlType::Q6K => self.fn_moe_gu_q6_k,
            GgmlType::Q8_0 => self.fn_moe_gu_q8_0,
            _ => return Ok(false),
        };
        let mut p_x = x_q8;
        let mut p_g = gate_out;
        let mut p_u = up_out;
        let mut p_n = n;
        let mut p_k = k;
        let mut kargs: [*mut c_void; 6] = [
            &mut args_pod as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_g as *mut _ as *mut c_void,
            &mut p_u as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        ctx.launch(
            func,
            (((n + 3) / 4) as u32, args_pod.n_jobs as u32, 2),
            (128, 1, 1),
            0,
            stream,
            &mut kargs,
        )?;
        Ok(true)
    }

    pub fn moe_batch_down_add(
        &self,
        ctx: &CudaContext,
        ty: GgmlType,
        mut args_pod: MoeDownArgs16,
        mid_q8: CuDevicePtr,
        x_res: CuDevicePtr,
        n: i32,
        k: i32,
        stream: CuStream,
    ) -> Result<bool, String> {
        let func = match ty {
            GgmlType::Q2K => self.fn_moe_down_q2_k,
            GgmlType::Q3K => self.fn_moe_down_q3_k,
            GgmlType::Q4K => self.fn_moe_down_q4_k,
            GgmlType::Q5K => self.fn_moe_down_q5_k,
            GgmlType::Q6K => self.fn_moe_down_q6_k,
            GgmlType::Q8_0 => self.fn_moe_down_q8_0,
            _ => return Ok(false),
        };
        let mut p_m = mid_q8;
        let mut p_x = x_res;
        let mut p_n = n;
        let mut p_k = k;
        let mut kargs: [*mut c_void; 5] = [
            &mut args_pod as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_x as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        ctx.launch(
            func,
            (((n + 3) / 4) as u32, args_pod.batch_b as u32, 1),
            (128, 1, 1),
            0,
            stream,
            &mut kargs,
        )?;
        Ok(true)
    }

    /// Launch fused quantized GEMV / batched GEMM:
    /// Y[b, row] = dot(W[row], X[b]) + bias[row]  (or += when `add_to_y == 1`)
    pub fn gemv(
        &self,
        ctx: &CudaContext,
        ty: GgmlType,
        w_ptr: CuDevicePtr,
        x_f32_ptr: CuDevicePtr,
        x_q8_1_ptr: CuDevicePtr,
        y_ptr: CuDevicePtr,
        bias_ptr: CuDevicePtr,
        n: i32,
        k: i32,
        batch: i32,
        add_to_y: bool,
        stream: CuStream,
    ) -> Result<(), String> {
        let (func, x_ptr) = match ty {
            GgmlType::Q4_0 => (self.fn_gemv_q4_0, x_q8_1_ptr),
            GgmlType::Q5_0 => (self.fn_gemv_q5_0, x_q8_1_ptr),
            GgmlType::Q8_0 => (self.fn_gemv_q8_0, x_q8_1_ptr),
            GgmlType::Q2K => (self.fn_gemv_q2_k, x_q8_1_ptr),
            GgmlType::Q3K => (self.fn_gemv_q3_k, x_q8_1_ptr),
            GgmlType::Q4K => (self.fn_gemv_q4_k, x_q8_1_ptr),
            GgmlType::Q5K => (self.fn_gemv_q5_k, x_q8_1_ptr),
            GgmlType::Q6K => (self.fn_gemv_q6_k, x_q8_1_ptr),
            GgmlType::MXFP4 => (self.fn_gemv_mxfp4, x_f32_ptr),
            GgmlType::F32 => (self.fn_gemv_f32, x_f32_ptr),
            GgmlType::F16 => (self.fn_gemv_f16, x_f32_ptr),
            GgmlType::BF16 => (self.fn_gemv_bf16, x_f32_ptr),
        };
        let mut p_w = w_ptr;
        let mut p_y = y_ptr;
        let mut p_b = bias_ptr;
        let mut p_n = n;
        let mut p_k = k;
        let mut p_add: i32 = if add_to_y { 1 } else { 0 };
        if batch == 1 {
            if let Some((b1_fn, rows_per_blk)) = match ty {
                GgmlType::Q4K => Some((self.fn_gemv_q4_k_b1, 4)),
                GgmlType::Q5K => Some((self.fn_gemv_q5_k_b1, 8)),
                GgmlType::Q6K => Some((self.fn_gemv_q6_k_b1, 4)),
                GgmlType::Q8_0 => Some((self.fn_gemv_q8_0_b1, 8)),
                GgmlType::Q2K => Some((self.fn_gemv_q2_k_b1, 4)),
                GgmlType::Q3K => Some((self.fn_gemv_q3_k_b1, 4)),
                GgmlType::BF16 => Some((self.fn_gemv_bf16_b1, 8)),
                _ => None,
            } {
                let mut p_x = x_ptr;
                let mut args: [*mut c_void; 7] = [
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_y as *mut _ as *mut c_void,
                    &mut p_b as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_k as *mut _ as *mut c_void,
                    &mut p_add as *mut _ as *mut c_void,
                ];
                let grid_x = ((n + rows_per_blk - 1) / rows_per_blk) as u32;
                return ctx.launch(b1_fn, (grid_x, 1, 1), (128, 1, 1), 0, stream, &mut args);
            }
        }
        let mut p_x = x_ptr;
        let grid_x = ((n + 3) / 4) as u32;
        if matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q8_0 | GgmlType::BF16) {
            let mut p_batch = batch;
            let mut args: [*mut c_void; 8] = [
                &mut p_w as *mut _ as *mut c_void,
                &mut p_x as *mut _ as *mut c_void,
                &mut p_y as *mut _ as *mut c_void,
                &mut p_b as *mut _ as *mut c_void,
                &mut p_n as *mut _ as *mut c_void,
                &mut p_k as *mut _ as *mut c_void,
                &mut p_add as *mut _ as *mut c_void,
                &mut p_batch as *mut _ as *mut c_void,
            ];
            let grid_y = ((batch + 7) / 8) as u32;
            ctx.launch(func, (grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut args)
        } else {
            let mut args: [*mut c_void; 7] = [
                &mut p_w as *mut _ as *mut c_void,
                &mut p_x as *mut _ as *mut c_void,
                &mut p_y as *mut _ as *mut c_void,
                &mut p_b as *mut _ as *mut c_void,
                &mut p_n as *mut _ as *mut c_void,
                &mut p_k as *mut _ as *mut c_void,
                &mut p_add as *mut _ as *mut c_void,
            ];
            ctx.launch(func, (grid_x, batch as u32, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn rms_norm(
        &self,
        ctx: &CudaContext,
        x: CuDevicePtr,
        w: CuDevicePtr,
        out: CuDevicePtr,
        dim: i32,
        eps: f32,
        batch: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_x = x;
        let mut p_w = w;
        let mut p_o = out;
        let mut p_d = dim;
        let mut p_e = eps;
        let mut args: [*mut c_void; 5] = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_o as *mut _ as *mut c_void,
            &mut p_d as *mut _ as *mut c_void,
            &mut p_e as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_rms_norm, (batch as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    pub fn rms_norm_heads(
        &self,
        ctx: &CudaContext,
        x: CuDevicePtr,
        w: CuDevicePtr,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
        batch: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_x = x;
        let mut p_w = w;
        let mut p_nh = n_heads;
        let mut p_hd = head_dim;
        let mut p_e = eps;
        let mut args: [*mut c_void; 5] = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_nh as *mut _ as *mut c_void,
            &mut p_hd as *mut _ as *mut c_void,
            &mut p_e as *mut _ as *mut c_void,
        ];
        let blk = if head_dim <= 64 { 64 } else { 128 };
        ctx.launch(
            self.fn_rms_norm_heads,
            (n_heads as u32, batch as u32, 1),
            (blk, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        ctx: &CudaContext,
        q: CuDevicePtr,
        k: CuDevicePtr,
        n_q_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        start_pos: i32,
        d_pos_ptr: CuDevicePtr,
        batch: i32,
        freq_base: f32,
        freq_scale: f32,
        yarn_ext_factor: f32,
        yarn_attn_factor: f32,
        yarn_beta_fast: f32,
        yarn_beta_slow: f32,
        orig_ctx: i32,
        mode: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_q = q;
        let mut p_k = k;
        let mut p_nq = n_q_heads;
        let mut p_nkv = n_kv_heads;
        let mut p_hd = head_dim;
        let mut p_sp = start_pos;
        let mut p_dp = d_pos_ptr;
        let mut p_fb = freq_base;
        let mut p_fs = freq_scale;
        let mut p_ye = yarn_ext_factor;
        let mut p_ya = yarn_attn_factor;
        let mut p_bf = yarn_beta_fast;
        let mut p_bs = yarn_beta_slow;
        let mut p_oc = orig_ctx;
        let mut p_m = mode;
        let mut args: [*mut c_void; 15] = [
            &mut p_q as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_nq as *mut _ as *mut c_void,
            &mut p_nkv as *mut _ as *mut c_void,
            &mut p_hd as *mut _ as *mut c_void,
            &mut p_sp as *mut _ as *mut c_void,
            &mut p_dp as *mut _ as *mut c_void,
            &mut p_fb as *mut _ as *mut c_void,
            &mut p_fs as *mut _ as *mut c_void,
            &mut p_ye as *mut _ as *mut c_void,
            &mut p_ya as *mut _ as *mut c_void,
            &mut p_bf as *mut _ as *mut c_void,
            &mut p_bs as *mut _ as *mut c_void,
            &mut p_oc as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_rope_apply,
            ((n_q_heads + n_kv_heads) as u32, batch as u32, 1),
            ((head_dim / 2) as u32, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn swiglu(
        &self,
        ctx: &CudaContext,
        gate: CuDevicePtr,
        up: CuDevicePtr,
        total_elems: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_g = gate;
        let mut p_u = up;
        let mut p_n = total_elems;
        let mut args: [*mut c_void; 3] = [
            &mut p_g as *mut _ as *mut c_void,
            &mut p_u as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_swiglu,
            (((total_elems + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn swiglu_oai(
        &self,
        ctx: &CudaContext,
        gate: CuDevicePtr,
        up: CuDevicePtr,
        total_elems: i32,
        alpha: f32,
        limit: f32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_g = gate;
        let mut p_u = up;
        let mut p_n = total_elems;
        let mut p_a = alpha;
        let mut p_l = limit;
        let mut args: [*mut c_void; 5] = [
            &mut p_g as *mut _ as *mut c_void,
            &mut p_u as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_a as *mut _ as *mut c_void,
            &mut p_l as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_swiglu_oai,
            (((total_elems + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn vec_add(
        &self,
        ctx: &CudaContext,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        n: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_d = dst;
        let mut p_s = src;
        let mut p_n = n;
        let mut args: [*mut c_void; 3] = [
            &mut p_d as *mut _ as *mut c_void,
            &mut p_s as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_vec_add,
            (((n + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn vec_axpy(
        &self,
        ctx: &CudaContext,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        alpha: f32,
        n: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_d = dst;
        let mut p_s = src;
        let mut p_a = alpha;
        let mut p_n = n;
        let mut args: [*mut c_void; 4] = [
            &mut p_d as *mut _ as *mut c_void,
            &mut p_s as *mut _ as *mut c_void,
            &mut p_a as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_vec_axpy,
            (((n + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn vec_zero(
        &self,
        ctx: &CudaContext,
        dst: CuDevicePtr,
        n: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_d = dst;
        let mut p_n = n;
        let mut args: [*mut c_void; 2] = [
            &mut p_d as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_vec_zero,
            (((n + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_update_f16(
        &self,
        ctx: &CudaContext,
        k_in: CuDevicePtr,
        v_in: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        n_kv_heads: i32,
        head_dim: i32,
        start_pos: i32,
        d_pos_ptr: CuDevicePtr,
        max_seq: i32,
        batch: i32,
        k_type: i32,
        v_type: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_ki = k_in;
        let mut p_vi = v_in;
        let mut p_kc = k_cache;
        let mut p_vc = v_cache;
        let mut p_nkv = n_kv_heads;
        let mut p_hd = head_dim;
        let mut p_sp = start_pos;
        let mut p_dp = d_pos_ptr;
        let mut p_ms = max_seq;
        let mut p_kt = k_type;
        let mut p_vt = v_type;
        let mut args: [*mut c_void; 11] = [
            &mut p_ki as *mut _ as *mut c_void,
            &mut p_vi as *mut _ as *mut c_void,
            &mut p_kc as *mut _ as *mut c_void,
            &mut p_vc as *mut _ as *mut c_void,
            &mut p_nkv as *mut _ as *mut c_void,
            &mut p_hd as *mut _ as *mut c_void,
            &mut p_sp as *mut _ as *mut c_void,
            &mut p_dp as *mut _ as *mut c_void,
            &mut p_ms as *mut _ as *mut c_void,
            &mut p_kt as *mut _ as *mut c_void,
            &mut p_vt as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_kv_update_f16,
            (n_kv_heads as u32, batch as u32, 1),
            (head_dim as u32, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attention_f16(
        &self,
        ctx: &CudaContext,
        q: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        sinks: CuDevicePtr,
        out_gate: CuDevicePtr,
        out: CuDevicePtr,
        out_q8: CuDevicePtr,
        n_q_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        start_pos: i32,
        d_pos_ptr: CuDevicePtr,
        window_size: i32,
        scale: f32,
        batch: i32,
        k_type: i32,
        v_type: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_q = q;
        let mut p_kc = k_cache;
        let mut p_vc = v_cache;
        let mut p_sk = sinks;
        let mut p_og = out_gate;
        let mut p_o = out;
        let mut p_oq = out_q8;
        let mut p_nq = n_q_heads;
        let mut p_nkv = n_kv_heads;
        let mut p_hd = head_dim;
        let mut p_sp = start_pos;
        let mut p_dp = d_pos_ptr;
        let mut p_ws = window_size;
        let mut p_sc = scale;
        let mut p_kt = k_type;
        let mut p_vt = v_type;
        // FlashAttention-2 16-query tiled prefill path: 16x fewer KV cache reads during long prefill!
        if batch >= 8 && d_pos_ptr == 0 && (head_dim & 31) == 0 && head_dim <= 256 {
            let mut p_b = batch;
            let mut args_pf: [*mut c_void; 16] = [
                &mut p_q as *mut _ as *mut c_void,
                &mut p_kc as *mut _ as *mut c_void,
                &mut p_vc as *mut _ as *mut c_void,
                &mut p_sk as *mut _ as *mut c_void,
                &mut p_og as *mut _ as *mut c_void,
                &mut p_o as *mut _ as *mut c_void,
                &mut p_oq as *mut _ as *mut c_void,
                &mut p_nq as *mut _ as *mut c_void,
                &mut p_nkv as *mut _ as *mut c_void,
                &mut p_hd as *mut _ as *mut c_void,
                &mut p_sp as *mut _ as *mut c_void,
                &mut p_b as *mut _ as *mut c_void,
                &mut p_ws as *mut _ as *mut c_void,
                &mut p_sc as *mut _ as *mut c_void,
                &mut p_kt as *mut _ as *mut c_void,
                &mut p_vt as *mut _ as *mut c_void,
            ];
            let kv_group = (n_q_heads / n_kv_heads).max(1);
            let grid_y = ((batch * kv_group + 15) / 16) as u32;
            return ctx.launch(
                self.fn_gqa_attn_prefill,
                (n_kv_heads as u32, grid_y, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args_pf,
            );
        }
        let mut args: [*mut c_void; 16] = [
            &mut p_q as *mut _ as *mut c_void,
            &mut p_kc as *mut _ as *mut c_void,
            &mut p_vc as *mut _ as *mut c_void,
            &mut p_sk as *mut _ as *mut c_void,
            &mut p_og as *mut _ as *mut c_void,
            &mut p_o as *mut _ as *mut c_void,
            &mut p_oq as *mut _ as *mut c_void,
            &mut p_nq as *mut _ as *mut c_void,
            &mut p_nkv as *mut _ as *mut c_void,
            &mut p_hd as *mut _ as *mut c_void,
            &mut p_sp as *mut _ as *mut c_void,
            &mut p_dp as *mut _ as *mut c_void,
            &mut p_ws as *mut _ as *mut c_void,
            &mut p_sc as *mut _ as *mut c_void,
            &mut p_kt as *mut _ as *mut c_void,
            &mut p_vt as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_gqa_attn_f16,
            (n_q_heads as u32, batch as u32, 1),
            (128, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_kv_update_f16(
        &self,
        ctx: &CudaContext,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        q_norm_w: CuDevicePtr,
        k_norm_w: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        n_q_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        rope_dim: i32,
        eps: f32,
        start_pos: i32,
        d_pos_ptr: CuDevicePtr,
        max_seq: i32,
        batch: i32,
        freq_base: f32,
        freq_scale: f32,
        yarn_ext_factor: f32,
        yarn_attn_factor: f32,
        yarn_beta_fast: f32,
        yarn_beta_slow: f32,
        orig_ctx: i32,
        mode: i32,
        k_type: i32,
        v_type: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_q = q;
        let mut p_k = k;
        let mut p_v = v;
        let mut p_qn = q_norm_w;
        let mut p_kn = k_norm_w;
        let mut p_kc = k_cache;
        let mut p_vc = v_cache;
        let mut p_nq = n_q_heads;
        let mut p_nkv = n_kv_heads;
        let mut p_hd = head_dim;
        let mut p_rd = rope_dim;
        let mut p_eps = eps;
        let mut p_sp = start_pos;
        let mut p_dp = d_pos_ptr;
        let mut p_ms = max_seq;
        let mut p_fb = freq_base;
        let mut p_fs = freq_scale;
        let mut p_ye = yarn_ext_factor;
        let mut p_ya = yarn_attn_factor;
        let mut p_bf = yarn_beta_fast;
        let mut p_bs = yarn_beta_slow;
        let mut p_oc = orig_ctx;
        let mut p_m = mode;
        let mut p_kt = k_type;
        let mut p_vt = v_type;
        let mut args: [*mut c_void; 25] = [
            &mut p_q as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_v as *mut _ as *mut c_void,
            &mut p_qn as *mut _ as *mut c_void,
            &mut p_kn as *mut _ as *mut c_void,
            &mut p_kc as *mut _ as *mut c_void,
            &mut p_vc as *mut _ as *mut c_void,
            &mut p_nq as *mut _ as *mut c_void,
            &mut p_nkv as *mut _ as *mut c_void,
            &mut p_hd as *mut _ as *mut c_void,
            &mut p_rd as *mut _ as *mut c_void,
            &mut p_eps as *mut _ as *mut c_void,
            &mut p_sp as *mut _ as *mut c_void,
            &mut p_dp as *mut _ as *mut c_void,
            &mut p_ms as *mut _ as *mut c_void,
            &mut p_fb as *mut _ as *mut c_void,
            &mut p_fs as *mut _ as *mut c_void,
            &mut p_ye as *mut _ as *mut c_void,
            &mut p_ya as *mut _ as *mut c_void,
            &mut p_bf as *mut _ as *mut c_void,
            &mut p_bs as *mut _ as *mut c_void,
            &mut p_oc as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_kt as *mut _ as *mut c_void,
            &mut p_vt as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_qk_norm_rope_kv_update_f16,
            ((n_q_heads + n_kv_heads) as u32, batch as u32, 1),
            (head_dim as u32, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn signal_host_flag(
        &self,
        ctx: &CudaContext,
        host_flag_dev: CuDevicePtr,
        target_val_dev: CuDevicePtr,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_f = host_flag_dev;
        let mut p_t = target_val_dev;
        let mut args: [*mut c_void; 2] = [
            &mut p_f as *mut _ as *mut c_void,
            &mut p_t as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_signal_host_flag, (1, 1, 1), (1, 1, 1), 0, stream, &mut args)
    }

    pub fn vec_add_if_flag(
        &self,
        ctx: &CudaContext,
        x: CuDevicePtr,
        mapped_delta_dev: CuDevicePtr,
        mapped_flag_dev: CuDevicePtr,
        n: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_x = x;
        let mut p_d = mapped_delta_dev;
        let mut p_f = mapped_flag_dev;
        let mut p_n = n;
        let mut args: [*mut c_void; 4] = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_d as *mut _ as *mut c_void,
            &mut p_f as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_vec_add_if_flag,
            (((n + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn lfm2_shortconv(
        &self,
        ctx: &CudaContext,
        in_proj_out: CuDevicePtr,
        conv_weight: CuDevicePtr,
        conv_state: CuDevicePtr,
        out: CuDevicePtr,
        d: i32,
        l_cache: i32,
        batch: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_in = in_proj_out;
        let mut p_w = conv_weight;
        let mut p_st = conv_state;
        let mut p_o = out;
        let mut p_d = d;
        let mut p_lc = l_cache;
        let mut p_b = batch;
        let mut args: [*mut c_void; 7] = [
            &mut p_in as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_st as *mut _ as *mut c_void,
            &mut p_o as *mut _ as *mut c_void,
            &mut p_d as *mut _ as *mut c_void,
            &mut p_lc as *mut _ as *mut c_void,
            &mut p_b as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_lfm2_shortconv,
            (((d + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn argmax(
        &self,
        ctx: &CudaContext,
        logits: CuDevicePtr,
        out_idx: CuDevicePtr,
        n: i32,
        batch: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_l = logits;
        let mut p_o = out_idx;
        let mut p_n = n;
        let mut args: [*mut c_void; 3] = [
            &mut p_l as *mut _ as *mut c_void,
            &mut p_o as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_argmax, (batch as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    pub fn p0_keepalive(
        &self,
        ctx: &CudaContext,
        sink: CuDevicePtr,
        iters: i32,
        blocks: u32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut p_s = sink;
        let mut p_i = iters;
        let mut args: [*mut c_void; 2] = [
            &mut p_s as *mut _ as *mut c_void,
            &mut p_i as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_p0_keepalive, (blocks, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    // =========================================================================
    // Qwen4-35B-A3B (`qwen4exp`) Kernels: Hyper-Connections, GDN, PLE, MTP
    // =========================================================================
    pub fn q4_hc_init(
        &self, ctx: &CudaContext, emb: CuDevicePtr, res_hc: CuDevicePtr, d: i32, hc: i32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = emb; let mut a1 = res_hc; let mut a2 = d; let mut a3 = hc; let mut a4 = batch;
        let mut args: [*mut c_void; 5] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void, &mut a4 as *mut _ as *mut c_void,
        ];
        let tot = (batch * hc * d) as u32;
        ctx.launch(self.fn_q4_hc_init, ((tot + 255) / 256, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_hc_pre_norm_q8_1(
        &self, ctx: &CudaContext, res_hc: CuDevicePtr, w_norm: CuDevicePtr, xn_f32: CuDevicePtr, xn_q8: CuDevicePtr,
        d: i32, hc: i32, eps: f32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = res_hc; let mut a1 = w_norm; let mut a2 = xn_f32; let mut a3 = xn_q8;
        let mut a4 = d; let mut a5 = hc; let mut a6 = eps;
        let mut args: [*mut c_void; 7] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void, &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void, &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_q4_hc_pre_norm, (hc as u32, batch as u32, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_hc_split_silu_q8_1(
        &self, ctx: &CudaContext, lo_inject: CuDevicePtr, lo_f32: CuDevicePtr, lo_q8: CuDevicePtr, inject_out: CuDevicePtr,
        hc_lr: i32, hc: i32, has_inject: bool, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = lo_inject; let mut a1 = lo_f32; let mut a2 = lo_q8; let mut a3 = inject_out;
        let mut a4 = hc_lr; let mut a5 = hc; let mut a6: i32 = if has_inject { 1 } else { 0 };
        let mut args: [*mut c_void; 7] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void, &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void, &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_q4_hc_split_silu, (batch as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_hc_mix_q8_1(
        &self, ctx: &CudaContext, xn: CuDevicePtr, gate: CuDevicePtr, mixed_f32: CuDevicePtr, mixed_q8: CuDevicePtr,
        d: i32, hc: i32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = xn; let mut a1 = gate; let mut a2 = mixed_f32; let mut a3 = mixed_q8;
        let mut a4 = d; let mut a5 = hc;
        let mut args: [*mut c_void; 6] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void, &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void, &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_q4_hc_mix, (((d + 255) / 256) as u32, batch as u32, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_hc_post_combine(
        &self, ctx: &CudaContext, res_hc: CuDevicePtr, block_out: CuDevicePtr, inject: CuDevicePtr,
        d: i32, hc: i32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = res_hc; let mut a1 = block_out; let mut a2 = inject;
        let mut a3 = d; let mut a4 = hc; let mut a5 = batch;
        let mut args: [*mut c_void; 6] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void, &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void, &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
        ];
        let tot = (batch * hc * d) as u32;
        ctx.launch(self.fn_q4_hc_post_combine, ((tot + 255) / 256, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_q_gate_deinterleave(
        &self, ctx: &CudaContext, q_full: CuDevicePtr, q_out: CuDevicePtr, gate_out: CuDevicePtr,
        h: i32, hd: i32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = q_full; let mut a1 = q_out; let mut a2 = gate_out;
        let mut a3 = h; let mut a4 = hd; let mut a5 = batch;
        let mut args: [*mut c_void; 6] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void, &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void, &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
        ];
        let tot = (batch * h * hd) as u32;
        ctx.launch(self.fn_q4_q_gate_deint, ((tot + 255) / 256, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_ssm_conv1d_silu(
        &self, ctx: &CudaContext, qkv_z: CuDevicePtr, conv_w: CuDevicePtr, conv_state: CuDevicePtr,
        pending_buf: CuDevicePtr, conv_out: CuDevicePtr, c: i32, qkvz_stride: i32, batch: i32, commit: bool, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = qkv_z; let mut a1 = conv_w; let mut a2 = conv_state; let mut a3 = pending_buf;
        let mut a4 = conv_out; let mut a5 = c; let mut a6 = qkvz_stride; let mut a7 = batch;
        let mut a8: i32 = if commit { 1 } else { 0 };
        let mut args: [*mut c_void; 9] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void, &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void, &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void, &mut a8 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_q4_ssm_conv1d, (((c + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    pub fn q4_conv_commit(
        &self, ctx: &CudaContext, conv_state: CuDevicePtr, pending_buf: CuDevicePtr,
        n_accepted: i32, hist: i32, c: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = conv_state; let mut a1 = pending_buf; let mut a2 = n_accepted; let mut a3 = hist; let mut a4 = c;
        let mut args: [*mut c_void; 5] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void, &mut a4 as *mut _ as *mut c_void,
        ];
        let tot = (hist * c) as u32;
        ctx.launch(self.fn_q4_conv_commit, ((tot + 255) / 256, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_gated_delta_net_step(
        &self, ctx: &CudaContext, conv_out: CuDevicePtr, ba: CuDevicePtr, ssm_dt: CuDevicePtr, ssm_a: CuDevicePtr,
        state: CuDevicePtr, pend_k: CuDevicePtr, pend_v: CuDevicePtr, pend_gb: CuDevicePtr, out: CuDevicePtr,
        h_k: i32, h_v: i32, batch: i32, eps: f32, commit: bool, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = conv_out; let mut a1 = ba; let mut a2 = ssm_dt; let mut a3 = ssm_a;
        let mut a4 = state; let mut a5 = pend_k; let mut a6 = pend_v; let mut a7 = pend_gb;
        let mut a8 = out; let mut a9 = h_k; let mut a10 = h_v; let mut a11 = batch; let mut a12 = eps;
        let mut a13: i32 = if commit { 1 } else { 0 };
        let mut args: [*mut c_void; 14] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void, &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void, &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void, &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void, &mut a10 as *mut _ as *mut c_void, &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void, &mut a13 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_q4_gdn_step, (h_v as u32, 1, 8), (32, 4, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_gated_delta_net_commit(
        &self, ctx: &CudaContext, state: CuDevicePtr, pend_k: CuDevicePtr, pend_v: CuDevicePtr, pend_gb: CuDevicePtr,
        h_k: i32, h_v: i32, n_accepted: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = state; let mut a1 = pend_k; let mut a2 = pend_v; let mut a3 = pend_gb;
        let mut a4 = h_k; let mut a5 = h_v; let mut a6 = n_accepted;
        let mut args: [*mut c_void; 7] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void, &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void, &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_q4_gdn_commit, (h_v as u32, 1, 8), (32, 4, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_ssm_norm_gate_q8_1(
        &self, ctx: &CudaContext, gdn_out: CuDevicePtr, ssm_norm: CuDevicePtr, qkv_z: CuDevicePtr,
        out_f32: CuDevicePtr, out_q8: CuDevicePtr, h_v: i32, qkvz_stride: i32, z_offset: i32,
        eps: f32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = gdn_out; let mut a1 = ssm_norm; let mut a2 = qkv_z; let mut a3 = out_f32;
        let mut a4 = out_q8; let mut a5 = h_v; let mut a6 = qkvz_stride; let mut a7 = z_offset; let mut a8 = eps;
        let mut args: [*mut c_void; 9] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void, &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void, &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void, &mut a8 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_q4_ssm_norm_gate, (h_v as u32, batch as u32, 1), (128, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_ple_gate_norm(
        &self, ctx: &CudaContext, key: CuDevicePtr, res_hc: CuDevicePtr, value: CuDevicePtr,
        w_nkey: CuDevicePtr, w_nqry: CuDevicePtr, w_nconv: CuDevicePtr,
        gated_out: CuDevicePtr, normed_out: CuDevicePtr, d: i32, hc: i32, eps: f32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = key; let mut a1 = res_hc; let mut a2 = value;
        let mut a3 = w_nkey; let mut a4 = w_nqry; let mut a5 = w_nconv;
        let mut a6 = gated_out; let mut a7 = normed_out; let mut a8 = d; let mut a9 = hc; let mut a10 = eps;
        let mut args: [*mut c_void; 11] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void, &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void, &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void, &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void, &mut a10 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_q4_ple_gate_norm, (hc as u32, batch as u32, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_ple_dilated_conv_add(
        &self, ctx: &CudaContext, normed: CuDevicePtr, gated: CuDevicePtr, ple_conv_w: CuDevicePtr,
        ple_state: CuDevicePtr, ple_pending: CuDevicePtr, res_hc: CuDevicePtr,
        c: i32, batch: i32, commit: bool, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = normed; let mut a1 = gated; let mut a2 = ple_conv_w; let mut a3 = ple_state;
        let mut a4 = ple_pending; let mut a5 = res_hc; let mut a6 = c; let mut a7 = batch;
        let mut a8: i32 = if commit { 1 } else { 0 };
        let mut args: [*mut c_void; 9] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void, &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void, &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void, &mut a8 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_q4_ple_conv_add, (((c + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    pub fn q4_shexp_gate_add(
        &self, ctx: &CudaContext, cur: CuDevicePtr, w_gate: CuDevicePtr, shexp_out: CuDevicePtr,
        dst: CuDevicePtr, d: i32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = cur; let mut a1 = w_gate; let mut a2 = shexp_out; let mut a3 = dst; let mut a4 = d;
        let mut args: [*mut c_void; 5] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void, &mut a4 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_q4_shexp_gate_add, (batch as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_mtp_eh_concat_q8_1(
        &self, ctx: &CudaContext, tok_emb: CuDevicePtr, h_hc: CuDevicePtr, w_enorm: CuDevicePtr, w_hnorm: CuDevicePtr,
        eh_q8: CuDevicePtr, d: i32, hc: i32, eps: f32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = tok_emb; let mut a1 = h_hc; let mut a2 = w_enorm; let mut a3 = w_hnorm;
        let mut a4 = eh_q8; let mut a5 = d; let mut a6 = hc; let mut a7 = eps;
        let mut args: [*mut c_void; 8] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void, &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void, &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_q4_mtp_eh_concat, (batch as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    pub fn q4_argmax_prob(
        &self, ctx: &CudaContext, logits: CuDevicePtr, out_idx: CuDevicePtr, out_prob: CuDevicePtr,
        n: i32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = logits; let mut a1 = out_idx; let mut a2 = out_prob; let mut a3 = n;
        let mut args: [*mut c_void; 4] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_q4_argmax_prob, (batch as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_hc_stream_mean_pack(
        &self, ctx: &CudaContext, res_hc: CuDevicePtr, dst: CuDevicePtr,
        d: i32, hc: i32, slot_idx: i32, n_taps: i32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = res_hc; let mut a1 = dst; let mut a2 = d; let mut a3 = hc; let mut a4 = slot_idx; let mut a5 = n_taps;
        let mut args: [*mut c_void; 6] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_q4_hc_stream_mean, (((d + 255) / 256) as u32, batch as u32, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn df2_grouped_dyn_conv(
        &self, ctx: &CudaContext, x: CuDevicePtr, dyn_w: CuDevicePtr, base_w: CuDevicePtr,
        out_f32: CuDevicePtr, out_q8: CuDevicePtr, d: i32, k: i32, group_size: i32, side: i32,
        batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = x; let mut a1 = dyn_w; let mut a2 = base_w; let mut a3 = out_f32; let mut a4 = out_q8;
        let mut a5 = d; let mut a6 = k; let mut a7 = group_size; let mut a8 = side;
        let mut args: [*mut c_void; 9] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void, &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void, &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void, &mut a8 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_df2_dyn_conv, ((d / 32) as u32, batch as u32, 1), (32, 1, 1), 0, stream, &mut args)
    }

    pub fn df2_topk16(
        &self, ctx: &CudaContext, logits: CuDevicePtr, out_ids: CuDevicePtr, out_vals: CuDevicePtr,
        n: i32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = logits; let mut a1 = out_ids; let mut a2 = out_vals; let mut a3 = n;
        let mut args: [*mut c_void; 4] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_df2_topk16, (batch as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_expert_gemm_gather(
        &self,
        ctx: &CudaContext,
        w_ptr: CuDevicePtr,
        w_ty: GgmlType,
        x_in: CuDevicePtr,
        tok_idx: CuDevicePtr,
        gate_in: CuDevicePtr,
        y_out: CuDevicePtr,
        n: i32,
        k: i32,
        m: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        if m <= 0 {
            return Ok(());
        }
        let mut a0 = w_ptr;
        let mut a1 = w_ty as u32 as i32;
        let mut a2 = x_in;
        let mut a3 = tok_idx;
        let mut a4 = gate_in;
        let mut a5 = y_out;
        let mut a6 = n;
        let mut a7 = k;
        let mut a8 = m;
        let mut args: [*mut c_void; 9] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_q4_exp_gemm_gather,
            (((n + 63) / 64) as u32, ((m + 31) / 32) as u32, 1),
            (128, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q4_expert_gemm_down_scatter(
        &self,
        ctx: &CudaContext,
        w_down: CuDevicePtr,
        w_ty: GgmlType,
        x_mid: CuDevicePtr,
        tok_idx: CuDevicePtr,
        weights: CuDevicePtr,
        y_acc: CuDevicePtr,
        n: i32,
        k: i32,
        m: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        if m <= 0 {
            return Ok(());
        }
        let mut a0 = w_down;
        let mut a1 = w_ty as u32 as i32;
        let mut a2 = x_mid;
        let mut a3 = tok_idx;
        let mut a4 = weights;
        let mut a5 = y_acc;
        let mut a6 = n;
        let mut a7 = k;
        let mut a8 = m;
        let mut args: [*mut c_void; 9] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_q4_exp_gemm_down,
            (((n + 63) / 64) as u32, ((m + 31) / 32) as u32, 1),
            (128, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    // ========================================================================
    // NemoChonk (Mistral 5 / Nemotron Coalition) Kernels
    // ========================================================================
    #[allow(clippy::too_many_arguments)]
    pub fn nc_hc_read_rms_q8_1(
        &self, ctx: &CudaContext, streams: CuDevicePtr, read_w: CuDevicePtr, norm_w: CuDevicePtr,
        out_f32: CuDevicePtr, out_q8: CuDevicePtr, d: i32, s: i32, eps: f32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = streams; let mut a1 = read_w; let mut a2 = norm_w;
        let mut a3 = out_f32; let mut a4 = out_q8; let mut a5 = d; let mut a6 = s; let mut a7 = eps;
        let mut args: [*mut c_void; 8] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_nc_hc_read_rms, (batch as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nc_hc_write(
        &self, ctx: &CudaContext, streams: CuDevicePtr, mix_w: CuDevicePtr, write_w: CuDevicePtr,
        update: CuDevicePtr, d: i32, s: i32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = streams; let mut a1 = mix_w; let mut a2 = write_w; let mut a3 = update;
        let mut a4 = d; let mut a5 = s; let mut a6 = batch;
        let mut args: [*mut c_void; 7] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
        ];
        let tot = (batch * d) as u32;
        ctx.launch(self.fn_nc_hc_write, ((tot + 255) / 256, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nc_gdp_conv1d_silu(
        &self, ctx: &CudaContext, q_raw: CuDevicePtr, k_raw: CuDevicePtr, v_raw: CuDevicePtr,
        conv_w: CuDevicePtr, conv_state: CuDevicePtr, pending_buf: CuDevicePtr, conv_out: CuDevicePtr,
        d_q: i32, d_k: i32, d_v: i32, batch: i32, commit: bool, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = q_raw; let mut a1 = k_raw; let mut a2 = v_raw; let mut a3 = conv_w;
        let mut a4 = conv_state; let mut a5 = pending_buf; let mut a6 = conv_out;
        let mut a7 = d_q; let mut a8 = d_k; let mut a9 = d_v; let mut a10 = batch;
        let mut a11: i32 = if commit { 1 } else { 0 };
        let mut args: [*mut c_void; 12] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void, &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void, &mut a11 as *mut _ as *mut c_void,
        ];
        let c = (d_q + d_k + d_v) as u32;
        ctx.launch(self.fn_nc_gdp_conv1d, ((c + 255) / 256, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nc_gdp_step(
        &self, ctx: &CudaContext, conv_out: CuDevicePtr, alpha_raw: CuDevicePtr, beta_raw: CuDevicePtr,
        ssm_dt: CuDevicePtr, ssm_a: CuDevicePtr, state: CuDevicePtr,
        pend_k: CuDevicePtr, pend_v: CuDevicePtr, pend_gb: CuDevicePtr, out: CuDevicePtr,
        h: i32, r: i32, batch: i32, decay_min: f32, commit: bool, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = conv_out; let mut a1 = alpha_raw; let mut a2 = beta_raw;
        let mut a3 = ssm_dt; let mut a4 = ssm_a; let mut a5 = state;
        let mut a6 = pend_k; let mut a7 = pend_v; let mut a8 = pend_gb; let mut a9 = out;
        let mut a10 = h; let mut a11 = r; let mut a12 = batch; let mut a13 = decay_min;
        let mut a14: i32 = if commit { 1 } else { 0 };
        let mut args: [*mut c_void; 15] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void, &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void, &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void, &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_nc_gdp_step, (h as u32, 1, 4), (32, 4, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nc_gdp_commit(
        &self, ctx: &CudaContext, state: CuDevicePtr, pend_k: CuDevicePtr, pend_v: CuDevicePtr,
        pend_gb: CuDevicePtr, h: i32, n_steps: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = state; let mut a1 = pend_k; let mut a2 = pend_v; let mut a3 = pend_gb;
        let mut a4 = h; let mut a5 = n_steps;
        let mut args: [*mut c_void; 6] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_nc_gdp_commit, (h as u32, 1, 4), (32, 4, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nc_gdp_gate_norm_q8_1(
        &self, ctx: &CudaContext, gdn_out: CuDevicePtr, gate: CuDevicePtr, ssm_norm: CuDevicePtr,
        out_f32: CuDevicePtr, out_q8: CuDevicePtr, h: i32, eps: f32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = gdn_out; let mut a1 = gate; let mut a2 = ssm_norm;
        let mut a3 = out_f32; let mut a4 = out_q8; let mut a5 = h; let mut a6 = eps;
        let mut args: [*mut c_void; 7] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_nc_gdp_gate_norm, (h as u32, batch as u32, 1), (64, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nc_clamped_relu2_q8_1(
        &self, ctx: &CudaContext, in_buf: CuDevicePtr, out_f32: CuDevicePtr, out_q8: CuDevicePtr,
        k: i32, limit: f32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = in_buf; let mut a1 = out_f32; let mut a2 = out_q8; let mut a3 = k; let mut a4 = limit;
        let mut args: [*mut c_void; 5] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_nc_clamped_relu2, (((k + 31) / 32) as u32, batch as u32, 1), (32, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nc_moe_up_act_mxfp4(
        &self, ctx: &CudaContext, mut job_args: NemoMoeUpArgs16, x_f32: CuDevicePtr, y_mid: CuDevicePtr,
        n: i32, k: i32, limit: f32, stream: CuStream,
    ) -> Result<(), String> {
        if job_args.n_jobs <= 0 {
            return Ok(());
        }
        let n_jobs = job_args.n_jobs as u32;
        let mut a1 = x_f32; let mut a2 = y_mid; let mut a3 = n; let mut a4 = k; let mut a5 = limit;
        let mut args: [*mut c_void; 6] = [
            &mut job_args as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_nc_moe_up_mxfp4, (((n + 3) / 4) as u32, n_jobs, 1), (128, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nc_moe_down_add_mxfp4(
        &self, ctx: &CudaContext, mut job_args: NemoMoeDownArgs16, x_mid: CuDevicePtr, y_acc: CuDevicePtr,
        n: i32, k: i32, stream: CuStream,
    ) -> Result<(), String> {
        if job_args.n_jobs <= 0 {
            return Ok(());
        }
        let batch_b = job_args.batch_b as u32;
        let mut a1 = x_mid; let mut a2 = y_acc; let mut a3 = n; let mut a4 = k;
        let mut args: [*mut c_void; 5] = [
            &mut job_args as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_nc_moe_down_mxfp4, (((n + 3) / 4) as u32, batch_b, 1), (128, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nc_layer_norm_q8_1(
        &self, ctx: &CudaContext, x: CuDevicePtr, w: CuDevicePtr, bias: CuDevicePtr,
        out_f32: CuDevicePtr, out_q8: CuDevicePtr, idx_k_cache: CuDevicePtr,
        dim: i32, eps: f32, start_pos: i32, d_pos_ptr: CuDevicePtr, max_seq: i32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = x; let mut a1 = w; let mut a2 = bias;
        let mut a3 = out_f32; let mut a4 = out_q8; let mut a5 = idx_k_cache;
        let mut a6 = dim; let mut a7 = eps; let mut a8 = start_pos; let mut a9 = d_pos_ptr; let mut a10 = max_seq;
        let mut args: [*mut c_void; 11] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void, &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_nc_layer_norm, (batch as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nc_dsa_indexer_scores(
        &self, ctx: &CudaContext, iq: CuDevicePtr, iw: CuDevicePtr, idx_k_cache: CuDevicePtr,
        scores: CuDevicePtr, h_idx: i32, d_idx: i32, start_pos: i32, score_stride: i32,
        iw_scale: f32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = iq; let mut a1 = iw; let mut a2 = idx_k_cache; let mut a3 = scores;
        let mut a4 = h_idx; let mut a5 = d_idx; let mut a6 = start_pos; let mut a7 = score_stride; let mut a8 = iw_scale;
        let mut args: [*mut c_void; 9] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_nc_dsa_scores, (((score_stride + 3) / 4) as u32, batch as u32, 1), (128, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nc_dsa_sparse_mqa_f16(
        &self, ctx: &CudaContext, q: CuDevicePtr, k_cache: CuDevicePtr, v_cache: CuDevicePtr,
        topk_idx: CuDevicePtr, out_f32: CuDevicePtr, out_q8: CuDevicePtr,
        n_q_heads: i32, n_kv_heads: i32, head_dim: i32, n_sel: i32, topk_stride: i32,
        scale: f32, batch: i32, k_type: i32, v_type: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = q; let mut a1 = k_cache; let mut a2 = v_cache; let mut a3 = topk_idx;
        let mut a4 = out_f32; let mut a5 = out_q8; let mut a6 = n_q_heads; let mut a7 = n_kv_heads;
        let mut a8 = head_dim; let mut a9 = n_sel; let mut a10 = topk_stride; let mut a11 = scale;
        let mut a12 = k_type; let mut a13 = v_type;
        let mut args: [*mut c_void; 14] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void, &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void, &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void, &mut a13 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_nc_dsa_mqa, (n_q_heads as u32, batch as u32, 1), (128, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nc_mtp_eh_concat_q8_1(
        &self, ctx: &CudaContext, e_in: CuDevicePtr, h_in: CuDevicePtr, enorm: CuDevicePtr, hnorm: CuDevicePtr,
        out_f32: CuDevicePtr, out_q8: CuDevicePtr, d: i32, eps: f32, batch: i32, stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = e_in; let mut a1 = h_in; let mut a2 = enorm; let mut a3 = hnorm;
        let mut a4 = out_f32; let mut a5 = out_q8; let mut a6 = d; let mut a7 = eps;
        let mut args: [*mut c_void; 8] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_nc_mtp_eh_concat, (batch as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nc_expert_gemm_up_act_mxfp4(
        &self, ctx: &CudaContext, w_up: CuDevicePtr, x_in: CuDevicePtr, tok_idx: CuDevicePtr,
        y_mid: CuDevicePtr, n: i32, k: i32, m: i32, limit: f32, stream: CuStream,
    ) -> Result<(), String> {
        if m <= 0 {
            return Ok(());
        }
        let mut a0 = w_up; let mut a1 = x_in; let mut a2 = tok_idx; let mut a3 = y_mid;
        let mut a4 = n; let mut a5 = k; let mut a6 = m; let mut a7 = limit;
        let mut args: [*mut c_void; 8] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_nc_exp_gemm_up_mxfp4, (((n + 63) / 64) as u32, ((m + 31) / 32) as u32, 1), (128, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nc_expert_gemm_down_scatter_mxfp4(
        &self, ctx: &CudaContext, w_down: CuDevicePtr, x_mid: CuDevicePtr, tok_idx: CuDevicePtr,
        weights: CuDevicePtr, y_acc: CuDevicePtr, n: i32, k: i32, m: i32, stream: CuStream,
    ) -> Result<(), String> {
        if m <= 0 {
            return Ok(());
        }
        let mut a0 = w_down; let mut a1 = x_mid; let mut a2 = tok_idx; let mut a3 = weights;
        let mut a4 = y_acc; let mut a5 = n; let mut a6 = k; let mut a7 = m;
        let mut args: [*mut c_void; 8] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_nc_exp_gemm_down_mxfp4, (((n + 63) / 64) as u32, ((m + 31) / 32) as u32, 1), (128, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_imrope_kv_update_f16(
        &self,
        ctx: &CudaContext,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        q_norm_w: CuDevicePtr,
        k_norm_w: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        n_q_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        rope_dim: i32,
        eps: f32,
        start_pos: i32,
        d_pos_ptr: CuDevicePtr,
        max_seq: i32,
        batch: i32,
        freq_base: f32,
        pos_3d_ptr: CuDevicePtr,
        rope_delta: i32,
        d_rope_delta_ptr: CuDevicePtr,
        sect0: i32,
        sect1: i32,
        sect2: i32,
        k_type: i32,
        v_type: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = q; let mut a1 = k; let mut a2 = v;
        let mut a3 = q_norm_w; let mut a4 = k_norm_w;
        let mut a5 = k_cache; let mut a6 = v_cache;
        let mut a7 = n_q_heads; let mut a8 = n_kv_heads;
        let mut a9 = head_dim; let mut a10 = rope_dim; let mut a11 = eps;
        let mut a12 = start_pos; let mut a13 = d_pos_ptr; let mut a14 = max_seq;
        let mut a15 = freq_base; let mut a16 = pos_3d_ptr; let mut a17 = rope_delta;
        let mut a18 = d_rope_delta_ptr; let mut a19 = sect0; let mut a20 = sect1; let mut a21 = sect2;
        let mut a22 = k_type; let mut a23 = v_type;
        let mut args: [*mut c_void; 24] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void, &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void, &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void, &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void, &mut a15 as *mut _ as *mut c_void,
            &mut a16 as *mut _ as *mut c_void, &mut a17 as *mut _ as *mut c_void,
            &mut a18 as *mut _ as *mut c_void, &mut a19 as *mut _ as *mut c_void,
            &mut a20 as *mut _ as *mut c_void, &mut a21 as *mut _ as *mut c_void,
            &mut a22 as *mut _ as *mut c_void, &mut a23 as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_qk_norm_imrope_kv_update_f16,
            ((n_q_heads + n_kv_heads) as u32, batch as u32, 1),
            (head_dim as u32, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vision_gemm(
        &self,
        ctx: &CudaContext,
        w_ty: GgmlType,
        a: CuDevicePtr,
        w: CuDevicePtr,
        bias: CuDevicePtr,
        c: CuDevicePtr,
        m: i32,
        n: i32,
        k: i32,
        add_res: bool,
        stream: CuStream,
    ) -> Result<(), String> {
        let func = match w_ty {
            GgmlType::F32 => self.fn_vis_gemm_f32,
            GgmlType::F16 => self.fn_vis_gemm_f16,
            GgmlType::BF16 => self.fn_vis_gemm_bf16,
            other => return Err(format!("Unsupported vision GEMM weight type: {:?}", other)),
        };
        let mut a0 = a; let mut a1 = w; let mut a2 = bias; let mut a3 = c;
        let mut a4 = m; let mut a5 = n; let mut a6 = k; let mut a7 = if add_res { 1i32 } else { 0i32 };
        let mut args: [*mut c_void; 8] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void,
        ];
        ctx.launch(
            func,
            (((n + 63) / 64) as u32, ((m + 63) / 64) as u32, 1),
            (16, 16, 1),
            0,
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vision_layer_norm(
        &self,
        ctx: &CudaContext,
        x: CuDevicePtr,
        w: CuDevicePtr,
        b: CuDevicePtr,
        out: CuDevicePtr,
        m: i32,
        dim: i32,
        eps: f32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = x; let mut a1 = w; let mut a2 = b; let mut a3 = out;
        let mut a4 = dim; let mut a5 = eps;
        let mut args: [*mut c_void; 6] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_vis_layer_norm, (m as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vision_rope_2d(
        &self,
        ctx: &CudaContext,
        q_base: CuDevicePtr,
        k_base: CuDevicePtr,
        pos_yx: CuDevicePtr,
        m: i32,
        n_heads: i32,
        head_dim: i32,
        stride: i32,
        freq_base: f32,
        mode: i32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = q_base; let mut a1 = k_base; let mut a2 = pos_yx;
        let mut a3 = n_heads; let mut a4 = head_dim; let mut a5 = stride;
        let mut a6 = freq_base; let mut a7 = mode;
        let mut args: [*mut c_void; 8] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_vis_rope_2d,
            ((2 * n_heads) as u32, m as u32, 1),
            ((head_dim / 2) as u32, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vision_attn_full(
        &self,
        ctx: &CudaContext,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        m: i32,
        n_heads: i32,
        head_dim: i32,
        qkv_stride: i32,
        scale: f32,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = q; let mut a1 = k; let mut a2 = v; let mut a3 = out;
        let mut a4 = m; let mut a5 = n_heads; let mut a6 = head_dim;
        let mut a7 = qkv_stride; let mut a8 = scale;
        let mut args: [*mut c_void; 9] = [
            &mut a0 as *mut _ as *mut c_void, &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void, &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void, &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void, &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
        ];
        ctx.launch(
            self.fn_vis_attn_full,
            (m as u32, n_heads as u32, 1),
            (128, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub fn vision_gelu_inplace(
        &self,
        ctx: &CudaContext,
        x: CuDevicePtr,
        n: i32,
        tanh_approx: bool,
        stream: CuStream,
    ) -> Result<(), String> {
        let mut a0 = x; let mut a1 = n; let mut a2 = if tanh_approx { 1i32 } else { 0i32 };
        let mut args: [*mut c_void; 3] = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
        ];
        ctx.launch(self.fn_vis_gelu, (((n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }
}
