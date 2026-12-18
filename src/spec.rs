use std::time::Instant;

use crate::model::LlmModel;
use crate::profiler::{RunStats, dur_s};
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecSampling {
    Greedy,
    Probabilistic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecMode {
    None,
    Ngram { n: usize, k: usize },
    NgramMod { n_match: usize, n_min: usize, n_max: usize },
    NgramThenMtp { n_match: usize, k_ngram: usize, k_mtp: usize },
    Draft { k: usize },
    Mtp { k: usize },
    DFlash2 { k: usize },
}

/// Zero-VRAM Multi-Order Prompt & Suffix N-Gram Lookup Speculator
/// Tries exact 4-gram -> 3-gram -> 2-gram (longest match first for highest acceptance rate!).
pub fn propose_ngram(history: &[u32], n: usize, k: usize) -> Vec<u32> {
    if n == 0 || k == 0 {
        return Vec::new();
    }
    let mut try_n = n.max(4);
    while try_n >= 2 {
        if history.len() > try_n + 1 {
            let needle = &history[history.len() - try_n..];
            let end_search = history.len() - try_n - 1;
            let lim_k = if try_n >= 3 { k } else { k.min(2) };
            for pos in (0..=end_search).rev() {
                if &history[pos..pos + try_n] == needle {
                    let avail = (history.len() - (pos + try_n)).min(lim_k);
                    if avail > 0 {
                        return history[pos + try_n..pos + try_n + avail].to_vec();
                    }
                }
            }
        }
        if try_n <= 2 {
            break;
        }
        try_n -= 1;
    }
    Vec::new()
}

/// Long-range `ngram-mod` lookup (inspired by llama.cpp `--spec-type ngram-mod`):
/// searches for exact suffix matches of length `n_match` (stepping down to 4) and
/// drafts up to `n_max` continuation tokens when at least `n_min` tokens are available.
/// Uses a fast FNV-1a rolling anchor hash to skip non-matching regions quickly.
pub fn propose_ngram_mod(history: &[u32], n_match: usize, n_min: usize, n_max: usize) -> Vec<u32> {
    if n_max == 0 || history.len() < 6 {
        return Vec::new();
    }
    let min_out = n_min.min(n_max).max(1);
    let mut try_n = n_match.clamp(4, history.len().saturating_sub(2));
    let min_n = 4usize.min(try_n);
    while try_n >= min_n {
        if history.len() > try_n + min_out {
            let needle = &history[history.len() - try_n..];
            let end_search = history.len() - try_n - min_out;
            // Anchor on the last 4 tokens of `needle` (FNV-1a) for fast scanning over long histories.
            let anchor_len = 4.min(try_n);
            let anchor = &needle[try_n - anchor_len..];
            let mut pos = end_search + 1;
            while pos > 0 {
                pos -= 1;
                if &history[pos + try_n - anchor_len..pos + try_n] == anchor
                    && &history[pos..pos + try_n] == needle
                {
                    let start = pos + try_n;
                    let avail = (history.len() - start).min(n_max);
                    if avail >= min_out {
                        return history[start..start + avail].to_vec();
                    }
                }
            }
        }
        if try_n <= min_n {
            break;
        }
        // Step down cleanly: try_n -> half -> min_n to avoid O(n_match * L) scans
        let next = (try_n / 2).max(min_n);
        try_n = if next < try_n { next } else { break };
    }
    Vec::new()
}

/// Chained lookup: tries long-range `ngram-mod` first, then falls back to short `ngram`.
pub fn propose_ngram_chained(history: &[u32], n_match: usize, k_ngram: usize) -> Vec<u32> {
    let long = propose_ngram_mod(history, n_match, 2.min(k_ngram), k_ngram);
    if !long.is_empty() {
        return long;
    }
    propose_ngram(history, 4, k_ngram.min(8))
}

/// Unified high-throughput generation loop supporting:
/// - Standard autoregressive decode (with zero-copy GPU argmax fast path for greedy!)
/// - N-Gram prompt/suffix speculative decoding (zero extra VRAM, works on ANY model!)
/// - VRAM-pinned Draft-Model speculative decoding (e.g., Qwen3-0.6B drafting for Qwen3-30B-A3B!)
pub fn generate(
    target: &mut LlmModel,
    draft: Option<&mut LlmModel>,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    sampler: &mut Sampler,
    spec_mode: SpecMode,
    on_token: impl FnMut(u32, &Tokenizer),
) -> Result<(Vec<u32>, RunStats), String> {
    let mut history = Vec::new();
    generate_incremental(
        target,
        draft,
        prompt_tokens,
        &mut history,
        true,
        max_new_tokens,
        sampler,
        spec_mode,
        on_token,
    )
}

/// Incremental generation loop: when `reset_kv == false`, preserves existing KV cache & ShortConv
/// state for instant multi-turn interactive chat while keeping Tier 0 VRAM experts 100% hot!
#[allow(clippy::too_many_arguments)]
pub fn generate_incremental(
    target: &mut LlmModel,
    draft: Option<&mut LlmModel>,
    prompt_tokens: &[u32],
    history: &mut Vec<u32>,
    reset_kv: bool,
    max_new_tokens: usize,
    sampler: &mut Sampler,
    spec_mode: SpecMode,
    mut on_token: impl FnMut(u32, &Tokenizer),
) -> Result<(Vec<u32>, RunStats), String> {
    generate_incremental_abortable(
        target,
        draft,
        prompt_tokens,
        history,
        reset_kv,
        max_new_tokens,
        sampler,
        spec_mode,
        |_, _| true,
        |tok, tkr| {
            on_token(tok, tkr);
            true
        },
    )
}

/// Abortable incremental generation loop for `LlmModel`: stops immediately when `on_prefill` or `on_token` returns `false`.
#[allow(clippy::too_many_arguments)]
pub fn generate_incremental_abortable(
    target: &mut LlmModel,
    mut draft: Option<&mut LlmModel>,
    prompt_tokens: &[u32],
    history: &mut Vec<u32>,
    reset_kv: bool,
    max_new_tokens: usize,
    sampler: &mut Sampler,
    spec_mode: SpecMode,
    mut on_prefill: impl FnMut(usize, usize) -> bool,
    mut on_token: impl FnMut(u32, &Tokenizer) -> bool,
) -> Result<(Vec<u32>, RunStats), String> {
    let mut stats = RunStats::default();
    if prompt_tokens.is_empty() {
        return Err("Prompt tokenized to 0 tokens".into());
    }

    if reset_kv {
        target.reset_cache()?;
        if let Some(d) = draft.as_deref_mut() {
            d.reset_cache()?;
        }
        history.clear();
    }
    if target.kv.pos + prompt_tokens.len() >= target.kv.max_seq {
        return Err(format!(
            "Prompt length ({} tokens) exceeds context limit ({})",
            target.kv.pos + prompt_tokens.len(),
            target.kv.max_seq
        ));
    }

    // 1. Prompt Prefill (batched in chunks up to max_batch)
    let t_prompt = Instant::now();
    let max_b = target.scratch.max_batch;
    let greedy_fast = sampler.cfg.is_greedy_fast();
    let mut first_tok: u32 = 0;

    let mut idx = 0;
    while idx < prompt_tokens.len() {
        let end = (idx + max_b).min(prompt_tokens.len());
        let chunk = &prompt_tokens[idx..end];
        let is_last_chunk = end == prompt_tokens.len();
        let (gpu_arg, _) = target.forward_tokens(chunk, false, greedy_fast && is_last_chunk, &mut stats)?;
        if is_last_chunk {
            first_tok = if let Some(t) = gpu_arg {
                t
            } else {
                let logits = target.logits_row_mut(0);
                sampler.sample(logits, history)
            };
        }
        idx = end;
        if !on_prefill(idx, prompt_tokens.len()) {
            history.extend_from_slice(&prompt_tokens[..idx]);
            let prompt_dt = dur_s(t_prompt.elapsed());
            stats.prompt_tokens = idx;
            stats.prompt_time_s = prompt_dt;
            stats.ttft_ms = prompt_dt * 1000.0;
            target.update_peak_mem(&mut stats);
            return Ok((Vec::new(), stats));
        }
    }

    // Prefill draft model if provided (auto-align thinking draft with non-thinking target!)
    let mut draft_kv_offset: usize = 0;
    if let Some(d) = draft.as_deref_mut() {
        let mut d_prompt = prompt_tokens.to_vec();
        if d.tokenizer.has_think_template && !target.tokenizer.has_think_template {
            let extra = d.tokenizer.encode("<think>\n\n</think>\n\n", Some(false));
            draft_kv_offset = extra.len();
            d_prompt.extend_from_slice(&extra);
        }
        let mut d_stats = RunStats::default();
        let d_max_b = d.scratch.max_batch;
        let mut di = 0;
        while di < d_prompt.len() {
            let end = (di + d_max_b).min(d_prompt.len());
            let _ = d.forward_tokens(&d_prompt[di..end], false, true, &mut d_stats)?;
            di = end;
        }
    }

    let prompt_dt = dur_s(t_prompt.elapsed());
    stats.prompt_tokens = prompt_tokens.len();
    stats.prompt_time_s = prompt_dt;
    stats.ttft_ms = prompt_dt * 1000.0;

    history.extend_from_slice(prompt_tokens);
    let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens);

    if max_new_tokens == 0 {
        target.update_peak_mem(&mut stats);
        return Ok((generated, stats));
    }

    // Emit first generated token from prompt eval
    history.push(first_tok);
    generated.push(first_tok);
    let keep_going = on_token(first_tok, &target.tokenizer);
    if !keep_going || target.tokenizer.is_stop(first_tok) || generated.len() >= max_new_tokens {
        target.update_peak_mem(&mut stats);
        return Ok((generated, stats));
    }

    // 2. Autoregressive / Speculative Decode Loop
    let t_decode = Instant::now();
    let mut cur_tok = first_tok;
    let mut first5_recorded = false;
    let mut t_steady_start = t_decode;
    let mut steady_start_toks = 0usize;

    while generated.len() < max_new_tokens {
        let rem = max_new_tokens - generated.len();
        if target.kv.pos + 2 >= target.kv.max_seq {
            break;
        }

        // Propose draft tokens if speculation is enabled
        let mut draft_dists: Vec<Vec<(u32, f32)>> = Vec::new();
        let use_prob_verify = !greedy_fast && matches!(spec_mode, SpecMode::Draft { .. });
        let proposed: Vec<u32> = match spec_mode {
            SpecMode::None | SpecMode::Mtp { .. } | SpecMode::DFlash2 { .. } => Vec::new(),
            SpecMode::Ngram { n, k } => {
                let cap = k.min(rem.saturating_sub(1)).min(target.scratch.max_batch.saturating_sub(1));
                propose_ngram(history, n, cap)
            }
            SpecMode::NgramMod { n_match, n_min, n_max } => {
                let cap = n_max.min(rem.saturating_sub(1)).min(target.scratch.max_batch.saturating_sub(1));
                propose_ngram_mod(history, n_match, n_min.min(cap), cap)
            }
            SpecMode::NgramThenMtp { n_match, k_ngram, .. } => {
                let cap = k_ngram.min(rem.saturating_sub(1)).min(target.scratch.max_batch.saturating_sub(1));
                propose_ngram_chained(history, n_match, cap)
            }
            SpecMode::Draft { k } => {
                if let Some(d) = draft.as_deref_mut() {
                    let t_d = Instant::now();
                    let cap = k.min(rem.saturating_sub(1)).min(target.scratch.max_batch.saturating_sub(1));
                    let mut props = Vec::with_capacity(cap);
                    let mut d_stats = RunStats::default();
                    let target_sync_pos = target.kv.pos + draft_kv_offset;
                    if d.kv.pos > target_sync_pos {
                        d.rollback_kv(target_sync_pos);
                    }
                    while d.kv.pos < target_sync_pos {
                        let miss_tok = history[d.kv.pos - draft_kv_offset];
                        let _ = d.forward_tokens(&[miss_tok], true, true, &mut d_stats)?;
                    }
                    let mut dt = cur_tok;
                    for _ in 0..cap {
                        if d.kv.pos + 1 >= d.kv.max_seq {
                            break;
                        }
                        let (next_d, _) = d.forward_tokens(&[dt], true, !use_prob_verify, &mut d_stats)?;
                        let nt = if use_prob_verify {
                            let lg = d.logits_row_mut(0);
                            let (t, dist) = sampler.sample_with_dist(lg, history);
                            draft_dists.push(dist);
                            t
                        } else {
                            next_d.unwrap_or_else(|| {
                                let lg = d.logits_row_mut(0);
                                sampler.sample(lg, history)
                            })
                        };
                        props.push(nt);
                        dt = nt;
                        if target.tokenizer.is_stop(nt) {
                            break;
                        }
                    }
                    stats.t_spec_draft_s += dur_s(t_d.elapsed());
                    props
                } else {
                    Vec::new()
                }
            }
        };

        if proposed.is_empty() {
            // Standard single-token decode step (with GPU argmax fast path!)
            let (gpu_arg, _) = target.forward_tokens(&[cur_tok], true, greedy_fast, &mut stats)?;
            let next_tok = if let Some(t) = gpu_arg {
                t
            } else {
                let logits = target.logits_row_mut(0);
                sampler.sample(logits, history)
            };
            cur_tok = next_tok;
            history.push(next_tok);
            generated.push(next_tok);
            stats.decode_tokens += 1;
            if !first5_recorded && stats.decode_tokens >= 5 {
                stats.first5_tokens = stats.decode_tokens;
                stats.first5_time_s = dur_s(t_decode.elapsed());
                t_steady_start = Instant::now();
                steady_start_toks = stats.decode_tokens;
                first5_recorded = true;
            }
            let cont = on_token(next_tok, &target.tokenizer);
            if !cont || target.tokenizer.is_stop(next_tok) {
                break;
            }
        } else {
            let m = proposed.len();
            let kv_before = target.kv.pos;
            let conv_snap = if target.cfg.arch == crate::model::ModelArch::Lfm2Moe {
                Some(target.snapshot_conv_states()?)
            } else {
                None
            };

            let mut batch_in = Vec::with_capacity(m + 1);
            batch_in.push(cur_tok);
            batch_in.extend_from_slice(&proposed);

            let (_, n_rows) = target.forward_tokens(&batch_in, true, greedy_fast, &mut stats)?;
            debug_assert_eq!(n_rows, m + 1);

            stats.spec_steps += 1;
            stats.spec_drafted += m as u64;

            let mut accepted = 0usize;
            let mut final_next: Option<u32> = None;
            let mut stopped = false;

            for i in 0..m {
                let (accepted_tok, rejected_tok) = if greedy_fast {
                    let target_tok = target.argmax_row(i);
                    if target_tok == proposed[i] { (Some(target_tok), None) } else { (None, Some(target_tok)) }
                } else if use_prob_verify && i < draft_dists.len() {
                    let logits = target.logits_row_mut(i);
                    let p_target = sampler.build_distribution(logits, history);
                    match sampler.verify_probabilistic(&p_target, proposed[i], &draft_dists[i]) {
                        Ok(t) => (Some(t), None),
                        Err(corr) => (None, Some(corr)),
                    }
                } else {
                    let logits = target.logits_row_mut(i);
                    let target_tok = sampler.sample(logits, history);
                    if target_tok == proposed[i] { (Some(target_tok), None) } else { (None, Some(target_tok)) }
                };
                if let Some(target_tok) = accepted_tok {
                    accepted += 1;
                    history.push(target_tok);
                    generated.push(target_tok);
                    stats.decode_tokens += 1;
                    let cont = on_token(target_tok, &target.tokenizer);
                    if !cont || target.tokenizer.is_stop(target_tok) || generated.len() >= max_new_tokens {
                        stopped = true;
                        break;
                    }
                } else {
                    final_next = rejected_tok;
                    break;
                }
            }

            stats.spec_accepted += accepted as u64;

            if !stopped {
                let bonus_tok = if let Some(corr) = final_next {
                    corr
                } else if greedy_fast {
                    target.argmax_row(m)
                } else {
                    let logits = target.logits_row_mut(m);
                    sampler.sample(logits, history)
                };

                target.rollback_kv(kv_before + accepted + 1);

                if let Some(snap) = conv_snap {
                    if accepted < m {
                        target.restore_conv_states(&snap)?;
                        let mut dummy = RunStats::default();
                        target.rollback_kv(kv_before);
                        let _ = target.forward_tokens(&batch_in[..accepted + 1], false, true, &mut dummy)?;
                    }
                }

                history.push(bonus_tok);
                generated.push(bonus_tok);
                stats.decode_tokens += 1;
                if !first5_recorded && stats.decode_tokens >= 5 {
                    stats.first5_tokens = stats.decode_tokens;
                    stats.first5_time_s = dur_s(t_decode.elapsed());
                    t_steady_start = Instant::now();
                    steady_start_toks = stats.decode_tokens;
                    first5_recorded = true;
                }
                cur_tok = bonus_tok;
                let cont = on_token(bonus_tok, &target.tokenizer);
                if !cont || target.tokenizer.is_stop(bonus_tok) {
                    break;
                }
            } else {
                target.rollback_kv(kv_before + accepted);
                break;
            }
        }
    }

    stats.decode_time_s = dur_s(t_decode.elapsed());
    if first5_recorded {
        stats.steady_tokens = stats.decode_tokens.saturating_sub(steady_start_toks);
        stats.steady_time_s = dur_s(t_steady_start.elapsed());
    } else {
        stats.first5_tokens = stats.decode_tokens;
        stats.first5_time_s = stats.decode_time_s;
    }
    target.update_peak_mem(&mut stats);
    Ok((generated, stats))
}
