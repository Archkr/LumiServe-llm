use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: usize,
    pub dry_penalty_last_n: usize,
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0, // deterministic greedy by default for reproducible benchmarks
            top_k: 40,
            top_p: 0.9,
            min_p: 0.0,
            repeat_penalty: 1.05,
            repeat_last_n: 64,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: 64,
            xtc_probability: 0.0,
            xtc_threshold: 0.10,
            seed: 42,
        }
    }
}

impl SamplerConfig {
    /// True when the sampler reduces purely to deterministic argmax (GPU fast path eligible).
    #[inline]
    pub fn is_greedy_fast(&self) -> bool {
        self.temperature <= 1e-6
            && self.repeat_penalty <= 1.0001
            && self.presence_penalty.abs() <= 1e-6
            && self.frequency_penalty.abs() <= 1e-6
            && self.dry_multiplier <= 1e-6
    }

    #[inline]
    pub fn has_penalties(&self) -> bool {
        self.repeat_penalty > 1.0001
            || self.presence_penalty.abs() > 1e-6
            || self.frequency_penalty.abs() > 1e-6
            || self.dry_multiplier > 1e-6
    }
}

pub struct Sampler {
    pub cfg: SamplerConfig,
    rng_state: u64,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let seed = if cfg.seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { cfg.seed };
        Self { cfg, rng_state: seed }
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // XorShift64*
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 40) as f32) * (1.0 / 16777216.0)
    }

    /// Apply repetition, presence, frequency, and DRY suffix-match penalties in-place.
    pub fn apply_penalties(&self, logits: &mut [f32], history: &[u32]) {
        if history.is_empty() || !self.cfg.has_penalties() {
            return;
        }
        let start = history.len().saturating_sub(self.cfg.repeat_last_n);
        let window = &history[start..];

        let use_rep = self.cfg.repeat_penalty > 1.0001;
        let use_pres = self.cfg.presence_penalty.abs() > 1e-6;
        let use_freq = self.cfg.frequency_penalty.abs() > 1e-6;

        if use_rep || use_pres || use_freq {
            if use_pres || use_freq {
                let mut counts: HashMap<u32, u32> = HashMap::with_capacity(window.len());
                for &tok in window {
                    *counts.entry(tok).or_insert(0) += 1;
                }
                let pen = self.cfg.repeat_penalty;
                let alpha_p = self.cfg.presence_penalty;
                let alpha_f = self.cfg.frequency_penalty;
                for (tok, cnt) in counts {
                    let idx = tok as usize;
                    if idx < logits.len() {
                        if use_rep {
                            if logits[idx] > 0.0 {
                                logits[idx] /= pen;
                            } else {
                                logits[idx] *= pen;
                            }
                        }
                        logits[idx] -= (cnt as f32) * alpha_f + alpha_p;
                    }
                }
            } else {
                let pen = self.cfg.repeat_penalty;
                for &tok in window {
                    let idx = tok as usize;
                    if idx < logits.len() {
                        if logits[idx] > 0.0 {
                            logits[idx] /= pen;
                        } else {
                            logits[idx] *= pen;
                        }
                    }
                }
            }
        }

        // DRY (Don't Repeat Yourself) suffix-match penalty matching llama.cpp formula.
        if self.cfg.dry_multiplier > 1e-6 && history.len() >= 2 {
            let dry_start = history.len().saturating_sub(self.cfg.dry_penalty_last_n);
            let hist_w = &history[dry_start..];
            if hist_w.len() >= 2 {
                let last_tok = hist_w[hist_w.len() - 1];
                let mut best_match_for_next: HashMap<u32, usize> = HashMap::new();
                // Scan earlier occurrences of `last_tok` and measure suffix match length backwards.
                for pos in 0..hist_w.len() - 1 {
                    if hist_w[pos] == last_tok {
                        let next_tok = hist_w[pos + 1];
                        let mut mlen = 1usize;
                        let mut a = pos;
                        let mut b = hist_w.len() - 1;
                        while a > 0 && b > 0 && hist_w[a - 1] == hist_w[b - 1] {
                            a -= 1;
                            b -= 1;
                            mlen += 1;
                        }
                        let entry = best_match_for_next.entry(next_tok).or_insert(0);
                        if mlen > *entry {
                            *entry = mlen;
                        }
                    }
                }
                let mult = self.cfg.dry_multiplier;
                let base = self.cfg.dry_base.max(1.01);
                let allowed = self.cfg.dry_allowed_length;
                for (next_tok, mlen) in best_match_for_next {
                    if mlen >= allowed {
                        let idx = next_tok as usize;
                        if idx < logits.len() {
                            let exp = (mlen - allowed) as f32;
                            logits[idx] -= mult * base.powf(exp);
                        }
                    }
                }
            }
        }
    }

    /// Build the filtered & normalized probability distribution after penalties, temperature,
    /// top-k, min-p, top-p, and XTC. (`top_k == 0` or `usize::MAX` disables top-k.)
    pub fn build_distribution(&mut self, logits: &mut [f32], history: &[u32]) -> Vec<(u32, f32)> {
        self.apply_penalties(logits, history);
        if logits.is_empty() {
            return Vec::new();
        }
        if self.cfg.temperature <= 1e-6 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return vec![(best_i as u32, 1.0)];
        }

        let inv_t = 1.0 / self.cfg.temperature;
        let k = if self.cfg.top_k == 0 || self.cfg.top_k >= logits.len() {
            logits.len()
        } else {
            self.cfg.top_k
        };

        // Fast O(V) zero-large-alloc top-K selection when k is small
        let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(k);
        if k < logits.len() && k <= 256 {
            let mut min_val = f32::INFINITY;
            let mut min_idx = 0usize;
            for (i, &raw) in logits.iter().enumerate() {
                if !raw.is_finite() {
                    continue;
                }
                if pairs.len() < k {
                    pairs.push((i as u32, raw));
                    if raw < min_val {
                        min_val = raw;
                        min_idx = pairs.len() - 1;
                    }
                } else if raw > min_val {
                    pairs[min_idx] = (i as u32, raw);
                    min_val = pairs[0].1;
                    min_idx = 0;
                    for (j, &(_, val)) in pairs.iter().enumerate().skip(1) {
                        if val < min_val {
                            min_val = val;
                            min_idx = j;
                        }
                    }
                }
            }
            for p in &mut pairs {
                p.1 *= inv_t;
            }
        } else {
            // Pre-filter with min_p in logit space when top_k is disabled so we avoid sorting 262k logits!
            let max_raw = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if !max_raw.is_finite() {
                return vec![(0, 1.0)];
            }
            let min_logit = if self.cfg.min_p > 0.0 && self.cfg.min_p < 1.0 {
                max_raw + self.cfg.min_p.ln() * self.cfg.temperature
            } else {
                f32::NEG_INFINITY
            };
            for (i, &v) in logits.iter().enumerate() {
                if v.is_finite() && v >= min_logit {
                    pairs.push((i as u32, v * inv_t));
                }
            }
            if k < pairs.len() {
                pairs.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
                pairs.truncate(k);
            }
        }

        if pairs.is_empty() {
            return vec![(0, 1.0)];
        }
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let max_v = pairs[0].1;
        let mut sum = 0.0f32;
        for p in &mut pairs {
            p.1 = (p.1 - max_v).exp();
            sum += p.1;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return vec![(pairs[0].0, 1.0)];
        }
        let inv_sum = 1.0 / sum;
        for p in &mut pairs {
            p.1 *= inv_sum;
        }

        // Min-P truncation (keep tokens with p >= min_p * p_max)
        if self.cfg.min_p > 0.0 && pairs.len() > 1 {
            let thresh = self.cfg.min_p * pairs[0].1;
            let mut keep = 1usize;
            for i in 1..pairs.len() {
                if pairs[i].1 >= thresh {
                    keep = i + 1;
                } else {
                    break;
                }
            }
            pairs.truncate(keep);
            renormalize(&mut pairs);
        }

        // Top-P nucleus truncation
        if self.cfg.top_p < 1.0 && pairs.len() > 1 {
            let mut cum = 0.0f32;
            let mut cut = pairs.len();
            for (i, p) in pairs.iter().enumerate() {
                cum += p.1;
                if cum >= self.cfg.top_p {
                    cut = i + 1;
                    break;
                }
            }
            pairs.truncate(cut);
            renormalize(&mut pairs);
        }

        // XTC (Exclude Top Choices): with probability `xtc_probability`, when >= 2 tokens meet
        // `xtc_threshold`, remove all such tokens EXCEPT the lowest-probability one above threshold.
        if self.cfg.xtc_probability > 0.0 && self.cfg.xtc_threshold > 0.0 && pairs.len() >= 2 {
            if self.next_f32() < self.cfg.xtc_probability {
                let n_above = pairs.iter().take_while(|p| p.1 >= self.cfg.xtc_threshold).count();
                if n_above >= 2 {
                    // Since `pairs` is sorted descending, keep index `n_above - 1` and everything below it.
                    pairs.drain(0..(n_above - 1));
                    renormalize(&mut pairs);
                }
            }
        }

        pairs
    }

    pub fn sample(&mut self, logits: &mut [f32], history: &[u32]) -> u32 {
        let pairs = self.build_distribution(logits, history);
        if pairs.is_empty() {
            return 0;
        }
        draw_from_dist(self, &pairs)
    }

    /// Sample with an optional token predicate (e.g., JSON schema / grammar mask).
    /// Masks disallowed tokens lazily on the active distribution first, and only scans the
    /// full vocabulary if every candidate in the initial distribution was rejected.
    pub fn sample_constrained<F>(&mut self, logits: &mut [f32], history: &[u32], mut allow: F) -> u32
    where
        F: FnMut(u32) -> bool,
    {
        let mut pairs = self.build_distribution(logits, history);
        pairs.retain(|&(id, _)| allow(id));
        if !pairs.is_empty() {
            renormalize(&mut pairs);
            return draw_from_dist(self, &pairs);
        }
        // Fallback: scan all finite logits sorted descending (penalties already applied).
        let mut best_i: Option<u32> = None;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v > best_v && allow(i as u32) {
                best_v = v;
                best_i = Some(i as u32);
            }
        }
        best_i.unwrap_or(0)
    }

    /// Return `(sampled_token, target_distribution)` for probabilistic speculative verification.
    pub fn sample_with_dist(&mut self, logits: &mut [f32], history: &[u32]) -> (u32, Vec<(u32, f32)>) {
        let dist = self.build_distribution(logits, history);
        let tok = if dist.is_empty() { 0 } else { draw_from_dist(self, &dist) };
        (tok, dist)
    }

    /// Lossless speculative rejection sampling (Leviathan et al.):
    /// Returns `Ok(draft_tok)` if accepted, or `Err(resampled_tok)` from normalized
    /// `max(0, p_target - p_draft)` if rejected.
    pub fn verify_probabilistic(
        &mut self,
        p_target: &[(u32, f32)],
        draft_tok: u32,
        p_draft: &[(u32, f32)],
    ) -> Result<u32, u32> {
        let pt = lookup_prob(p_target, draft_tok);
        let pd = lookup_prob(p_draft, draft_tok);
        let accept_prob = if pd <= 0.0 {
            if pt > 0.0 { 1.0 } else { 0.0 }
        } else {
            (pt / pd).min(1.0)
        };
        if self.next_f32() < accept_prob {
            return Ok(draft_tok);
        }
        let mut residual: Vec<(u32, f32)> = Vec::with_capacity(p_target.len());
        let mut sum = 0.0f32;
        for &(id, p_t) in p_target {
            let diff = (p_t - lookup_prob(p_draft, id)).max(0.0);
            if diff > 0.0 {
                residual.push((id, diff));
                sum += diff;
            }
        }
        if sum <= 0.0 || residual.is_empty() {
            return Err(if p_target.is_empty() { 0 } else { draw_from_dist(self, p_target) });
        }
        let inv = 1.0 / sum;
        for p in &mut residual {
            p.1 *= inv;
        }
        Err(draw_from_dist(self, &residual))
    }
}

#[inline]
fn lookup_prob(dist: &[(u32, f32)], tok: u32) -> f32 {
    dist.iter().find(|&&(id, _)| id == tok).map(|&(_, p)| p).unwrap_or(0.0)
}

#[inline]
fn renormalize(pairs: &mut [(u32, f32)]) {
    let norm: f32 = pairs.iter().map(|p| p.1).sum();
    if norm > 0.0 && norm.is_finite() {
        let inv = 1.0 / norm;
        for p in pairs.iter_mut() {
            p.1 *= inv;
        }
    }
}

#[inline]
fn draw_from_dist(sampler: &mut Sampler, pairs: &[(u32, f32)]) -> u32 {
    let r = sampler.next_f32();
    let mut acc = 0.0f32;
    for &(id, prob) in pairs {
        acc += prob;
        if r <= acc {
            return id;
        }
    }
    pairs[0].0
}

pub fn softmax_inplace(v: &mut [f32]) {
    if v.is_empty() {
        return;
    }
    let max_v = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for x in v.iter_mut() {
        *x = (*x - max_v).exp();
        sum += *x;
    }
    let inv = 1.0 / sum;
    for x in v.iter_mut() {
        *x *= inv;
    }
}
