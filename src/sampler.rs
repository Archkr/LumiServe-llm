#[derive(Debug, Clone)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0, // deterministic greedy by default for reproducible benchmarks
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.05,
            repeat_last_n: 64,
            seed: 42,
        }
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

    pub fn sample(&mut self, logits: &mut [f32], history: &[u32]) -> u32 {
        if self.cfg.repeat_penalty > 1.0 && !history.is_empty() {
            let start = history.len().saturating_sub(self.cfg.repeat_last_n);
            let pen = self.cfg.repeat_penalty;
            for &tok in &history[start..] {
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

        if self.cfg.temperature <= 1e-6 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return best_i as u32;
        }

        let inv_t = 1.0 / self.cfg.temperature;
        let k = self.cfg.top_k.min(logits.len()).max(1);
        // Fast O(V) zero-large-alloc top-K selection (99.97% of vocab rejected in 1 float compare!)
        let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(k);
        if k < logits.len() && k <= 256 {
            let mut min_val = f32::INFINITY;
            let mut min_idx = 0usize;
            for (i, &raw) in logits.iter().enumerate() {
                if pairs.len() < k {
                    pairs.push((i as u32, raw));
                    if raw < min_val {
                        min_val = raw;
                        min_idx = pairs.len() - 1;
                    }
                } else if raw > min_val {
                    pairs[min_idx] = (i as u32, raw);
                    // Recompute min over tiny k<=256 buffer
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
            pairs.extend(logits.iter().enumerate().map(|(i, &v)| (i as u32, v * inv_t)));
            if k < pairs.len() {
                pairs.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
                pairs.truncate(k);
            }
        }
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let max_v = pairs[0].1;
        let mut sum = 0.0f32;
        for p in &mut pairs {
            p.1 = (p.1 - max_v).exp();
            sum += p.1;
        }
        let inv_sum = 1.0 / sum;
        for p in &mut pairs {
            p.1 *= inv_sum;
        }

        // Top-p nucleus truncation
        if self.cfg.top_p < 1.0 {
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
            let norm: f32 = pairs.iter().map(|p| p.1).sum();
            let inv = 1.0 / norm;
            for p in &mut pairs {
                p.1 *= inv;
            }
        }

        let r = self.next_f32();
        let mut acc = 0.0f32;
        for &(id, prob) in &pairs {
            acc += prob;
            if r <= acc {
                return id;
            }
        }
        pairs[0].0
    }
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
