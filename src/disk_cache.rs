//! Zero-dependency disk prompt cache (`--cache-disk`) and periodic hybrid state
//! checkpoint ring (`--ctx-checkpoints` / `--checkpoint-min-step`).

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

const DISK_CACHE_MAGIC: &[u8; 8] = b"LSCPV001";

/// Compute a stable 64-bit FNV-1a hash of a token slice for cache keying.
pub fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Snapshot of a model's prefix tokens + serialized KV/recurrent state bytes.
#[derive(Debug, Clone)]
pub struct StateCheckpoint {
    pub tokens: Vec<u32>,
    pub state_bytes: Vec<u8>,
}

/// In-memory ring of periodic state checkpoints spaced by at least `min_step` tokens.
/// Lets hybrid recurrent models (like NemoChonk GDP / Qwen4 GDN) roll back to the
/// nearest checkpoint when regenerating or editing a turn back in a long chat.
#[derive(Debug, Clone)]
pub struct StateCheckpointRing {
    max_entries: usize,
    min_step: usize,
    entries: Vec<StateCheckpoint>,
}

impl StateCheckpointRing {
    pub fn new(max_entries: usize, min_step: usize) -> Self {
        Self {
            max_entries,
            min_step: min_step.max(1),
            entries: Vec::new(),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.max_entries > 0
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn should_snapshot(&self, pos: usize) -> bool {
        if self.max_entries == 0 || pos < self.min_step {
            return false;
        }
        match self.entries.last() {
            None => true,
            Some(last) => pos >= last.tokens.len() + self.min_step,
        }
    }

    pub fn push(&mut self, tokens: Vec<u32>, state_bytes: Vec<u8>) {
        if self.max_entries == 0 {
            return;
        }
        // Keep entries strictly increasing in length; drop any stale tail >= new len.
        self.entries.retain(|e| e.tokens.len() < tokens.len());
        self.entries.push(StateCheckpoint { tokens, state_bytes });
        if self.entries.len() > self.max_entries {
            let extra = self.entries.len() - self.max_entries;
            self.entries.drain(0..extra);
        }
    }

    /// Find the longest checkpoint whose token slice is a strict prefix of `prompt`
    /// (leaving at least 1 token to evaluate for the next logits).
    pub fn find_best_prefix(&self, prompt: &[u32]) -> Option<&StateCheckpoint> {
        self.entries
            .iter()
            .rev()
            .find(|e| e.tokens.len() < prompt.len() && prompt.starts_with(&e.tokens))
    }
}

/// Experimental disk-backed prompt/KV cache directory (`--cache-disk`).
/// Persists evicted prompt state blobs keyed by token-prefix hash with LRU size cap.
#[derive(Debug, Clone)]
pub struct DiskPromptCache {
    dir: PathBuf,
    max_bytes: u64,
    min_tokens: usize,
}

impl DiskPromptCache {
    pub fn open(dir: impl AsRef<Path>, max_mib: usize, min_tokens: usize) -> Result<Self, String> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)
            .map_err(|e| format!("Failed to create --cache-disk dir {}: {e}", dir.display()))?;
        Ok(Self {
            dir,
            max_bytes: (max_mib as u64) * 1024 * 1024,
            min_tokens,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn min_tokens(&self) -> usize {
        self.min_tokens
    }

    fn entry_path(&self, model_tag: &str, token_hash: u64, n_tokens: usize) -> PathBuf {
        let safe_tag: String = model_tag
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect();
        self.dir.join(format!("{safe_tag}_{n_tokens}_{token_hash:016x}.lsc"))
    }

    /// Save a state snapshot if `tokens.len() >= min_tokens`. Evicts oldest files when over `max_bytes`.
    pub fn save(&self, model_tag: &str, tokens: &[u32], state_bytes: &[u8]) -> Result<bool, String> {
        if tokens.len() < self.min_tokens || tokens.is_empty() {
            return Ok(false);
        }
        let h = hash_tokens(tokens);
        let path = self.entry_path(model_tag, h, tokens.len());
        let tmp = path.with_extension("lsc.tmp");
        {
            let mut f = File::create(&tmp)
                .map_err(|e| format!("cache-disk create {}: {e}", tmp.display()))?;
            f.write_all(DISK_CACHE_MAGIC).map_err(|e| e.to_string())?;
            f.write_all(&(tokens.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&(state_bytes.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
            for &t in tokens {
                f.write_all(&t.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            f.write_all(state_bytes).map_err(|e| e.to_string())?;
            f.flush().map_err(|e| e.to_string())?;
        }
        fs::rename(&tmp, &path)
            .map_err(|e| format!("cache-disk rename {}: {e}", path.display()))?;
        self.enforce_size_limit();
        Ok(true)
    }

    /// Find and load the longest cached entry whose token sequence is a strict prefix of `prompt`.
    pub fn load_best_prefix(&self, model_tag: &str, prompt: &[u32]) -> Option<StateCheckpoint> {
        if prompt.len() <= self.min_tokens {
            return None;
        }
        let safe_tag: String = model_tag
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect();
        let prefix = format!("{safe_tag}_");
        let mut candidates: Vec<(usize, PathBuf)> = Vec::new();
        let entries = fs::read_dir(&self.dir).ok()?;
        for ent in entries.flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) != Some("lsc") {
                continue;
            }
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else { continue; };
            if !name.starts_with(&prefix) {
                continue;
            }
            let rest = &name[prefix.len()..];
            let Some((n_str, _)) = rest.split_once('_') else { continue; };
            let Ok(n_toks) = n_str.parse::<usize>() else { continue; };
            if n_toks >= self.min_tokens && n_toks < prompt.len() {
                candidates.push((n_toks, p));
            }
        }
        candidates.sort_by(|a, b| b.0.cmp(&a.0));
        for (_n_toks, path) in candidates {
            if let Ok(cp) = Self::read_entry(&path) {
                if cp.tokens.len() < prompt.len() && prompt.starts_with(&cp.tokens) {
                    return Some(cp);
                }
            }
        }
        None
    }

    fn read_entry(path: &Path) -> Result<StateCheckpoint, String> {
        let mut f = File::open(path).map_err(|e| e.to_string())?;
        let mut hdr = [0u8; 24];
        f.read_exact(&mut hdr).map_err(|e| e.to_string())?;
        if &hdr[0..8] != DISK_CACHE_MAGIC {
            return Err("bad cache magic".into());
        }
        let n_toks = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
        let state_len = u64::from_le_bytes(hdr[16..24].try_into().unwrap()) as usize;
        let mut tok_bytes = vec![0u8; n_toks * 4];
        f.read_exact(&mut tok_bytes).map_err(|e| e.to_string())?;
        let mut tokens = Vec::with_capacity(n_toks);
        for chunk in tok_bytes.chunks_exact(4) {
            tokens.push(u32::from_le_bytes(chunk.try_into().unwrap()));
        }
        let mut state_bytes = vec![0u8; state_len];
        f.read_exact(&mut state_bytes).map_err(|e| e.to_string())?;
        Ok(StateCheckpoint { tokens, state_bytes })
    }

    fn enforce_size_limit(&self) {
        if self.max_bytes == 0 {
            return;
        }
        let Ok(entries) = fs::read_dir(&self.dir) else { return; };
        let mut files: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
        let mut total: u64 = 0;
        for ent in entries.flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) != Some("lsc") {
                continue;
            }
            if let Ok(meta) = ent.metadata() {
                let sz = meta.len();
                let mt = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                total += sz;
                files.push((mt, sz, p));
            }
        }
        if total <= self.max_bytes {
            return;
        }
        files.sort_by_key(|(t, _, _)| *t);
        for (_, sz, p) in files {
            if total <= self.max_bytes {
                break;
            }
            if fs::remove_file(&p).is_ok() {
                total = total.saturating_sub(sz);
            }
        }
    }
}
