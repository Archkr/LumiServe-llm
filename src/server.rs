//! Zero-dependency OpenAI-compatible HTTP/1.1 + SSE inference server for LumiServe-llm.
//!
//! Designed for local frontends like Lumiverse, SillyTavern, OpenWebUI, and OpenAI SDKs:
//! - `GET  /health`
//! - `GET  /v1/models` (alias `/models`)
//! - `GET  /props` (reports `n_ctx` for frontend auto-detection)
//! - `POST /v1/chat/completions` (alias `/chat/completions`, streaming SSE & non-streaming)
//! - `POST /v1/completions` (alias `/completions`, streaming SSE & non-streaming)
//! - `POST /tokenize` (token count / IDs helper)
//! - Full CORS preflight (`OPTIONS`) & headers
//! - Incremental prefix KV/GDP/GDN cache reuse across multi-turn conversations
//! - `[THINK]...[/THINK]` & `<think>...</think>` -> `reasoning_content` extraction
//! - Early abort on custom stop strings or client TCP disconnect

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::disk_cache::{DiskPromptCache, StateCheckpointRing};
use crate::grammar::{JsonConstraint, parse_tool_calls};
use crate::model::{LlmModel, ModelArch};
use crate::nemochonk::NemoChonkModel;
use crate::profiler::RunStats;
use crate::qwen4::Qwen4Model;
use crate::sampler::{Sampler, SamplerConfig};
use crate::spec::{SpecMode, generate_incremental_abortable};
use crate::tokenizer::{ChatMessage, Tokenizer};
use crate::vision::{IMAGE_SENTINEL, MultimodalPrompt, build_multimodal_prompt};

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Configuration & Engine Abstraction
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningFormat {
    Auto,
    None,
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_id: String,
    pub model_path: String,
    pub default_max_tokens: usize,
    pub default_sampler: SamplerConfig,
    pub default_think: Option<bool>,
    pub spec_mode: SpecMode,
    pub reasoning_format: ReasoningFormat,
    pub reasoning_preserve: bool,
    pub reasoning_budget: Option<usize>,
    pub reasoning_budget_message: Option<String>,
    pub cache_disk: Option<DiskPromptCache>,
    pub ctx_checkpoints: usize,
    pub checkpoint_min_step: usize,
}

pub enum ServeEngine {
    NemoChonk(Box<NemoChonkModel>),
    Qwen4(Box<Qwen4Model>),
    Generic {
        model: Box<LlmModel>,
        draft: Option<Box<LlmModel>>,
        committed_tokens: Vec<u32>,
    },
}

impl ServeEngine {
    pub fn tokenizer(&self) -> &Tokenizer {
        match self {
            ServeEngine::NemoChonk(m) => &m.tokenizer,
            ServeEngine::Qwen4(m) => &m.tokenizer,
            ServeEngine::Generic { model, .. } => &model.tokenizer,
        }
    }

    pub fn max_ctx(&self) -> usize {
        match self {
            ServeEngine::NemoChonk(m) => m.max_seq,
            ServeEngine::Qwen4(m) => m.max_seq,
            ServeEngine::Generic { model, .. } => model.kv.max_seq,
        }
    }

    pub fn arch_name(&self) -> &str {
        self.tokenizer().arch.as_str()
    }

    pub fn has_vision(&self) -> bool {
        match self {
            ServeEngine::NemoChonk(m) => m.vision.is_some(),
            ServeEngine::Qwen4(m) => m.vision.is_some(),
            ServeEngine::Generic { .. } => false,
        }
    }

    pub fn build_multimodal_prompt(
        &mut self,
        formatted: &str,
        image_sources: &[String],
    ) -> Result<MultimodalPrompt, String> {
        if image_sources.is_empty() {
            return Ok(MultimodalPrompt::text_only(self.tokenizer().encode(formatted, None)));
        }
        match self {
            ServeEngine::Qwen4(m) => {
                let max_ctx = m.max_seq;
                let Some(ref mut vis) = m.vision else {
                    return Err("This request contains images, but no vision projector (--mmproj) is loaded. Place mmproj*.gguf next to the model or pass --mmproj <path>.".into());
                };
                build_multimodal_prompt(formatted, image_sources, &m.tokenizer, vis, max_ctx)
            }
            ServeEngine::NemoChonk(m) => {
                let max_ctx = m.max_seq;
                let Some(ref mut vis) = m.vision else {
                    return Err("This request contains images, but no vision projector (--mmproj) is loaded for NemoChonk. Place a Pixtral mmproj*.gguf next to the model or pass --mmproj <path>.".into());
                };
                build_multimodal_prompt(formatted, image_sources, &m.tokenizer, vis, max_ctx)
            }
            ServeEngine::Generic { .. } => {
                Err("Vision inputs are currently supported for Qwen4 (qwen4exp) and NemoChonk (nemochonk) with an mmproj GGUF.".into())
            }
        }
    }

    /// Run multimodal generation with prefix cache reuse, prefill progress/abort, and decode early-abort.
    pub fn generate_incremental_mm<P, F>(
        &mut self,
        prompt: &MultimodalPrompt,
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
        match self {
            ServeEngine::NemoChonk(m) => {
                m.generate_incremental_mm(prompt, max_new_tokens, sampler, spec_mode, on_prefill, on_token)
            }
            ServeEngine::Qwen4(m) => {
                m.generate_incremental_mm(prompt, max_new_tokens, sampler, spec_mode, on_prefill, on_token)
            }
            ServeEngine::Generic { .. } => {
                if prompt.has_images() {
                    return Err("Vision inputs are not supported on generic engine".into());
                }
                self.generate_incremental(&prompt.tokens, max_new_tokens, sampler, spec_mode, on_prefill, on_token)
            }
        }
    }

    /// Run generation with prefix cache reuse, prefill progress/abort, and decode early-abort.
    /// Returns `(generated_tokens, reused_prefix_tokens, stats)`.
    pub fn generate_incremental<P, F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampler: &mut Sampler,
        spec_mode: SpecMode,
        mut on_prefill: P,
        on_token: F,
    ) -> Result<(Vec<u32>, usize, RunStats), String>
    where
        P: FnMut(usize, usize, usize) -> bool,
        F: FnMut(u32, &Tokenizer) -> bool,
    {
        match self {
            ServeEngine::NemoChonk(m) => {
                m.generate_incremental(prompt_tokens, max_new_tokens, sampler, spec_mode, on_prefill, on_token)
            }
            ServeEngine::Qwen4(m) => {
                m.generate_incremental(prompt_tokens, max_new_tokens, sampler, spec_mode, on_prefill, on_token)
            }
            ServeEngine::Generic { model, draft, committed_tokens } => {
                if prompt_tokens.is_empty() {
                    return Err("Prompt tokenized to 0 tokens".into());
                }
                if prompt_tokens.len() >= model.kv.max_seq {
                    return Err(format!(
                        "Prompt length ({} tokens) exceeds context limit ({})",
                        prompt_tokens.len(),
                        model.kv.max_seq
                    ));
                }

                let is_recurrent = model.cfg.arch == ModelArch::Lfm2Moe;
                let (reset_kv, reused) = if is_recurrent {
                    if !committed_tokens.is_empty()
                        && model.kv.pos == committed_tokens.len()
                        && prompt_tokens.len() > committed_tokens.len()
                        && prompt_tokens.starts_with(committed_tokens)
                    {
                        (false, committed_tokens.len())
                    } else {
                        (true, 0)
                    }
                } else if !committed_tokens.is_empty() && model.kv.pos == committed_tokens.len() {
                    let mut common = 0usize;
                    let lim = committed_tokens.len().min(prompt_tokens.len().saturating_sub(1));
                    while common < lim && committed_tokens[common] == prompt_tokens[common] {
                        common += 1;
                    }
                    if common > 0 {
                        model.rollback_kv(common);
                        if let Some(d) = draft.as_deref_mut() {
                            if d.kv.pos > common {
                                d.rollback_kv(common);
                            }
                        }
                        committed_tokens.truncate(common);
                        (false, common)
                    } else {
                        (true, 0)
                    }
                } else {
                    (true, 0)
                };

                let mut history = if reset_kv {
                    Vec::new()
                } else {
                    prompt_tokens[..reused].to_vec()
                };
                let delta = &prompt_tokens[reused..];
                let (generated, stats) = generate_incremental_abortable(
                    model,
                    draft.as_deref_mut(),
                    delta,
                    &mut history,
                    reset_kv,
                    max_new_tokens,
                    sampler,
                    spec_mode,
                    |done, total| on_prefill(done, total, reused),
                    on_token,
                )?;
                let committed_len = model.kv.pos.min(history.len());
                committed_tokens.clear();
                committed_tokens.extend_from_slice(&history[..committed_len]);
                Ok((generated, reused, stats))
            }
        }
    }
}

// ============================================================================
// Zero-Dependency JSON Parser & Serializer (RFC 8259)
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn parse(input: &str) -> Result<Self, String> {
        let mut p = JsonParser { bytes: input.as_bytes(), pos: 0, depth: 0 };
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("Trailing characters in JSON at byte {}", p.pos));
        }
        Ok(val)
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(entries) => entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonValue::Number(n) if n.is_finite() => Some(*n as i64),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn to_json_string(&self) -> String {
        match self {
            JsonValue::Null => "null".to_string(),
            JsonValue::Bool(b) => if *b { "true" } else { "false" }.to_string(),
            JsonValue::Number(n) => {
                if n.is_finite() {
                    if n.fract() == 0.0 && n.abs() < 1e15 {
                        format!("{}", *n as i64)
                    } else {
                        format!("{n}")
                    }
                } else {
                    "null".to_string()
                }
            }
            JsonValue::String(s) => json_quote(s),
            JsonValue::Array(arr) => {
                let mut out = String::from("[");
                for (i, v) in arr.iter().enumerate() {
                    if i > 0 { out.push(','); }
                    out.push_str(&v.to_json_string());
                }
                out.push(']');
                out
            }
            JsonValue::Object(entries) => {
                let mut out = String::from("{");
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 { out.push(','); }
                    out.push_str(&json_quote(k));
                    out.push(':');
                    out.push_str(&v.to_json_string());
                }
                out.push('}');
                out
            }
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        if self.depth > 128 {
            return Err("JSON nesting depth exceeded".into());
        }
        let b = self.peek().ok_or_else(|| "Unexpected end of JSON".to_string())?;
        match b {
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(format!("Unexpected byte 0x{:02x} at position {}", b, self.pos)),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("Invalid JSON literal at byte {}", self.pos))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("Truncated \\uXXXX escape".into());
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "Invalid UTF-8 in \\uXXXX escape".to_string())?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| format!("Invalid hex escape \\u{s}"))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("Expected '\"' at byte {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        let mut chunk_start = self.pos;

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                if self.pos > chunk_start {
                    let s = std::str::from_utf8(&self.bytes[chunk_start..self.pos])
                        .map_err(|_| "Invalid UTF-8 in JSON string".to_string())?;
                    out.push_str(s);
                }
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos > chunk_start {
                    let s = std::str::from_utf8(&self.bytes[chunk_start..self.pos])
                        .map_err(|_| "Invalid UTF-8 in JSON string".to_string())?;
                    out.push_str(s);
                }
                self.pos += 1;
                let esc = *self.bytes.get(self.pos).ok_or_else(|| "Truncated escape".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // High surrogate -> expect \uXXXX low surrogate
                            if self.pos + 2 <= self.bytes.len()
                                && self.bytes[self.pos] == b'\\'
                                && self.bytes[self.pos + 1] == b'u'
                            {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    let cp = 0x10000
                                        + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                    out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                                } else {
                                    out.push('\u{FFFD}');
                                }
                            } else {
                                out.push('\u{FFFD}');
                            }
                        } else if let Some(c) = char::from_u32(code as u32) {
                            out.push(c);
                        } else {
                            out.push('\u{FFFD}');
                        }
                    }
                    other => return Err(format!("Invalid JSON escape \\{}", other as char)),
                }
                chunk_start = self.pos;
            } else {
                self.pos += 1;
            }
        }
        Err("Unterminated JSON string".into())
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digit_start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == digit_start {
            return Err(format!("Invalid JSON number at byte {start}"));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "Invalid UTF-8 in number".to_string())?;
        let n: f64 = s.parse().map_err(|_| format!("Invalid JSON number '{s}'"))?;
        Ok(JsonValue::Number(n))
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        self.depth += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let v = self.parse_value()?;
            items.push(v);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(format!("Expected ',' or ']' in JSON array at byte {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        self.depth += 1;
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("Expected ':' after object key at byte {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => return Err(format!("Expected ',' or '}}' in JSON object at byte {}", self.pos)),
            }
        }
    }
}

/// Escape a string as a JSON string literal (including surrounding quotes).
pub fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// ============================================================================
// Incremental UTF-8 Decoder, Stop-Sequence Filter & Reasoning Splitter
// ============================================================================

pub struct Utf8Streamer {
    pending: Vec<u8>,
}

impl Utf8Streamer {
    pub fn new() -> Self {
        Self { pending: Vec::new() }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_owned();
                self.pending.clear();
                out
            }
            Err(e) => {
                let mut out = String::new();
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(std::str::from_utf8(&self.pending[..valid]).unwrap_or(""));
                    self.pending.drain(..valid);
                }
                if e.error_len().is_some() {
                    out.push_str(&String::from_utf8_lossy(&self.pending));
                    self.pending.clear();
                }
                out
            }
        }
    }

    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

/// Streaming stop-sequence detector with minimal UTF-8-safe holdback.
pub struct StopFilter {
    stops: Vec<String>,
    max_len: usize,
    buf: String,
    pub hit: bool,
}

impl StopFilter {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self { stops, max_len, buf: String::new(), hit: false }
    }

    /// Push newly decoded UTF-8 text; returns `(safe_text_to_emit, hit_stop)`.
    pub fn push(&mut self, piece: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (piece.to_owned(), false);
        }
        self.buf.push_str(piece);

        // Find the earliest stop sequence match in `self.buf`.
        let mut earliest: Option<usize> = None;
        for st in &self.stops {
            if let Some(pos) = self.buf.find(st.as_str()) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(pos),
                    None => pos,
                });
            }
        }
        if let Some(pos) = earliest {
            let safe = self.buf[..pos].to_owned();
            self.buf.clear();
            self.hit = true;
            return (safe, true);
        }

        // Hold back at most `max_len - 1` trailing bytes (on a UTF-8 char boundary).
        let hold = self.max_len.saturating_sub(1);
        if self.buf.len() <= hold {
            return (String::new(), false);
        }
        let mut cut = self.buf.len() - hold;
        while cut > 0 && !self.buf.is_char_boundary(cut) {
            cut -= 1;
        }
        let safe = self.buf[..cut].to_owned();
        self.buf.drain(..cut);
        (safe, false)
    }

    pub fn finish(&mut self) -> String {
        if self.hit || self.buf.is_empty() {
            self.buf.clear();
            return String::new();
        }
        std::mem::take(&mut self.buf)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThinkState {
    Disabled,
    Start,
    InThink(&'static str), // expected closing tag ("[/THINK]" or "</think>")
    Content,
}

/// Streaming splitter for `[THINK]...[/THINK]` and `<think>...</think>` reasoning blocks.
pub struct ReasoningSplitter {
    state: ThinkState,
    buf: String,
}

impl ReasoningSplitter {
    pub fn new(format: ReasoningFormat, starts_in_think_close: Option<&'static str>) -> Self {
        let state = match format {
            ReasoningFormat::None => ThinkState::Disabled,
            ReasoningFormat::Auto => match starts_in_think_close {
                Some(close_tag) => ThinkState::InThink(close_tag),
                None => ThinkState::Start,
            },
        };
        Self { state, buf: String::new() }
    }

    /// Push text chunk; returns `(reasoning_delta, content_delta)`.
    pub fn push(&mut self, piece: &str) -> (String, String) {
        if piece.is_empty() {
            return (String::new(), String::new());
        }
        match self.state {
            ThinkState::Disabled | ThinkState::Content => (String::new(), piece.to_owned()),
            ThinkState::Start => {
                self.buf.push_str(piece);
                let trimmed_start = self.buf.trim_start_matches([' ', '\t', '\r', '\n']);
                if trimmed_start.is_empty() {
                    // Still only leading whitespace; wait unless abnormally long
                    if self.buf.len() > 32 {
                        self.state = ThinkState::Content;
                        return (String::new(), std::mem::take(&mut self.buf));
                    }
                    return (String::new(), String::new());
                }
                for &(open, close) in &[("[THINK]", "[/THINK]"), ("<think>", "</think>")] {
                    if let Some(rest) = trimmed_start.strip_prefix(open) {
                        let rest_owned = rest.to_owned();
                        self.buf.clear();
                        self.state = ThinkState::InThink(close);
                        return self.push(&rest_owned);
                    }
                    if open.starts_with(trimmed_start) {
                        // Partial opening tag still arriving
                        return (String::new(), String::new());
                    }
                }
                // Definitely not a think tag -> flush as normal content
                self.state = ThinkState::Content;
                (String::new(), std::mem::take(&mut self.buf))
            }
            ThinkState::InThink(close_tag) => {
                self.buf.push_str(piece);
                if let Some(pos) = self.buf.find(close_tag) {
                    let reasoning = self.buf[..pos].to_owned();
                    let after = self.buf[pos + close_tag.len()..].to_owned();
                    self.buf.clear();
                    self.state = ThinkState::Content;
                    return (reasoning, after);
                }
                let hold = close_tag.len().saturating_sub(1);
                if self.buf.len() <= hold {
                    return (String::new(), String::new());
                }
                let mut cut = self.buf.len() - hold;
                while cut > 0 && !self.buf.is_char_boundary(cut) {
                    cut -= 1;
                }
                let reasoning = self.buf[..cut].to_owned();
                self.buf.drain(..cut);
                (reasoning, String::new())
            }
        }
    }

    pub fn phase_label(&self) -> &'static str {
        match self.state {
            ThinkState::InThink(_) => "thinking",
            ThinkState::Start => "starting",
            ThinkState::Disabled | ThinkState::Content => "content",
        }
    }

    pub fn finish(&mut self) -> (String, String) {
        if self.buf.is_empty() {
            return (String::new(), String::new());
        }
        let rem = std::mem::take(&mut self.buf);
        match self.state {
            ThinkState::InThink(_) => (rem, String::new()),
            _ => (String::new(), rem),
        }
    }
}

// ============================================================================
// HTTP/1.1 Request Parsing & Response Helpers
// ============================================================================

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024; // 64 MiB (plenty for 50K+ token RP prompts)

fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| format!("clone: {e}"))?);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line).map_err(|e| format!("read request line: {e}"))?;
    if n == 0 {
        return Ok(None);
    }
    let trimmed = request_line.trim_end_matches(['\r', '\n']);
    let mut parts = trimmed.split_whitespace();
    let method = parts.next().ok_or_else(|| "Empty HTTP method".to_string())?.to_uppercase();
    let raw_path = parts.next().ok_or_else(|| "Missing HTTP path".to_string())?;
    let path = raw_path.split('?').next().unwrap_or(raw_path).to_string();

    let mut headers: HashMap<String, String> = HashMap::new();
    let mut total_hdr = request_line.len();
    loop {
        let mut line = String::new();
        let rn = reader.read_line(&mut line).map_err(|e| format!("read header: {e}"))?;
        if rn == 0 {
            break;
        }
        total_hdr += rn;
        if total_hdr > MAX_HEADER_BYTES {
            return Err("HTTP headers too large".into());
        }
        let t = line.trim_end_matches(['\r', '\n']);
        if t.is_empty() {
            break;
        }
        if let Some((k, v)) = t.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    if headers
        .get("expect")
        .map(|v| v.to_ascii_lowercase().contains("100-continue"))
        .unwrap_or(false)
    {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);

    let mut body = Vec::new();
    if is_chunked {
        loop {
            let mut sz_line = String::new();
            if reader.read_line(&mut sz_line).map_err(|e| format!("read chunk size: {e}"))? == 0 {
                break;
            }
            let sz_hex = sz_line.trim().split(';').next().unwrap_or("").trim();
            let chunk_len = usize::from_str_radix(sz_hex, 16)
                .map_err(|_| format!("Invalid chunk size '{sz_hex}'"))?;
            if chunk_len == 0 {
                let mut crlf = String::new();
                let _ = reader.read_line(&mut crlf);
                break;
            }
            if body.len() + chunk_len > MAX_BODY_BYTES {
                return Err("HTTP chunked body exceeds 64 MiB limit".into());
            }
            let prev_len = body.len();
            body.resize(prev_len + chunk_len, 0);
            reader.read_exact(&mut body[prev_len..]).map_err(|e| format!("read chunk data: {e}"))?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if let Some(cl_str) = headers.get("content-length") {
        let content_len: usize = cl_str.parse().map_err(|_| format!("Bad Content-Length: {cl_str}"))?;
        if content_len > MAX_BODY_BYTES {
            return Err("HTTP body exceeds 64 MiB limit".into());
        }
        body.resize(content_len, 0);
        reader.read_exact(&mut body).map_err(|e| format!("read body: {e}"))?;
    }

    Ok(Some(HttpRequest { method, path, body }))
}

fn cors_headers() -> &'static str {
    "Access-Control-Allow-Origin: *\r\n\
     Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
     Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, Accept\r\n"
}

fn write_json_response(stream: &mut TcpStream, status: u16, status_text: &str, json_body: &str) {
    let hdr = format!(
        "HTTP/1.1 {status} {status_text}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         {}Connection: close\r\n\r\n",
        json_body.len(),
        cors_headers()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(json_body.as_bytes());
    let _ = stream.flush();
}

fn write_error(stream: &mut TcpStream, status: u16, status_text: &str, msg: &str, err_type: &str) {
    let body = format!(
        "{{\"error\":{{\"message\":{},\"type\":{},\"code\":{}}}}}",
        json_quote(msg),
        json_quote(err_type),
        status
    );
    write_json_response(stream, status, status_text, &body);
}

fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream; charset=utf-8\r\n\
         Cache-Control: no-cache\r\n\
         X-Accel-Buffering: no\r\n\
         {}Connection: close\r\n\r\n",
        cors_headers()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn write_sse_data(stream: &mut TcpStream, payload: &str) -> std::io::Result<()> {
    stream.write_all(b"data: ")?;
    stream.write_all(payload.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn next_req_id(prefix: &str) -> (String, u64) {
    let seq = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let ts = unix_timestamp();
    (format!("{prefix}-{ts}-{seq}"), seq)
}

// ============================================================================
// OpenAI Request Parsing Helpers
// ============================================================================

fn extract_image_part_url(part: &JsonValue) -> Option<String> {
    let ptype = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match ptype {
        "image_url" | "input_image" => {
            if let Some(iu) = part.get("image_url") {
                if let Some(s) = iu.as_str() {
                    return Some(s.to_string());
                }
                if let Some(s) = iu.get("url").and_then(|v| v.as_str()) {
                    return Some(s.to_string());
                }
            }
            if let Some(s) = part.get("url").and_then(|v| v.as_str()) {
                return Some(s.to_string());
            }
            None
        }
        "image" => {
            if let Some(s) = part.get("image").and_then(|v| v.as_str()) {
                return Some(s.to_string());
            }
            if let Some(s) = part.get("url").and_then(|v| v.as_str()) {
                return Some(s.to_string());
            }
            if let Some(src) = part.get("source") {
                if let Some(data) = src.get("data").and_then(|v| v.as_str()) {
                    let mime = src
                        .get("media_type")
                        .and_then(|v| v.as_str())
                        .unwrap_or("image/png");
                    if data.starts_with("data:") {
                        return Some(data.to_string());
                    }
                    return Some(format!("data:{mime};base64,{data}"));
                }
            }
            None
        }
        _ => None,
    }
}

fn extract_message_content_mm(val: &JsonValue, images: &mut Vec<String>) -> String {
    match val {
        JsonValue::String(s) => s.clone(),
        JsonValue::Null => String::new(),
        JsonValue::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(img_url) = extract_image_part_url(p) {
                    images.push(img_url);
                    out.push_str(IMAGE_SENTINEL);
                } else if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                    out.push_str(t);
                } else if let Some(s) = p.as_str() {
                    out.push_str(s);
                }
            }
            out
        }
        _ => String::new(),
    }
}

pub fn parse_messages_mm(req: &JsonValue) -> Result<(Vec<ChatMessage>, Vec<String>), String> {
    let arr = req
        .get("messages")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "Missing or invalid 'messages' array".to_string())?;
    let mut msgs = Vec::with_capacity(arr.len());
    let mut images = Vec::new();
    for item in arr {
        let role = item
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("user")
            .to_string();
        let mut content = item
            .get("content")
            .map(|c| extract_message_content_mm(c, &mut images))
            .unwrap_or_default();
        // Also support Ollama/SillyTavern top-level `message.images: [...]`
        if let Some(extra_imgs) = item.get("images").and_then(|v| v.as_array()) {
            let mut prefix = String::new();
            for img in extra_imgs {
                if let Some(s) = img.as_str() {
                    images.push(s.to_string());
                    prefix.push_str(IMAGE_SENTINEL);
                }
            }
            if !prefix.is_empty() {
                prefix.push_str(&content);
                content = prefix;
            }
        }
        let reasoning_content = item
            .get("reasoning_content")
            .or_else(|| item.get("reasoning"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string());
        msgs.push(ChatMessage { role, content, reasoning_content });
    }
    Ok((msgs, images))
}

fn parse_stop_sequences(req: &JsonValue) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(v) = req.get("stop") {
        match v {
            JsonValue::String(s) if !s.is_empty() => out.push(s.clone()),
            JsonValue::Array(arr) => {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        if !s.is_empty() {
                            out.push(s.to_string());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn parse_sampler_and_limits(
    req: &JsonValue,
    cfg: &ServerConfig,
    seq_num: u64,
) -> (SamplerConfig, usize, bool, bool, Option<String>, Option<bool>) {
    let mut sc = cfg.default_sampler.clone();

    if let Some(t) = req.get("temperature").and_then(|v| v.as_f64()) {
        sc.temperature = (t as f32).max(0.0);
    }
    if let Some(p) = req.get("top_p").and_then(|v| v.as_f64()) {
        sc.top_p = (p as f32).clamp(0.01, 1.0);
    }
    if let Some(k) = req.get("top_k").and_then(|v| v.as_i64()) {
        sc.top_k = if k <= 0 { usize::MAX } else { k as usize };
    }
    if let Some(mp) = req.get("min_p").and_then(|v| v.as_f64()) {
        sc.min_p = (mp as f32).clamp(0.0, 1.0);
    }
    if let Some(rp) = req
        .get("repeat_penalty")
        .or_else(|| req.get("repetition_penalty"))
        .and_then(|v| v.as_f64())
    {
        sc.repeat_penalty = (rp as f32).clamp(0.5, 5.0);
    }
    if let Some(rln) = req.get("repeat_last_n").and_then(|v| v.as_i64()) {
        if rln > 0 {
            sc.repeat_last_n = rln as usize;
        }
    }
    if let Some(pp) = req.get("presence_penalty").and_then(|v| v.as_f64()) {
        sc.presence_penalty = (pp as f32).clamp(-2.0, 2.0);
    }
    if let Some(fp) = req.get("frequency_penalty").and_then(|v| v.as_f64()) {
        sc.frequency_penalty = (fp as f32).clamp(-2.0, 2.0);
    }
    if let Some(dm) = req.get("dry_multiplier").and_then(|v| v.as_f64()) {
        sc.dry_multiplier = (dm as f32).max(0.0);
    }
    if let Some(db) = req.get("dry_base").and_then(|v| v.as_f64()) {
        sc.dry_base = (db as f32).max(1.01);
    }
    if let Some(dal) = req.get("dry_allowed_length").and_then(|v| v.as_i64()) {
        if dal >= 0 {
            sc.dry_allowed_length = dal as usize;
        }
    }
    if let Some(dpln) = req.get("dry_penalty_last_n").and_then(|v| v.as_i64()) {
        if dpln > 0 {
            sc.dry_penalty_last_n = dpln as usize;
        }
    }
    if let Some(xp) = req.get("xtc_probability").and_then(|v| v.as_f64()) {
        sc.xtc_probability = (xp as f32).clamp(0.0, 1.0);
    }
    if let Some(xt) = req.get("xtc_threshold").and_then(|v| v.as_f64()) {
        sc.xtc_threshold = (xt as f32).clamp(0.0, 1.0);
    }
    if let Some(seed_val) = req.get("seed").and_then(|v| v.as_i64()) {
        if seed_val >= 0 {
            sc.seed = seed_val as u64;
        } else {
            sc.seed = unix_timestamp().wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seq_num.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        }
    } else if sc.temperature > 1e-6 {
        // Vary non-greedy samples per request when no explicit seed was supplied
        sc.seed = unix_timestamp().wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seq_num.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }

    let max_tokens = req
        .get("max_completion_tokens")
        .or_else(|| req.get("max_tokens"))
        .or_else(|| req.get("n_predict"))
        .and_then(|v| v.as_i64())
        .filter(|&n| n > 0)
        .map(|n| n as usize)
        .unwrap_or(cfg.default_max_tokens);

    let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = req
        .get("stream_options")
        .and_then(|so| so.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let reasoning_effort = req
        .get("reasoning_effort")
        .or_else(|| req.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort")))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let think_override = req
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        .or(cfg.default_think);

    (sc, max_tokens, stream, include_usage, reasoning_effort, think_override)
}

/// Detect whether the formatted prompt already opens a reasoning block (e.g. ends with `<think>\n` or `[THINK]`).
fn prompt_opens_think_tag(formatted_prompt: &str) -> Option<&'static str> {
    let trimmed = formatted_prompt.trim_end_matches([' ', '\t', '\r', '\n']);
    if trimmed.ends_with("[THINK]") {
        Some("[/THINK]")
    } else if trimmed.ends_with("<think>") {
        Some("</think>")
    } else {
        None
    }
}

struct PrefillProgress {
    t_start: Instant,
    last_log: Instant,
    last_keepalive: Instant,
    sse_stream: Option<TcpStream>,
    aborted: bool,
}

impl PrefillProgress {
    fn new(sse_stream: Option<TcpStream>) -> Self {
        let now = Instant::now();
        Self {
            t_start: now,
            last_log: now,
            last_keepalive: now,
            sse_stream,
            aborted: false,
        }
    }

    /// Returns `false` if SSE keep-alive write failed (client disconnected during prefill).
    fn on_chunk(&mut self, eval_done: usize, eval_total: usize, reused: usize) -> bool {
        let now = Instant::now();
        let dt = now.duration_since(self.t_start).as_secs_f64().max(1e-6);
        if eval_done >= eval_total {
            let tps = eval_total as f64 / dt;
            eprintln!(
                "[serve]    prefill done: {} tok (reused: {}, eval: {}) in {:.2}s ({:.1} T/s) -> decoding...",
                reused + eval_total,
                reused,
                eval_total,
                dt,
                tps,
            );
            return true;
        }
        if now.duration_since(self.last_log) >= Duration::from_millis(1500) {
            self.last_log = now;
            let pct = 100.0 * (eval_done as f64) / (eval_total.max(1) as f64);
            let tps = eval_done as f64 / dt;
            let rem_s = (eval_total.saturating_sub(eval_done) as f64) / tps.max(1e-6);
            if reused > 0 {
                eprintln!(
                    "[serve]    prefill {eval_done}/{eval_total} tok ({pct:.1}%, +{reused} cached) | {tps:.1} T/s | elapsed {dt:.1}s | ETA {rem_s:.0}s"
                );
            } else {
                eprintln!(
                    "[serve]    prefill {eval_done}/{eval_total} tok ({pct:.1}%) | {tps:.1} T/s | elapsed {dt:.1}s | ETA {rem_s:.0}s"
                );
            }
        }
        if now.duration_since(self.last_keepalive) >= Duration::from_secs(5) {
            self.last_keepalive = now;
            if let Some(ref mut s) = self.sse_stream {
                let comment = format!(": prefill {eval_done}/{eval_total}\n\n");
                if s.write_all(comment.as_bytes()).is_err() || s.flush().is_err() {
                    self.aborted = true;
                    return false;
                }
            }
        }
        true
    }
}

struct DecodeProgress {
    t_first_tok: Option<Instant>,
    last_log: Instant,
    toks: usize,
    max_tokens: usize,
}

impl DecodeProgress {
    fn new(max_tokens: usize) -> Self {
        Self {
            t_first_tok: None,
            last_log: Instant::now(),
            toks: 0,
            max_tokens,
        }
    }

    fn on_token(&mut self, phase: &str) {
        let now = Instant::now();
        self.toks += 1;
        if self.t_first_tok.is_none() {
            self.t_first_tok = Some(now);
            self.last_log = now;
            return;
        }
        if now.duration_since(self.last_log) >= Duration::from_millis(1500) {
            self.last_log = now;
            let dt = now.duration_since(self.t_first_tok.unwrap()).as_secs_f64().max(1e-6);
            let tps = self.toks.saturating_sub(1) as f64 / dt;
            eprintln!(
                "[serve]    decode {}/{} tok | {tps:.2} T/s | phase={phase} | elapsed {dt:.1}s",
                self.toks, self.max_tokens
            );
        }
    }
}

fn log_request_start(
    endpoint: &str,
    is_stream: bool,
    prompt_toks: usize,
    max_new: usize,
    sc: &SamplerConfig,
) {
    let top_k_str = if sc.top_k == usize::MAX {
        "off".to_string()
    } else {
        sc.top_k.to_string()
    };
    eprintln!(
        "[serve] -> {endpoint} | stream={is_stream} | prompt={prompt_toks} tok | max_tokens={max_new} | temp={:.2} top_p={:.2} top_k={top_k_str} rep_pen={:.2}",
        sc.temperature, sc.top_p, sc.repeat_penalty,
    );
}

fn log_request_stats(
    endpoint: &str,
    prompt_total: usize,
    reused: usize,
    gen_tokens: usize,
    finish_reason: &str,
    stats: &RunStats,
) {
    let evaluated = prompt_total.saturating_sub(reused);
    let tot_exp = stats.tier0_vram_hits + stats.tier1_ram_hits + stats.tier2_nvme_misses;
    if tot_exp > 0 {
        eprintln!(
            "[serve] <- {endpoint} | prompt: {prompt_total} tok (reused: {reused}, eval: {evaluated}, TTFT: {:.0} ms) | gen: {gen_tokens} tok ({:.2} T/s, finish={finish_reason}) | VRAM {:.1}% / RAM {:.1}% / NVMe {:.1}%",
            stats.ttft_ms,
            stats.decode_tps(),
            stats.vram_hit_rate(),
            stats.ram_hit_rate(),
            stats.nvme_miss_rate(),
        );
    } else {
        eprintln!(
            "[serve] <- {endpoint} | prompt: {prompt_total} tok (reused: {reused}, eval: {evaluated}, TTFT: {:.0} ms) | gen: {gen_tokens} tok ({:.2} T/s, finish={finish_reason})",
            stats.ttft_ms,
            stats.decode_tps(),
        );
    }
}

// ============================================================================
// Endpoint Handlers
// ============================================================================

fn strip_inline_think(text: &str) -> String {
    let mut out = text.to_string();
    for (open, close) in [("[THINK]", "[/THINK]"), ("<think>", "</think>")] {
        while let Some(s) = out.find(open) {
            if let Some(e_rel) = out[s + open.len()..].find(close) {
                let end = s + open.len() + e_rel + close.len();
                out.replace_range(s..end, "");
            } else {
                out.truncate(s);
                break;
            }
        }
    }
    out.trim_start().to_string()
}

fn parse_response_format_constraint(req: &JsonValue) -> Option<JsonConstraint> {
    let rf = req.get("response_format")?;
    let rtype = rf.get("type").and_then(|v| v.as_str())?;
    match rtype {
        "json_object" => Some(JsonConstraint::json_object()),
        "json_schema" => {
            let schema = rf
                .get("json_schema")
                .and_then(|js| js.get("schema"))
                .cloned()
                .or_else(|| rf.get("schema").cloned())?;
            Some(JsonConstraint::from_schema(schema))
        }
        _ => None,
    }
}

fn try_restore_checkpoint_or_disk(
    engine: &mut ServeEngine,
    prompt_tokens: &[u32],
    cfg: &ServerConfig,
    checkpoints: &StateCheckpointRing,
) {
    let ServeEngine::NemoChonk(ref mut m) = *engine else {
        return;
    };
    // Only look up checkpoints/disk when the live RAM prefix won't match.
    let live_matches = m.kv_pos > 0 && prompt_tokens.len() > m.kv_pos;
    if live_matches {
        return;
    }
    if let Some(cp) = checkpoints.find_best_prefix(prompt_tokens) {
        if m.import_state_bytes(&cp.tokens, &cp.state_bytes).is_ok() {
            eprintln!("[ckpt] Restored in-RAM state checkpoint at {} tokens", cp.tokens.len());
            return;
        }
    }
    if let Some(ref dc) = cfg.cache_disk {
        if let Some(cp) = dc.load_best_prefix(&cfg.model_id, prompt_tokens) {
            if m.import_state_bytes(&cp.tokens, &cp.state_bytes).is_ok() {
                eprintln!("[cdisk] Restored disk prompt cache at {} tokens", cp.tokens.len());
            }
        }
    }
}

fn maybe_save_checkpoint_and_disk(
    engine: &ServeEngine,
    prompt_tokens: &[u32],
    gen_tokens: &[u32],
    cfg: &ServerConfig,
    checkpoints: &mut StateCheckpointRing,
) {
    let ServeEngine::NemoChonk(ref m) = *engine else {
        return;
    };
    let need_ckpt = checkpoints.should_snapshot(m.kv_pos);
    let need_disk = cfg
        .cache_disk
        .as_ref()
        .map(|dc| m.kv_pos >= dc.min_tokens())
        .unwrap_or(false);
    if !need_ckpt && !need_disk {
        return;
    }
    let mut full = Vec::with_capacity(prompt_tokens.len() + gen_tokens.len());
    full.extend_from_slice(prompt_tokens);
    full.extend_from_slice(gen_tokens);
    if full.len() < m.kv_pos {
        return;
    }
    full.truncate(m.kv_pos);
    if let Ok(state_bytes) = m.export_state_bytes() {
        if need_disk {
            if let Some(ref dc) = cfg.cache_disk {
                match dc.save(&cfg.model_id, &full, &state_bytes) {
                    Ok(true) => eprintln!("[cdisk] Saved {} tok ({:.1} MiB)", full.len(), state_bytes.len() as f64 / 1048576.0),
                    Ok(false) => {}
                    Err(e) => eprintln!("[cdisk] Save error: {e}"),
                }
            }
        }
        if need_ckpt {
            eprintln!("[ckpt] Saved in-RAM state checkpoint at {} tokens ({:.1} MiB)", full.len(), state_bytes.len() as f64 / 1048576.0);
            checkpoints.push(full, state_bytes);
        }
    }
}

fn format_tool_calls_json(calls: &[crate::grammar::ParsedToolCall]) -> String {
    let mut out = String::from("[");
    for (i, c) in calls.iter().enumerate() {
        if i > 0 { out.push(','); }
        out.push_str(&format!(
            "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
            json_quote(&c.id),
            json_quote(&c.name),
            json_quote(&c.arguments),
        ));
    }
    out.push(']');
    out
}

fn handle_chat_completions(
    stream: &mut TcpStream,
    body: &[u8],
    engine: &mut ServeEngine,
    cfg: &ServerConfig,
    checkpoints: &mut StateCheckpointRing,
) {
    let body_str = match std::str::from_utf8(body) {
        Ok(s) => s,
        Err(_) => {
            write_error(stream, 400, "Bad Request", "Request body is not valid UTF-8", "invalid_request_error");
            return;
        }
    };
    let req_json = match JsonValue::parse(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_error(stream, 400, "Bad Request", &format!("Invalid JSON: {e}"), "invalid_request_error");
            return;
        }
    };

    let (mut messages, image_sources) = match parse_messages_mm(&req_json) {
        Ok(m) => m,
        Err(e) => {
            write_error(stream, 400, "Bad Request", &e, "invalid_request_error");
            return;
        }
    };
    if !cfg.reasoning_preserve {
        for msg in &mut messages {
            if msg.role == "assistant" {
                msg.reasoning_content = None;
                msg.content = strip_inline_think(&msg.content);
            }
        }
    }
    let has_tools = req_json
        .get("tools")
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    let _json_constraint = parse_response_format_constraint(&req_json);
    let req_reasoning_budget = req_json
        .get("reasoning_budget")
        .and_then(|v| v.as_i64())
        .and_then(|n| if n >= 0 { Some(n as usize) } else { None })
        .or(cfg.reasoning_budget);

    let (req_id, seq_num) = next_req_id("chatcmpl");
    let created = unix_timestamp();
    let (sampler_cfg, req_max_tokens, is_stream, include_usage, reasoning_effort, think_opt) =
        parse_sampler_and_limits(&req_json, cfg, seq_num);
    let stop_seqs = parse_stop_sequences(&req_json);

    let formatted = engine.tokenizer().format_messages(
        &messages,
        think_opt,
        reasoning_effort.as_deref(),
    );
    let mm_prompt = match engine.build_multimodal_prompt(&formatted, &image_sources) {
        Ok(p) => p,
        Err(e) => {
            write_error(stream, 400, "Bad Request", &e, "invalid_request_error");
            return;
        }
    };
    let prompt_tokens = &mm_prompt.tokens;
    let max_ctx = engine.max_ctx();
    if prompt_tokens.is_empty() {
        write_error(stream, 400, "Bad Request", "Formatted prompt tokenized to 0 tokens", "invalid_request_error");
        return;
    }
    if prompt_tokens.len() + 1 >= max_ctx {
        write_error(
            stream,
            400,
            "Bad Request",
            &format!(
                "Prompt ({} tokens) exceeds server context limit ({} tokens)",
                prompt_tokens.len(),
                max_ctx
            ),
            "invalid_request_error",
        );
        return;
    }
    let max_new = req_max_tokens.min(max_ctx.saturating_sub(prompt_tokens.len() + 1)).max(1);
    let opens_think = prompt_opens_think_tag(&formatted);

    log_request_start("POST /v1/chat/completions", is_stream, prompt_tokens.len(), max_new, &sampler_cfg);

    let mut sampler = Sampler::new(sampler_cfg);
    let mut utf8 = Utf8Streamer::new();
    let mut stop_filter = StopFilter::new(stop_seqs);
    let mut splitter = ReasoningSplitter::new(cfg.reasoning_format, opens_think);
    try_restore_checkpoint_or_disk(engine, &prompt_tokens, cfg, checkpoints);
    let mut thinking_toks = 0usize;
    let mut budget_hit = false;

    if is_stream {
        if write_sse_headers(stream).is_err() {
            return;
        }
        // Emit initial role delta chunk (standard OpenAI SSE contract)
        let role_chunk = format!(
            "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}",
            json_quote(&req_id),
            created,
            json_quote(&cfg.model_id),
        );
        if write_sse_data(stream, &role_chunk).is_err() {
            return;
        }

        let mut prefill_prog = PrefillProgress::new(stream.try_clone().ok());
        let mut decode_prog = DecodeProgress::new(max_new);
        let mut client_disconnected = false;
        let mut hit_eos = false;

        let res = engine.generate_incremental_mm(
            &mm_prompt,
            max_new,
            &mut sampler,
            cfg.spec_mode,
            |done, total, reused| prefill_prog.on_chunk(done, total, reused),
            |tok, tkr| {
                if tkr.is_stop(tok) {
                    hit_eos = true;
                    return false;
                }
                let raw = tkr.decode_token_bytes(tok);
                let text = utf8.push_bytes(&raw);
                let mut stopped = false;
                if !text.is_empty() {
                    let (safe, hit) = stop_filter.push(&text);
                    stopped = hit;
                    if !safe.is_empty() {
                        let (r_delta, c_delta) = splitter.push(&safe);
                        if !emit_chat_sse_deltas(stream, &req_id, created, &cfg.model_id, &r_delta, &c_delta) {
                            client_disconnected = true;
                            return false;
                        }
                    }
                }
                if splitter.phase_label() == "thinking" {
                    thinking_toks += 1;
                    if let Some(budget) = req_reasoning_budget {
                        if thinking_toks >= budget && !budget_hit {
                            budget_hit = true;
                            if let Some(ref msg) = cfg.reasoning_budget_message {
                                let _ = emit_chat_sse_deltas(stream, &req_id, created, &cfg.model_id, msg, "");
                            }
                            stopped = true;
                        }
                    }
                }
                decode_prog.on_token(splitter.phase_label());
                !stopped
            },
        );
        if prefill_prog.aborted {
            client_disconnected = true;
        }

        match res {
            Ok((gen_toks, reused, stats)) => {
                if !client_disconnected {
                    // Flush UTF-8 + StopFilter + ReasoningSplitter tail buffers
                    let tail_utf8 = utf8.finish();
                    let (mut tail_text, _) = if !tail_utf8.is_empty() && !stop_filter.hit {
                        stop_filter.push(&tail_utf8)
                    } else {
                        (String::new(), false)
                    };
                    if !stop_filter.hit {
                        tail_text.push_str(&stop_filter.finish());
                    }
                    if !tail_text.is_empty() {
                        let (r_d, c_d) = splitter.push(&tail_text);
                        let _ = emit_chat_sse_deltas(stream, &req_id, created, &cfg.model_id, &r_d, &c_d);
                    }
                    let (r_fin, c_fin) = splitter.finish();
                    let _ = emit_chat_sse_deltas(stream, &req_id, created, &cfg.model_id, &r_fin, &c_fin);

                    let finish_reason = if hit_eos || stop_filter.hit { "stop" } else { "length" };
                    let end_chunk = format!(
                        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]}}",
                        json_quote(&req_id),
                        created,
                        json_quote(&cfg.model_id),
                        json_quote(finish_reason),
                    );
                    let _ = write_sse_data(stream, &end_chunk);
                    if include_usage {
                        let comp_toks = gen_toks.len();
                        let prompt_n = prompt_tokens.len();
                        let usage_chunk = format!(
                            "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                            json_quote(&req_id),
                            created,
                            json_quote(&cfg.model_id),
                            prompt_n,
                            comp_toks,
                            prompt_n + comp_toks,
                        );
                        let _ = write_sse_data(stream, &usage_chunk);
                    }
                    let _ = write_sse_data(stream, "[DONE]");
                    maybe_save_checkpoint_and_disk(engine, &prompt_tokens, &gen_toks, cfg, checkpoints);
                    log_request_stats("POST /v1/chat/completions (SSE)", prompt_tokens.len(), reused, gen_toks.len(), finish_reason, &stats);
                } else {
                    log_request_stats("POST /v1/chat/completions (SSE)", prompt_tokens.len(), reused, gen_toks.len(), "aborted", &stats);
                }
            }
            Err(e) => {
                eprintln!("[serve] Generation error: {e}");
                let err_chunk = format!("{{\"error\":{{\"message\":{}}}}}", json_quote(&e));
                let _ = write_sse_data(stream, &err_chunk);
                let _ = write_sse_data(stream, "[DONE]");
            }
        }
    } else {
        let mut prefill_prog = PrefillProgress::new(None);
        let mut decode_prog = DecodeProgress::new(max_new);
        let mut full_reasoning = String::new();
        let mut full_content = String::new();
        let mut hit_eos = false;

        let res = engine.generate_incremental_mm(
            &mm_prompt,
            max_new,
            &mut sampler,
            cfg.spec_mode,
            |done, total, reused| prefill_prog.on_chunk(done, total, reused),
            |tok, tkr| {
                if tkr.is_stop(tok) {
                    hit_eos = true;
                    return false;
                }
                let raw = tkr.decode_token_bytes(tok);
                let text = utf8.push_bytes(&raw);
                let mut stopped = false;
                if !text.is_empty() {
                    let (safe, hit) = stop_filter.push(&text);
                    stopped = hit;
                    if !safe.is_empty() {
                        let (r_d, c_d) = splitter.push(&safe);
                        full_reasoning.push_str(&r_d);
                        full_content.push_str(&c_d);
                    }
                }
                decode_prog.on_token(splitter.phase_label());
                !stopped
            },
        );

        match res {
            Ok((gen_toks, reused, stats)) => {
                let tail_utf8 = utf8.finish();
                let (mut tail_text, _) = if !tail_utf8.is_empty() && !stop_filter.hit {
                    stop_filter.push(&tail_utf8)
                } else {
                    (String::new(), false)
                };
                if !stop_filter.hit {
                    tail_text.push_str(&stop_filter.finish());
                }
                if !tail_text.is_empty() {
                    let (r_d, c_d) = splitter.push(&tail_text);
                    full_reasoning.push_str(&r_d);
                    full_content.push_str(&c_d);
                }
                let (r_fin, c_fin) = splitter.finish();
                full_reasoning.push_str(&r_fin);
                full_content.push_str(&c_fin);

                let (clean_content, tool_calls) = if has_tools || full_content.contains("[TOOL_CALLS]") || full_content.contains("<tool_call>") {
                    parse_tool_calls(&full_content)
                } else {
                    (full_content.clone(), Vec::new())
                };
                let finish_reason = if !tool_calls.is_empty() {
                    "tool_calls"
                } else if hit_eos || stop_filter.hit {
                    "stop"
                } else {
                    "length"
                };
                let prompt_n = prompt_tokens.len();
                let comp_n = gen_toks.len();
                let reasoning_field = if !full_reasoning.is_empty() {
                    format!(",\"reasoning_content\":{}", json_quote(&full_reasoning))
                } else {
                    String::new()
                };
                let tool_calls_field = if !tool_calls.is_empty() {
                    format!(",\"tool_calls\":{}", format_tool_calls_json(&tool_calls))
                } else {
                    String::new()
                };
                let content_json = if clean_content.is_empty() && !tool_calls.is_empty() {
                    "null".to_string()
                } else {
                    json_quote(&clean_content)
                };
                let resp = format!(
                    "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}{}{}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                    json_quote(&req_id),
                    created,
                    json_quote(&cfg.model_id),
                    content_json,
                    reasoning_field,
                    tool_calls_field,
                    json_quote(finish_reason),
                    prompt_n,
                    comp_n,
                    prompt_n + comp_n,
                );
                write_json_response(stream, 200, "OK", &resp);
                maybe_save_checkpoint_and_disk(engine, &prompt_tokens, &gen_toks, cfg, checkpoints);
                log_request_stats("POST /v1/chat/completions", prompt_n, reused, comp_n, finish_reason, &stats);
            }
            Err(e) => {
                eprintln!("[serve] Generation error: {e}");
                write_error(stream, 500, "Internal Server Error", &e, "server_error");
            }
        }
    }
}

fn emit_chat_sse_deltas(
    stream: &mut TcpStream,
    req_id: &str,
    created: u64,
    model_id: &str,
    r_delta: &str,
    c_delta: &str,
) -> bool {
    if !r_delta.is_empty() {
        let chunk = format!(
            "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":{}}},\"finish_reason\":null}}]}}",
            json_quote(req_id),
            created,
            json_quote(model_id),
            json_quote(r_delta),
        );
        if write_sse_data(stream, &chunk).is_err() {
            return false;
        }
    }
    if !c_delta.is_empty() {
        let chunk = format!(
            "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}",
            json_quote(req_id),
            created,
            json_quote(model_id),
            json_quote(c_delta),
        );
        if write_sse_data(stream, &chunk).is_err() {
            return false;
        }
    }
    true
}

fn handle_completions(
    stream: &mut TcpStream,
    body: &[u8],
    engine: &mut ServeEngine,
    cfg: &ServerConfig,
) {
    let body_str = match std::str::from_utf8(body) {
        Ok(s) => s,
        Err(_) => {
            write_error(stream, 400, "Bad Request", "Request body is not valid UTF-8", "invalid_request_error");
            return;
        }
    };
    let req_json = match JsonValue::parse(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_error(stream, 400, "Bad Request", &format!("Invalid JSON: {e}"), "invalid_request_error");
            return;
        }
    };

    let prompt_str = match req_json.get("prompt") {
        Some(JsonValue::String(s)) => s.clone(),
        Some(JsonValue::Array(arr)) if !arr.is_empty() => {
            arr[0].as_str().unwrap_or("").to_string()
        }
        _ => {
            write_error(stream, 400, "Bad Request", "Missing 'prompt' string", "invalid_request_error");
            return;
        }
    };

    let (req_id, seq_num) = next_req_id("cmpl");
    let created = unix_timestamp();
    let (sampler_cfg, req_max_tokens, is_stream, include_usage, _, _) =
        parse_sampler_and_limits(&req_json, cfg, seq_num);
    let stop_seqs = parse_stop_sequences(&req_json);

    let prompt_tokens = engine.tokenizer().encode(&prompt_str, None);
    let max_ctx = engine.max_ctx();
    if prompt_tokens.is_empty() {
        write_error(stream, 400, "Bad Request", "Prompt tokenized to 0 tokens", "invalid_request_error");
        return;
    }
    if prompt_tokens.len() + 1 >= max_ctx {
        write_error(
            stream,
            400,
            "Bad Request",
            &format!("Prompt ({} tokens) exceeds context limit ({})", prompt_tokens.len(), max_ctx),
            "invalid_request_error",
        );
        return;
    }
    let max_new = req_max_tokens.min(max_ctx.saturating_sub(prompt_tokens.len() + 1)).max(1);

    log_request_start("POST /v1/completions", is_stream, prompt_tokens.len(), max_new, &sampler_cfg);

    let mut sampler = Sampler::new(sampler_cfg);
    let mut utf8 = Utf8Streamer::new();
    let mut stop_filter = StopFilter::new(stop_seqs);

    if is_stream {
        if write_sse_headers(stream).is_err() {
            return;
        }
        let mut prefill_prog = PrefillProgress::new(stream.try_clone().ok());
        let mut decode_prog = DecodeProgress::new(max_new);
        let mut client_disconnected = false;
        let mut hit_eos = false;

        let res = engine.generate_incremental(
            &prompt_tokens,
            max_new,
            &mut sampler,
            cfg.spec_mode,
            |done, total, reused| prefill_prog.on_chunk(done, total, reused),
            |tok, tkr| {
                if tkr.is_stop(tok) {
                    hit_eos = true;
                    return false;
                }
                let raw = tkr.decode_token_bytes(tok);
                let text = utf8.push_bytes(&raw);
                let mut stopped = false;
                if !text.is_empty() {
                    let (safe, hit) = stop_filter.push(&text);
                    stopped = hit;
                    if !safe.is_empty() {
                        let chunk = format!(
                            "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":null}}]}}",
                            json_quote(&req_id),
                            created,
                            json_quote(&cfg.model_id),
                            json_quote(&safe),
                        );
                        if write_sse_data(stream, &chunk).is_err() {
                            client_disconnected = true;
                            return false;
                        }
                    }
                }
                decode_prog.on_token("text");
                !stopped
            },
        );
        if prefill_prog.aborted {
            client_disconnected = true;
        }

        match res {
            Ok((gen_toks, reused, stats)) => {
                if !client_disconnected {
                    let tail_utf8 = utf8.finish();
                    let (mut tail_text, _) = if !tail_utf8.is_empty() && !stop_filter.hit {
                        stop_filter.push(&tail_utf8)
                    } else {
                        (String::new(), false)
                    };
                    if !stop_filter.hit {
                        tail_text.push_str(&stop_filter.finish());
                    }
                    if !tail_text.is_empty() {
                        let chunk = format!(
                            "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":null}}]}}",
                            json_quote(&req_id),
                            created,
                            json_quote(&cfg.model_id),
                            json_quote(&tail_text),
                        );
                        let _ = write_sse_data(stream, &chunk);
                    }
                    let finish_reason = if hit_eos || stop_filter.hit { "stop" } else { "length" };
                    let end_chunk = format!(
                        "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":{}}}]}}",
                        json_quote(&req_id),
                        created,
                        json_quote(&cfg.model_id),
                        json_quote(finish_reason),
                    );
                    let _ = write_sse_data(stream, &end_chunk);
                    if include_usage {
                        let prompt_n = prompt_tokens.len();
                        let comp_n = gen_toks.len();
                        let usage_chunk = format!(
                            "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                            json_quote(&req_id),
                            created,
                            json_quote(&cfg.model_id),
                            prompt_n,
                            comp_n,
                            prompt_n + comp_n,
                        );
                        let _ = write_sse_data(stream, &usage_chunk);
                    }
                    let _ = write_sse_data(stream, "[DONE]");
                    log_request_stats("POST /v1/completions (SSE)", prompt_tokens.len(), reused, gen_toks.len(), finish_reason, &stats);
                } else {
                    log_request_stats("POST /v1/completions (SSE)", prompt_tokens.len(), reused, gen_toks.len(), "aborted", &stats);
                }
            }
            Err(e) => {
                let err_chunk = format!("{{\"error\":{{\"message\":{}}}}}", json_quote(&e));
                let _ = write_sse_data(stream, &err_chunk);
                let _ = write_sse_data(stream, "[DONE]");
            }
        }
    } else {
        let mut prefill_prog = PrefillProgress::new(None);
        let mut decode_prog = DecodeProgress::new(max_new);
        let mut full_text = String::new();
        let mut hit_eos = false;

        let res = engine.generate_incremental(
            &prompt_tokens,
            max_new,
            &mut sampler,
            cfg.spec_mode,
            |done, total, reused| prefill_prog.on_chunk(done, total, reused),
            |tok, tkr| {
                if tkr.is_stop(tok) {
                    hit_eos = true;
                    return false;
                }
                let raw = tkr.decode_token_bytes(tok);
                let text = utf8.push_bytes(&raw);
                let mut stopped = false;
                if !text.is_empty() {
                    let (safe, hit) = stop_filter.push(&text);
                    stopped = hit;
                    full_text.push_str(&safe);
                }
                decode_prog.on_token("text");
                !stopped
            },
        );

        match res {
            Ok((gen_toks, reused, stats)) => {
                let tail_utf8 = utf8.finish();
                let (mut tail_text, _) = if !tail_utf8.is_empty() && !stop_filter.hit {
                    stop_filter.push(&tail_utf8)
                } else {
                    (String::new(), false)
                };
                if !stop_filter.hit {
                    tail_text.push_str(&stop_filter.finish());
                }
                full_text.push_str(&tail_text);

                let finish_reason = if hit_eos || stop_filter.hit { "stop" } else { "length" };
                let prompt_n = prompt_tokens.len();
                let comp_n = gen_toks.len();
                let resp = format!(
                    "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                    json_quote(&req_id),
                    created,
                    json_quote(&cfg.model_id),
                    json_quote(&full_text),
                    json_quote(finish_reason),
                    prompt_n,
                    comp_n,
                    prompt_n + comp_n,
                );
                write_json_response(stream, 200, "OK", &resp);
                log_request_stats("POST /v1/completions", prompt_n, reused, comp_n, finish_reason, &stats);
            }
            Err(e) => {
                write_error(stream, 500, "Internal Server Error", &e, "server_error");
            }
        }
    }
}

fn handle_tokenize(stream: &mut TcpStream, body: &[u8], engine: &ServeEngine) {
    let body_str = match std::str::from_utf8(body) {
        Ok(s) => s,
        Err(_) => {
            write_error(stream, 400, "Bad Request", "Invalid UTF-8", "invalid_request_error");
            return;
        }
    };
    let req_json = match JsonValue::parse(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_error(stream, 400, "Bad Request", &format!("Invalid JSON: {e}"), "invalid_request_error");
            return;
        }
    };
    let content = req_json
        .get("content")
        .or_else(|| req_json.get("prompt"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let add_special = req_json.get("add_special").and_then(|v| v.as_bool());
    let toks = engine.tokenizer().encode(content, add_special);
    let mut toks_json = String::with_capacity(toks.len() * 6 + 2);
    toks_json.push('[');
    for (i, t) in toks.iter().enumerate() {
        if i > 0 {
            toks_json.push(',');
        }
        use std::fmt::Write as _;
        let _ = write!(toks_json, "{t}");
    }
    toks_json.push(']');
    let resp = format!("{{\"tokens\":{toks_json},\"count\":{}}}", toks.len());
    write_json_response(stream, 200, "OK", &resp);
}

// ============================================================================
// Main Server Loop
// ============================================================================

pub fn run_server(mut engine: ServeEngine, cfg: ServerConfig) -> Result<(), String> {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr)
        .map_err(|e| format!("Failed to bind HTTP server to {addr}: {e}"))?;

    let n_ctx = engine.max_ctx();
    let arch = engine.arch_name().to_string();
    let has_vision = engine.has_vision();
    let created = unix_timestamp();
    let mut checkpoints = StateCheckpointRing::new(cfg.ctx_checkpoints, cfg.checkpoint_min_step);

    eprintln!();
    eprintln!("=========================================================================");
    eprintln!("  lumiserve-llm OpenAI-Compatible API Server READY");
    eprintln!("=========================================================================");
    eprintln!("  Endpoint (Base URL) : http://{addr}/v1");
    eprintln!("  Model ID            : {} (arch: {arch})", cfg.model_id);
    eprintln!("  Context Length      : {n_ctx} tokens");
    eprintln!("  Vision (Multimodal) : {}", if has_vision { "ENABLED (OpenAI image_url / base64)" } else { "disabled (no --mmproj loaded)" });
    eprintln!(
        "  Default Sampling    : temp={:.2}, top_p={:.2}, top_k={}, rep_pen={:.2}, max_tokens={}",
        cfg.default_sampler.temperature,
        cfg.default_sampler.top_p,
        cfg.default_sampler.top_k,
        cfg.default_sampler.repeat_penalty,
        cfg.default_max_tokens,
    );
    eprintln!(
        "  Reasoning Format    : {:?}",
        cfg.reasoning_format
    );
    eprintln!("  Routes              : GET /health, /v1/models, /props | POST /v1/chat/completions, /v1/completions, /tokenize");
    eprintln!("=========================================================================");
    eprintln!();

    for incoming in listener.incoming() {
        let mut stream = match incoming {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[serve] accept error: {e}");
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));

        let req = match read_http_request(&mut stream) {
            Ok(Some(r)) => r,
            Ok(None) => continue,
            Err(e) => {
                write_error(&mut stream, 400, "Bad Request", &e, "invalid_request_error");
                continue;
            }
        };

        // Clear read timeout while generating long responses
        let _ = stream.set_read_timeout(None);

        if req.method == "OPTIONS" {
            let resp = format!(
                "HTTP/1.1 204 No Content\r\n{}Content-Length: 0\r\nConnection: close\r\n\r\n",
                cors_headers()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
            continue;
        }

        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") | ("GET", "/v1/health") => {
                write_json_response(&mut stream, 200, "OK", "{\"status\":\"ok\"}");
            }
            ("GET", "/v1/models") | ("GET", "/models") => {
                let resp = format!(
                    "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"lumiserve-llm\",\"max_model_len\":{},\"vision\":{},\"meta\":{{\"n_ctx_train\":{},\"vision\":{}}}}}]}}",
                    json_quote(&cfg.model_id),
                    created,
                    n_ctx,
                    has_vision,
                    n_ctx,
                    has_vision,
                );
                write_json_response(&mut stream, 200, "OK", &resp);
            }
            ("GET", "/props") => {
                let resp = format!(
                    "{{\"default_generation_settings\":{{\"n_ctx\":{},\"model\":{}}},\"total_slots\":1,\"model_path\":{},\"modalities\":{{\"vision\":{},\"audio\":false}}}}",
                    n_ctx,
                    json_quote(&cfg.model_id),
                    json_quote(&cfg.model_path),
                    has_vision,
                );
                write_json_response(&mut stream, 200, "OK", &resp);
            }
            ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
                handle_chat_completions(&mut stream, &req.body, &mut engine, &cfg, &mut checkpoints);
            }
            ("POST", "/v1/completions") | ("POST", "/completions") => {
                handle_completions(&mut stream, &req.body, &mut engine, &cfg);
            }
            ("POST", "/tokenize") | ("POST", "/v1/tokenize") => {
                handle_tokenize(&mut stream, &req.body, &engine);
            }
            _ => {
                write_error(
                    &mut stream,
                    404,
                    "Not Found",
                    &format!("Unknown route: {} {}", req.method, req.path),
                    "invalid_request_error",
                );
            }
        }
    }

    Ok(())
}
