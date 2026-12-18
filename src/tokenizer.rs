use std::collections::HashMap;
use crate::gguf::{GgufFile, GgufValue};

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
}

/// Pure Rust Byte-Level BPE Tokenizer (supports GPT-2 / Qwen2 / Qwen3 / LFM2 / GPT-4o GGUF vocabs)
pub struct Tokenizer {
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merges: HashMap<(String, String), usize>,
    pub special_tokens: Vec<(String, u32)>,
    pub bos_id: Option<u32>,
    pub eos_id: u32,
    pub eot_ids: Vec<u32>,
    pub add_bos: bool,
    pub arch: String,
    pub has_think_template: bool,
    pub is_mistral_inst: bool,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

impl Tokenizer {
    #[cfg(test)]
    pub fn dummy_for_arch(arch: &str) -> Self {
        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        Self {
            vocab: Vec::new(),
            token_to_id: HashMap::new(),
            merges: HashMap::new(),
            special_tokens: Vec::new(),
            bos_id: Some(1),
            eos_id: 2,
            eot_ids: vec![2],
            add_bos: arch == "nemochonk",
            arch: arch.to_string(),
            has_think_template: arch == "nemochonk" || arch == "qwen3" || arch == "qwen4exp",
            is_mistral_inst: false,
            byte_to_char,
            char_to_byte,
        }
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let vocab = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(GgufValue::ArrStr(v)) => v.clone(),
            _ => return Err("GGUF missing tokenizer.ggml.tokens".into()),
        };

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), i as u32);
        }

        let mut merges = HashMap::new();
        if let Some(GgufValue::ArrStr(merge_list)) = gguf.metadata.get("tokenizer.ggml.merges") {
            merges.reserve(merge_list.len());
            for (rank, line) in merge_list.iter().enumerate() {
                if let Some((a, b)) = line.split_once(' ') {
                    merges.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }

        // Collect control / special tokens for exact-match splitting before BPE
        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        if let Some(GgufValue::ArrI32(types)) = gguf.metadata.get("tokenizer.ggml.token_type") {
            for (i, &tt) in types.iter().enumerate() {
                // 3 = CONTROL, 4 = USER_DEFINED
                if (tt == 3 || tt == 4) && i < vocab.len() && !vocab[i].is_empty() {
                    special_tokens.push((vocab[i].clone(), i as u32));
                }
            }
        } else {
            // Heuristic fallback for GGUFs without token_type array
            for (i, tok) in vocab.iter().enumerate() {
                if (tok.starts_with("<|") && tok.ends_with("|>"))
                    || tok == "<s>"
                    || tok == "</s>"
                    || tok == "<think>"
                    || tok == "</think>"
                    || tok == "[INST]"
                    || tok == "[/INST]"
                {
                    special_tokens.push((tok.clone(), i as u32));
                }
            }
        }
        // Sort longest first for greedy exact matching
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let bos_id = gguf.get_u32("tokenizer.ggml.bos_token_id");
        let eos_id = gguf.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(0);
        let add_bos = gguf.get_bool("tokenizer.ggml.add_bos_token").unwrap_or(false);

        let mut eot_ids = vec![eos_id];
        for stop_str in &["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|return|>", "</s>"] {
            if let Some(&id) = token_to_id.get(*stop_str) {
                if !eot_ids.contains(&id) {
                    eot_ids.push(id);
                }
            }
        }

        let chat_tpl = gguf.get_str("tokenizer.chat_template").unwrap_or("");
        let has_think_template = chat_tpl.contains("enable_thinking");
        let is_mistral_inst = chat_tpl.contains("[INST]");

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            special_tokens,
            bos_id,
            eos_id,
            eot_ids,
            add_bos,
            arch: gguf.arch().to_string(),
            has_think_template,
            is_mistral_inst,
            byte_to_char,
            char_to_byte,
        })
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.eot_ids.contains(&id)
    }

    /// Format a user prompt with the model's chat template (when `--chat` is enabled)
    pub fn format_chat(&self, user_prompt: &str, system: Option<&str>) -> String {
        self.format_chat_ex(user_prompt, system, None)
    }

    pub fn format_chat_ex(&self, user_prompt: &str, system: Option<&str>, think: Option<bool>) -> String {
        let sys = system.unwrap_or("You are a helpful, concise AI assistant.");
        let suppress_think = self.has_think_template && !think.unwrap_or(false);
        match self.arch.as_str() {
            "nemochonk" => {
                let effort = if think.unwrap_or(false) { "high" } else { "low" };
                format!(
                    "[SYSTEM_PROMPT]{sys}[/SYSTEM_PROMPT][MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS][INST]{user_prompt}[/INST]"
                )
            }
            "qwen4exp" => {
                let effort = if think.unwrap_or(false) { "high" } else { "off" };
                let sys_block = if system.is_some() {
                    format!(
                        "<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>system\n{sys}<|im_end|>\n"
                    )
                } else {
                    format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n")
                };
                if effort == "off" {
                    format!("{sys_block}<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>")
                } else {
                    format!("{sys_block}<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>")
                }
            }
            "qwen2" | "qwen3" | "qwen3moe" => {
                if suppress_think {
                    format!(
                        "<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    )
                } else {
                    format!(
                        "<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
                    )
                }
            }
            "lfm2moe" | "lfm2" => {
                if suppress_think && think == Some(false) {
                    format!(
                        "<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
                    )
                } else {
                    format!(
                        "<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
                    )
                }
            }
            "gpt-oss" => {
                format!(
                    "<|start|>system<|message|>{sys}<|end|><|start|>user<|message|>{user_prompt}<|end|><|start|>assistant<|channel|>final<|message|>"
                )
            }
            "llama" => {
                if self.is_mistral_inst {
                    format!("[INST]{sys}\n\n{user_prompt}[/INST]")
                } else {
                    format!(
                        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{sys}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                    )
                }
            }
            _ => user_prompt.to_string(),
        }
    }

    /// Format a follow-up user turn appended directly onto an active multi-turn KV cache!
    pub fn format_chat_followup(&self, user_prompt: &str) -> String {
        self.format_chat_followup_ex(user_prompt, None)
    }

    pub fn format_chat_followup_ex(&self, user_prompt: &str, think: Option<bool>) -> String {
        let suppress_think = self.has_think_template && !think.unwrap_or(false);
        match self.arch.as_str() {
            "nemochonk" => {
                format!("</s>[INST]{user_prompt}[/INST]")
            }
            "qwen4exp" => {
                if !think.unwrap_or(false) {
                    format!("<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>")
                } else {
                    format!("<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>")
                }
            }
            "qwen3" | "qwen3moe" => {
                if suppress_think {
                    format!(
                        "<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    )
                } else {
                    format!(
                        "<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
                    )
                }
            }
            "qwen2" | "lfm2moe" | "lfm2" => {
                format!(
                    "<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
                )
            }
            "gpt-oss" => {
                format!(
                    "<|end|><|start|>user<|message|>{user_prompt}<|end|><|start|>assistant<|channel|>final<|message|>"
                )
            }
            "llama" => {
                if self.is_mistral_inst {
                    format!("</s>[INST]{user_prompt}[/INST]")
                } else {
                    format!(
                        "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                    )
                }
            }
            _ => format!("\nUser: {user_prompt}\nAssistant: "),
        }
    }

    /// Format a full OpenAI-style multi-turn `messages[]` array into the model's native chat template.
    /// Supports assistant prefill (when the last message is `role == "assistant"`), mid-conversation
    /// system/author's-note blocks (common in Lumiverse / SillyTavern), and `reasoning_effort`.
    pub fn format_messages(
        &self,
        messages: &[ChatMessage],
        think: Option<bool>,
        reasoning_effort: Option<&str>,
    ) -> String {
        if messages.is_empty() {
            return String::new();
        }
        let last_is_assistant = messages.last().map(|m| m.role == "assistant").unwrap_or(false);
        let mut out = String::new();

        match self.arch.as_str() {
            "nemochonk" => {
                // Collect leading consecutive system messages (Lumiverse/SillyTavern often send multiple!)
                let mut idx = 0usize;
                let mut lead_sys = String::new();
                while idx < messages.len() && messages[idx].role == "system" {
                    if !lead_sys.is_empty() && !messages[idx].content.is_empty() {
                        lead_sys.push_str("\n\n");
                    }
                    lead_sys.push_str(&messages[idx].content);
                    idx += 1;
                }
                if !lead_sys.is_empty() {
                    out.push_str("[SYSTEM_PROMPT]");
                    out.push_str(&lead_sys);
                    out.push_str("[/SYSTEM_PROMPT]");
                }
                let effort = match reasoning_effort {
                    Some("low") => "low",
                    Some("high") => "high",
                    Some("max") => "max",
                    _ => if think.unwrap_or(false) { "high" } else { "low" },
                };
                out.push_str("[MODEL_SETTINGS]{\"reasoning_effort\": \"");
                out.push_str(effort);
                out.push_str("\"}[/MODEL_SETTINGS]");

                for (off, msg) in messages[idx..].iter().enumerate() {
                    let is_last = idx + off + 1 == messages.len();
                    match msg.role.as_str() {
                        "system" => {
                            out.push_str("[SYSTEM_PROMPT]");
                            out.push_str(&msg.content);
                            out.push_str("[/SYSTEM_PROMPT]");
                        }
                        "user" => {
                            out.push_str("[INST]");
                            out.push_str(&msg.content);
                            out.push_str("[/INST]");
                        }
                        "assistant" => {
                            if let Some(ref rc) = msg.reasoning_content {
                                if !rc.is_empty() {
                                    out.push_str("[THINK]");
                                    out.push_str(rc);
                                    out.push_str("[/THINK]");
                                }
                            }
                            out.push_str(&msg.content);
                            if !is_last {
                                out.push_str("</s>");
                            }
                        }
                        "tool" => {
                            out.push_str("[TOOL_RESULTS]");
                            out.push_str(&msg.content);
                            out.push_str("[/TOOL_RESULTS]");
                        }
                        _ => {
                            out.push_str("[INST]");
                            out.push_str(&msg.content);
                            out.push_str("[/INST]");
                        }
                    }
                }
                out
            }
            "qwen4exp" => {
                let effort = match reasoning_effort {
                    Some("off") | Some("none") => "off",
                    Some("low") => "low",
                    Some("medium") => "medium",
                    Some("high") | Some("max") => "high",
                    _ => if think.unwrap_or(false) { "high" } else { "off" },
                };
                out.push_str("<|im_start|>system\nReasoning effort is set to ");
                out.push_str(effort);
                out.push_str(".<|im_end|>\n");
                for (i, msg) in messages.iter().enumerate() {
                    let is_last = i + 1 == messages.len();
                    out.push_str("<|im_start|>");
                    out.push_str(&msg.role);
                    out.push('\n');
                    if msg.role == "assistant" {
                        if let Some(ref rc) = msg.reasoning_content {
                            if !rc.is_empty() {
                                out.push_str("<think>");
                                out.push_str(rc);
                                out.push_str("</think>");
                            } else if effort == "off" && !msg.content.starts_with("<think>") {
                                out.push_str("<think></think>");
                            }
                        } else if effort == "off" && !msg.content.starts_with("<think>") {
                            out.push_str("<think></think>");
                        }
                    }
                    out.push_str(&msg.content);
                    if !(is_last && msg.role == "assistant") {
                        out.push_str("<|im_end|>\n");
                    }
                }
                if !last_is_assistant {
                    if effort == "off" {
                        out.push_str("<|im_start|>assistant\n<think></think>");
                    } else {
                        out.push_str("<|im_start|>assistant\n<think>");
                    }
                }
                out
            }
            "qwen2" | "qwen3" | "qwen3moe" | "lfm2moe" | "lfm2" => {
                let suppress_think = self.has_think_template && !think.unwrap_or(false);
                for (i, msg) in messages.iter().enumerate() {
                    let is_last = i + 1 == messages.len();
                    out.push_str("<|im_start|>");
                    out.push_str(&msg.role);
                    out.push('\n');
                    if msg.role == "assistant" {
                        if let Some(ref rc) = msg.reasoning_content {
                            if !rc.is_empty() {
                                out.push_str("<think>\n");
                                out.push_str(rc);
                                out.push_str("\n</think>\n\n");
                            }
                        }
                    }
                    out.push_str(&msg.content);
                    if !(is_last && msg.role == "assistant") {
                        out.push_str("<|im_end|>\n");
                    }
                }
                if !last_is_assistant {
                    if suppress_think {
                        out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
                    } else {
                        out.push_str("<|im_start|>assistant\n");
                    }
                }
                out
            }
            "gpt-oss" => {
                for (i, msg) in messages.iter().enumerate() {
                    let is_last = i + 1 == messages.len();
                    out.push_str("<|start|>");
                    out.push_str(&msg.role);
                    if msg.role == "assistant" {
                        out.push_str("<|channel|>final");
                    }
                    out.push_str("<|message|>");
                    out.push_str(&msg.content);
                    if !(is_last && msg.role == "assistant") {
                        out.push_str("<|end|>");
                    }
                }
                if !last_is_assistant {
                    out.push_str("<|start|>assistant<|channel|>final<|message|>");
                }
                out
            }
            "llama" => {
                if self.is_mistral_inst {
                    let mut sys_prefix = String::new();
                    for (i, msg) in messages.iter().enumerate() {
                        let is_last = i + 1 == messages.len();
                        match msg.role.as_str() {
                            "system" => {
                                if !sys_prefix.is_empty() {
                                    sys_prefix.push_str("\n\n");
                                }
                                sys_prefix.push_str(&msg.content);
                            }
                            "user" => {
                                out.push_str("[INST]");
                                if !sys_prefix.is_empty() {
                                    out.push_str(&sys_prefix);
                                    out.push_str("\n\n");
                                    sys_prefix.clear();
                                }
                                out.push_str(&msg.content);
                                out.push_str("[/INST]");
                            }
                            "assistant" => {
                                out.push_str(&msg.content);
                                if !is_last {
                                    out.push_str("</s>");
                                }
                            }
                            _ => {
                                out.push_str("[INST]");
                                out.push_str(&msg.content);
                                out.push_str("[/INST]");
                            }
                        }
                    }
                } else {
                    out.push_str("<|begin_of_text|>");
                    for (i, msg) in messages.iter().enumerate() {
                        let is_last = i + 1 == messages.len();
                        out.push_str("<|start_header_id|>");
                        out.push_str(&msg.role);
                        out.push_str("<|end_header_id|>\n\n");
                        out.push_str(&msg.content);
                        if !(is_last && msg.role == "assistant") {
                            out.push_str("<|eot_id|>");
                        }
                    }
                    if !last_is_assistant {
                        out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                    }
                }
                out
            }
            _ => {
                for msg in messages {
                    out.push_str(&msg.role);
                    out.push_str(": ");
                    out.push_str(&msg.content);
                    out.push('\n');
                }
                if !last_is_assistant {
                    out.push_str("assistant: ");
                }
                out
            }
        }
    }

    /// Pre-tokenize plain text into GPT-2/Qwen2-compatible chunks (letters, numbers, spaces+words, punctuation)
    fn pretokenize(text: &str) -> Vec<&str> {
        let mut chunks = Vec::new();
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut i = 0;
        while i < n {
            let start = i;
            let ch = text[i..].chars().next().unwrap();
            if ch == '\r' || ch == '\n' {
                i += ch.len_utf8();
                while i < n {
                    let c2 = text[i..].chars().next().unwrap();
                    if c2 == '\r' || c2 == '\n' {
                        i += c2.len_utf8();
                    } else {
                        break;
                    }
                }
                chunks.push(&text[start..i]);
            } else if ch == ' ' {
                // Space followed by letters or punctuation or runs of spaces
                let next_pos = i + 1;
                if next_pos < n {
                    let nc = text[next_pos..].chars().next().unwrap();
                    if nc.is_alphabetic() {
                        i = next_pos + nc.len_utf8();
                        while i < n {
                            let c2 = text[i..].chars().next().unwrap();
                            if c2.is_alphabetic() {
                                i += c2.len_utf8();
                            } else {
                                break;
                            }
                        }
                        chunks.push(&text[start..i]);
                        continue;
                    } else if nc.is_ascii_digit() {
                        // Qwen2 / GPT-4o keep digits separate or short (1-digit for Qwen2)
                        chunks.push(&text[start..next_pos]);
                        i = next_pos;
                        continue;
                    } else if nc == ' ' {
                        i = next_pos;
                        while i < n && bytes[i] == b' ' {
                            i += 1;
                        }
                        // Leave last space attached to next word if followed by alphabetic
                        if i < n && i - start > 1 {
                            let nc2 = text[i..].chars().next().unwrap();
                            if nc2.is_alphabetic() {
                                i -= 1;
                            }
                        }
                        chunks.push(&text[start..i]);
                        continue;
                    } else if !nc.is_whitespace() {
                        i = next_pos + nc.len_utf8();
                        chunks.push(&text[start..i]);
                        continue;
                    }
                }
                i += 1;
                chunks.push(&text[start..i]);
            } else if ch.is_alphabetic() {
                i += ch.len_utf8();
                while i < n {
                    let c2 = text[i..].chars().next().unwrap();
                    if c2.is_alphabetic() {
                        i += c2.len_utf8();
                    } else {
                        break;
                    }
                }
                chunks.push(&text[start..i]);
            } else if ch.is_ascii_digit() {
                // Single digits (matches Qwen2/Qwen3/LFM2 BPE!)
                i += 1;
                chunks.push(&text[start..i]);
            } else {
                // Contraction check ('s, 't, 're, 've, 'm, 'll, 'd)
                if ch == '\'' {
                    let rest = &text[i..];
                    let mut matched = 0usize;
                    for suf in &["'ll", "'re", "'ve", "'s", "'t", "'m", "'d", "'LL", "'RE", "'VE", "'S", "'T", "'M", "'D"] {
                        if rest.starts_with(suf) {
                            matched = suf.len();
                            break;
                        }
                    }
                    if matched > 0 {
                        i += matched;
                        chunks.push(&text[start..i]);
                        continue;
                    }
                }
                i += ch.len_utf8();
                chunks.push(&text[start..i]);
            }
        }
        chunks
    }

    fn bpe_encode_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        // Convert raw UTF-8 bytes into GPT-2 unicode symbols
        let mut symbols: Vec<String> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();

        if symbols.is_empty() {
            return;
        }

        // Fast-path: whole chunk is already in vocab
        let whole: String = symbols.iter().map(|s| s.as_str()).collect();
        if let Some(&id) = self.token_to_id.get(&whole) {
            out.push(id);
            return;
        }

        // Standard BPE merge loop (lowest rank pair merged first)
        loop {
            if symbols.len() < 2 {
                break;
            }
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..symbols.len() - 1 {
                if let Some(&rank) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let merged = format!("{}{}", symbols[best_idx], symbols[best_idx + 1]);
            symbols[best_idx] = merged;
            symbols.remove(best_idx + 1);
        }

        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                // Fallback: byte-by-byte
                for ch in sym.chars() {
                    let s = ch.to_string();
                    if let Some(&id) = self.token_to_id.get(&s) {
                        out.push(id);
                    }
                }
            }
        }
    }

    pub fn encode(&self, text: &str, add_bos_override: Option<bool>) -> Vec<u32> {
        let mut ids = Vec::new();
        let should_add_bos = add_bos_override.unwrap_or(self.add_bos);
        if should_add_bos {
            if let Some(bos) = self.bos_id {
                ids.push(bos);
            }
        }

        // Split on special tokens first
        let mut pos = 0usize;
        let bytes = text.as_bytes();
        let mut plain_start = 0usize;
        while pos < bytes.len() {
            let mut found_special: Option<(usize, u32)> = None;
            if bytes[pos] == b'<' || bytes[pos] == b'[' {
                let rest = &text[pos..];
                for (st, id) in &self.special_tokens {
                    if rest.starts_with(st.as_str()) {
                        found_special = Some((st.len(), *id));
                        break;
                    }
                }
            }
            if let Some((slen, sid)) = found_special {
                if plain_start < pos {
                    for chunk in Self::pretokenize(&text[plain_start..pos]) {
                        self.bpe_encode_chunk(chunk, &mut ids);
                    }
                }
                ids.push(sid);
                pos += slen;
                plain_start = pos;
            } else {
                let ch = text[pos..].chars().next().unwrap();
                pos += ch.len_utf8();
            }
        }
        if plain_start < text.len() {
            for chunk in Self::pretokenize(&text[plain_start..]) {
                self.bpe_encode_chunk(chunk, &mut ids);
            }
        }
        ids
    }

    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        let idx = id as usize;
        if idx >= self.vocab.len() {
            return Vec::new();
        }
        let s = &self.vocab[idx];
        // Special tokens: return empty or literal depending on type
        if (s.starts_with("<|") && s.ends_with("|>"))
            || s == "<s>"
            || s == "</s>"
            || s == "[INST]"
            || s == "[/INST]"
            || s == "[SYSTEM_PROMPT]"
            || s == "[/SYSTEM_PROMPT]"
            || s == "[MODEL_SETTINGS]"
            || s == "[/MODEL_SETTINGS]"
        {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(s.len());
        for ch in s.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                out.push(b);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
