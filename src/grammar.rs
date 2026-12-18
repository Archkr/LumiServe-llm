//! Zero-dependency JSON Schema constrained decoding validator and tool-call parser.

use crate::server::JsonValue;

/// Parsed tool call returned in OpenAI `message.tool_calls` / SSE deltas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Extract tool calls from model output supporting:
/// 1. Mistral format: `[TOOL_CALLS]func_name[ARGS]{...}` (seen in NemoChonk template)
/// 2. XML/Qwen format: `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`
/// Returns `(remaining_visible_content, tool_calls)`.
pub fn parse_tool_calls(text: &str) -> (String, Vec<ParsedToolCall>) {
    let mut calls = Vec::new();
    let mut visible = String::new();
    let mut rest = text;
    let mut idx = 0usize;

    // 1. Parse Mistral `[TOOL_CALLS]name[ARGS]{json}` segments
    if rest.contains("[TOOL_CALLS]") {
        while let Some(pos) = rest.find("[TOOL_CALLS]") {
            visible.push_str(&rest[..pos]);
            let after_tag = &rest[pos + "[TOOL_CALLS]".len()..];
            let Some(args_pos) = after_tag.find("[ARGS]") else {
                // Keep incomplete tag or JSON-array fallback
                let trimmed = after_tag.trim_start();
                if let Some((json_slice, consumed)) = extract_balanced_json(trimmed) {
                    if let Ok(JsonValue::Array(arr)) = JsonValue::parse(json_slice) {
                        for item in arr {
                            if let Some(name) = item.get("name").and_then(|v| v.as_str()) {
                                let args = item
                                    .get("arguments")
                                    .map(json_value_to_string)
                                    .unwrap_or_else(|| "{}".to_string());
                                idx += 1;
                                calls.push(ParsedToolCall {
                                    id: format!("call_{idx}"),
                                    name: name.to_string(),
                                    arguments: args,
                                });
                            }
                        }
                        let off = after_tag.len() - trimmed.len() + consumed;
                        rest = &after_tag[off..];
                        continue;
                    }
                }
                visible.push_str("[TOOL_CALLS]");
                rest = after_tag;
                continue;
            };
            let name = after_tag[..args_pos].trim().to_string();
            let after_args = &after_tag[args_pos + "[ARGS]".len()..];
            let trimmed = after_args.trim_start();
            if let Some((json_slice, consumed)) = extract_balanced_json(trimmed) {
                idx += 1;
                calls.push(ParsedToolCall {
                    id: format!("call_{idx}"),
                    name,
                    arguments: json_slice.to_string(),
                });
                let off = after_args.len() - trimmed.len() + consumed;
                rest = &after_args[off..];
            } else {
                idx += 1;
                calls.push(ParsedToolCall {
                    id: format!("call_{idx}"),
                    name,
                    arguments: "{}".to_string(),
                });
                rest = after_args;
            }
        }
        visible.push_str(rest);
        return (visible.trim().to_string(), calls);
    }

    // 2. Parse `<tool_call>...</tool_call>` blocks
    while let Some(start) = rest.find("<tool_call>") {
        visible.push_str(&rest[..start]);
        let inner_start = start + "<tool_call>".len();
        let Some(end_rel) = rest[inner_start..].find("</tool_call>") else {
            visible.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let inner = rest[inner_start..inner_start + end_rel].trim();
        if let Ok(val) = JsonValue::parse(inner) {
            if let Some(name) = val.get("name").and_then(|v| v.as_str()) {
                let args = val
                    .get("arguments")
                    .map(json_value_to_string)
                    .unwrap_or_else(|| "{}".to_string());
                idx += 1;
                calls.push(ParsedToolCall {
                    id: format!("call_{idx}"),
                    name: name.to_string(),
                    arguments: args,
                });
            }
        }
        rest = &rest[inner_start + end_rel + "</tool_call>".len()..];
    }
    visible.push_str(rest);
    (visible.trim().to_string(), calls)
}

fn json_value_to_string(v: &JsonValue) -> String {
    match v {
        JsonValue::String(s) => s.clone(),
        other => other.to_json_string(),
    }
}

/// Extract a single balanced JSON object or array from the start of `s`.
fn extract_balanced_json(s: &str) -> Option<(&str, usize)> {
    let bytes = s.as_bytes();
    let open = *bytes.first()?;
    if open != b'{' && open != b'[' {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some((&s[..=i], i + 1));
                }
            }
            _ => {}
        }
    }
    None
}

/// Incremental JSON syntax + optional schema constraint for `sample_constrained`.
/// Validates that appending candidate token bytes keeps the buffer a valid prefix of a
/// JSON value matching `root_type` (object/array/any) and stops once a complete JSON
/// value is closed.
#[derive(Debug, Clone)]
pub struct JsonConstraint {
    pub schema: Option<JsonValue>,
    pub expect_object: bool,
    pub buffer: String,
    pub completed: bool,
}

impl JsonConstraint {
    pub fn json_object() -> Self {
        Self {
            schema: None,
            expect_object: true,
            buffer: String::new(),
            completed: false,
        }
    }

    pub fn from_schema(schema: JsonValue) -> Self {
        let expect_object = schema
            .get("type")
            .and_then(|v| v.as_str())
            .map(|t| t == "object")
            .unwrap_or(false);
        Self {
            schema: Some(schema),
            expect_object,
            buffer: String::new(),
            completed: false,
        }
    }

    pub fn push_str(&mut self, piece: &str) {
        self.buffer.push_str(piece);
        let trimmed = self.buffer.trim();
        if !trimmed.is_empty() && extract_balanced_json(trimmed).map(|(_, n)| n == trimmed.len()).unwrap_or(false) {
            self.completed = true;
        }
    }

    /// Returns `true` if appending `piece` keeps the output a valid JSON prefix (or completed JSON).
    pub fn allows_piece(&self, piece: &str) -> bool {
        if self.completed {
            return piece.trim().is_empty();
        }
        let mut cand = String::with_capacity(self.buffer.len() + piece.len());
        cand.push_str(&self.buffer);
        cand.push_str(piece);
        let s = cand.trim_start();
        if s.is_empty() {
            return true;
        }
        let first = s.as_bytes()[0];
        if self.expect_object && first != b'{' {
            return false;
        }
        if !is_valid_json_prefix(s) {
            return false;
        }
        // If this piece closes the top-level JSON value and we have a schema, validate against schema!
        if let (Some(schema), Some((val_slice, consumed))) = (&self.schema, extract_balanced_json(s)) {
            if s[consumed..].trim().is_empty() {
                if let Ok(parsed) = JsonValue::parse(val_slice) {
                    return validate_schema(&parsed, schema);
                }
                return false;
            }
        }
        true
    }
}

/// Fast prefix validator for RFC 8259 JSON (tracks container stack, strings, escapes, numbers).
pub fn is_valid_json_prefix(s: &str) -> bool {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Ctx { ObjKeyOrEnd, ObjColon, ObjVal, ObjCommaOrEnd, ArrValOrEnd, ArrCommaOrEnd }

    let bytes = s.as_bytes();
    let mut stack: Vec<Ctx> = Vec::new();
    let mut i = 0usize;

    let skip_ws = |mut idx: usize| -> usize {
        while idx < bytes.len() && matches!(bytes[idx], b' ' | b'\t' | b'\r' | b'\n') {
            idx += 1;
        }
        idx
    };

    let mut expect_val = true;
    while i < bytes.len() {
        i = skip_ws(i);
        if i >= bytes.len() {
            return true;
        }
        let b = bytes[i];

        if let Some(&top) = stack.last() {
            match top {
                Ctx::ObjKeyOrEnd => {
                    if b == b'}' {
                        stack.pop();
                        i += 1;
                        expect_val = false;
                        continue;
                    }
                    if b != b'"' {
                        return false;
                    }
                    match scan_string_prefix(bytes, i) {
                        Some(Some(next)) => {
                            *stack.last_mut().unwrap() = Ctx::ObjColon;
                            i = next;
                            continue;
                        }
                        Some(None) => return true,
                        None => return false,
                    }
                }
                Ctx::ObjColon => {
                    if b != b':' {
                        return false;
                    }
                    *stack.last_mut().unwrap() = Ctx::ObjVal;
                    i += 1;
                    expect_val = true;
                    continue;
                }
                Ctx::ObjCommaOrEnd => {
                    if b == b'}' {
                        stack.pop();
                        i += 1;
                        continue;
                    }
                    if b != b',' {
                        return false;
                    }
                    *stack.last_mut().unwrap() = Ctx::ObjKeyOrEnd;
                    i += 1;
                    // Reject trailing comma before `}` on next iteration
                    let j = skip_ws(i);
                    if j < bytes.len() && bytes[j] == b'}' {
                        return false;
                    }
                    continue;
                }
                Ctx::ArrCommaOrEnd => {
                    if b == b']' {
                        stack.pop();
                        i += 1;
                        continue;
                    }
                    if b != b',' {
                        return false;
                    }
                    *stack.last_mut().unwrap() = Ctx::ArrValOrEnd;
                    i += 1;
                    expect_val = true;
                    let j = skip_ws(i);
                    if j < bytes.len() && bytes[j] == b']' {
                        return false;
                    }
                    continue;
                }
                Ctx::ArrValOrEnd => {
                    if b == b']' {
                        stack.pop();
                        i += 1;
                        expect_val = false;
                        continue;
                    }
                    expect_val = true;
                }
                Ctx::ObjVal => {
                    expect_val = true;
                }
            }
        }

        if !expect_val {
            // Top-level value already closed; no trailing garbage allowed.
            return false;
        }

        // Advance enclosing container state after parsing this value
        if let Some(top) = stack.last_mut() {
            match *top {
                Ctx::ObjVal => *top = Ctx::ObjCommaOrEnd,
                Ctx::ArrValOrEnd => *top = Ctx::ArrCommaOrEnd,
                _ => {}
            }
        }

        match b {
            b'{' => {
                stack.push(Ctx::ObjKeyOrEnd);
                i += 1;
                expect_val = false;
            }
            b'[' => {
                stack.push(Ctx::ArrValOrEnd);
                i += 1;
                expect_val = false;
            }
            b'"' => match scan_string_prefix(bytes, i) {
                Some(Some(next)) => {
                    i = next;
                    expect_val = false;
                }
                Some(None) => return true,
                None => return false,
            },
            b't' => match scan_literal_prefix(bytes, i, b"true") {
                Some(Some(next)) => { i = next; expect_val = false; }
                Some(None) => return true,
                None => return false,
            },
            b'f' => match scan_literal_prefix(bytes, i, b"false") {
                Some(Some(next)) => { i = next; expect_val = false; }
                Some(None) => return true,
                None => return false,
            },
            b'n' => match scan_literal_prefix(bytes, i, b"null") {
                Some(Some(next)) => { i = next; expect_val = false; }
                Some(None) => return true,
                None => return false,
            },
            b'-' | b'0'..=b'9' => {
                let mut j = i;
                if bytes[j] == b'-' {
                    j += 1;
                    if j >= bytes.len() { return true; }
                }
                if !bytes[j].is_ascii_digit() { return false; }
                if bytes[j] == b'0' {
                    j += 1;
                } else {
                    while j < bytes.len() && bytes[j].is_ascii_digit() { j += 1; }
                }
                if j < bytes.len() && bytes[j] == b'.' {
                    j += 1;
                    if j >= bytes.len() { return true; }
                    if !bytes[j].is_ascii_digit() { return false; }
                    while j < bytes.len() && bytes[j].is_ascii_digit() { j += 1; }
                }
                if j < bytes.len() && (bytes[j] == b'e' || bytes[j] == b'E') {
                    j += 1;
                    if j >= bytes.len() { return true; }
                    if bytes[j] == b'+' || bytes[j] == b'-' {
                        j += 1;
                        if j >= bytes.len() { return true; }
                    }
                    if !bytes[j].is_ascii_digit() { return false; }
                    while j < bytes.len() && bytes[j].is_ascii_digit() { j += 1; }
                }
                i = j;
                expect_val = false;
            }
            _ => return false,
        }
    }
    true
}

fn scan_string_prefix(bytes: &[u8], start: usize) -> Option<Option<usize>> {
    let mut i = start + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x20 {
            return None;
        }
        if b == b'\\' {
            i += 1;
            if i >= bytes.len() {
                return Some(None);
            }
            match bytes[i] {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => i += 1,
                b'u' => {
                    for k in 1..=4 {
                        if i + k >= bytes.len() {
                            return Some(None);
                        }
                        if !bytes[i + k].is_ascii_hexdigit() {
                            return None;
                        }
                    }
                    i += 5;
                }
                _ => return None,
            }
            continue;
        }
        if b == b'"' {
            return Some(Some(i + 1));
        }
        i += 1;
    }
    Some(None)
}

fn scan_literal_prefix(bytes: &[u8], start: usize, lit: &[u8]) -> Option<Option<usize>> {
    let rem = bytes.len() - start;
    if rem < lit.len() {
        return if &bytes[start..] == &lit[..rem] { Some(None) } else { None };
    }
    if &bytes[start..start + lit.len()] == lit {
        Some(Some(start + lit.len()))
    } else {
        None
    }
}

/// Lightweight JSON Schema validator (supports `type`, `required`, `properties`,
/// `additionalProperties`, `items`, `enum`).
pub fn validate_schema(val: &JsonValue, schema: &JsonValue) -> bool {
    if let Some(enum_arr) = schema.get("enum").and_then(|v| v.as_array()) {
        if !enum_arr.iter().any(|e| e.to_json_string() == val.to_json_string()) {
            return false;
        }
    }
    if let Some(t) = schema.get("type").and_then(|v| v.as_str()) {
        let ok = match t {
            "object" => matches!(val, JsonValue::Object(_)),
            "array" => matches!(val, JsonValue::Array(_)),
            "string" => matches!(val, JsonValue::String(_)),
            "number" => matches!(val, JsonValue::Number(_)),
            "integer" => matches!(val, JsonValue::Number(n) if n.fract() == 0.0),
            "boolean" => matches!(val, JsonValue::Bool(_)),
            "null" => matches!(val, JsonValue::Null),
            _ => true,
        };
        if !ok {
            return false;
        }
    }
    if let JsonValue::Object(map) = val {
        if let Some(req) = schema.get("required").and_then(|v| v.as_array()) {
            for r in req {
                if let Some(key) = r.as_str() {
                    if !map.iter().any(|(k, _)| k == key) {
                        return false;
                    }
                }
            }
        }
        let props = schema.get("properties").and_then(|v| {
            if let JsonValue::Object(p) = v { Some(p) } else { None }
        });
        let allow_extra = schema
            .get("additionalProperties")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        for (k, v) in map {
            if let Some(p_map) = props {
                if let Some((_, sub_schema)) = p_map.iter().find(|(pk, _)| pk == k) {
                    if !validate_schema(v, sub_schema) {
                        return false;
                    }
                } else if !allow_extra {
                    return false;
                }
            }
        }
    }
    if let JsonValue::Array(arr) = val {
        if let Some(item_schema) = schema.get("items") {
            for item in arr {
                if !validate_schema(item, item_schema) {
                    return false;
                }
            }
        }
    }
    true
}
