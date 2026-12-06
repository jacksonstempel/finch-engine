//! Minimal JSON reader (for the weights file's header and the config in its metadata).
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn parse(text: &str) -> Result<Json, String> {
        let mut p = Parser { s: text.as_bytes(), i: 0, depth: 0 };
        let v = p.value()?;
        p.space();
        if p.i != p.s.len() {
            return Err(format!("json: trailing data at byte {}", p.i));
        }
        Ok(v)
    }
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn num(&self) -> Option<f64> {
        match self {
            Json::Num(x) => Some(*x),
            _ => None,
        }
    }
    pub fn arr(&self) -> &[Json] {
        match self {
            Json::Arr(a) => a,
            _ => &[],
        }
    }
}

/// Serializes `s` as a JSON string literal, escaping control characters and JS line separators (`U+2028`/`U+2029`).
pub fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c == '\u{7f}' || c == '\u{2028}' || c == '\u{2029}' => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

const MAX_DEPTH: usize = 128;

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    depth: usize,
}

impl Parser<'_> {
    fn space(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\n' | b'\t' | b'\r') {
            self.i += 1;
        }
    }
    fn err<T>(&self, what: &str) -> Result<T, String> {
        Err(format!("json: {what} at byte {}", self.i))
    }
    fn literal(&mut self, word: &str, v: Json) -> Result<Json, String> {
        if self.s[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(v)
        } else {
            self.err("unexpected token")
        }
    }
    fn value(&mut self) -> Result<Json, String> {
        self.space();
        match self.s.get(self.i) {
            None => self.err("unexpected end"),
            Some(b'{') => {
                if self.depth >= MAX_DEPTH {
                    return self.err("too deeply nested");
                }
                self.depth += 1;
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    self.space();
                    if self.s.get(self.i) == Some(&b'}') {
                        self.i += 1;
                        self.depth -= 1;
                        return Ok(Json::Obj(items));
                    }
                    if !items.is_empty() {
                        if self.s.get(self.i) != Some(&b',') {
                            return self.err("expected , or }");
                        }
                        self.i += 1;
                        self.space();
                    }
                    let key = self.string()?;
                    self.space();
                    if self.s.get(self.i) != Some(&b':') {
                        return self.err("expected :");
                    }
                    self.i += 1;
                    items.push((key, self.value()?));
                }
            }
            Some(b'[') => {
                if self.depth >= MAX_DEPTH {
                    return self.err("too deeply nested");
                }
                self.depth += 1;
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    self.space();
                    if self.s.get(self.i) == Some(&b']') {
                        self.i += 1;
                        self.depth -= 1;
                        return Ok(Json::Arr(items));
                    }
                    if !items.is_empty() {
                        if self.s.get(self.i) != Some(&b',') {
                            return self.err("expected , or ]");
                        }
                        self.i += 1;
                    }
                    items.push(self.value()?);
                }
            }
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.literal("true", Json::Bool(true)),
            Some(b'f') => self.literal("false", Json::Bool(false)),
            Some(b'n') => self.literal("null", Json::Null),
            Some(_) => {
                let start = self.i;
                while self.i < self.s.len() && matches!(self.s[self.i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                    self.i += 1;
                }
                match std::str::from_utf8(&self.s[start..self.i]).ok().and_then(|t| t.parse::<f64>().ok()) {
                    Some(x) if x.is_finite() => Ok(Json::Num(x)),
                    _ => self.err("bad number"),
                }
            }
        }
    }
    fn hex4(&mut self) -> Result<u32, String> {
        let h = self.s.get(self.i..self.i + 4).and_then(|b| std::str::from_utf8(b).ok());
        match h.and_then(|h| u32::from_str_radix(h, 16).ok()) {
            Some(x) => {
                self.i += 4;
                Ok(x)
            }
            None => self.err("bad \\u escape"),
        }
    }
    fn string(&mut self) -> Result<String, String> {
        if self.s.get(self.i) != Some(&b'"') {
            return self.err("expected string");
        }
        self.i += 1;
        let mut out = Vec::new();
        loop {
            let start = self.i;
            while self.i < self.s.len() && self.s[self.i] != b'"' && self.s[self.i] != b'\\' {
                self.i += 1;
            }
            out.extend_from_slice(&self.s[start..self.i]);
            match self.s.get(self.i) {
                None => return self.err("unterminated string"),
                Some(b'"') => {
                    self.i += 1;
                    return String::from_utf8(out).or_else(|_| self.err("string is not UTF-8"));
                }
                Some(_) => {
                    self.i += 2;
                    let c = match self.s.get(self.i - 1) {
                        Some(b'n') => '\n',
                        Some(b't') => '\t',
                        Some(b'r') => '\r',
                        Some(b'b') => '\u{8}',
                        Some(b'f') => '\u{c}',
                        Some(b'u') => {
                            let mut u = self.hex4()?;
                            if (0xD800..0xDC00).contains(&u) && self.s[self.i..].starts_with(b"\\u") {
                                let saved = self.i;
                                self.i += 2;
                                match self.hex4() {
                                    Ok(lo) if (0xDC00..0xE000).contains(&lo) => {
                                        u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                                    }
                                    _ => self.i = saved,
                                }
                            }
                            char::from_u32(u).unwrap_or('\u{FFFD}')
                        }
                        Some(&c) if matches!(c, b'"' | b'\\' | b'/') => c as char,
                        _ => return self.err("bad escape"),
                    };
                    out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Json;
    #[test]
    fn parses_nested_values_and_escapes() {
        let j = Json::parse(r#" {"a": [1, -2.5e1, true, null], "b": {"c": "x\n\"y\"é😀"}, "d": []} "#).unwrap();
        assert_eq!(j.get("a").unwrap().arr()[1].num(), Some(-25.0));
        assert_eq!(j.get("b").unwrap().get("c").unwrap().str(), Some("x\n\"y\"\u{e9}\u{1F600}"));
        assert!(j.get("d").unwrap().arr().is_empty());
        assert!(Json::parse("{\"a\": 1,}").is_err());
    }
    #[test]
    fn rejects_deep_nesting_non_finite_and_preserves_following_escape_on_bad_surrogate() {
        let deep = "[".repeat(200) + &"]".repeat(200);
        assert!(Json::parse(&deep).is_err());
        assert!(Json::parse("1e400").is_err());
        assert!(Json::parse("-1e400").is_err());
        assert_eq!(Json::parse(r#""\uD800\u0041""#).unwrap().str(), Some("\u{FFFD}A"));
        assert_eq!(Json::parse(r#""\uD83D\uDE00""#).unwrap().str(), Some("\u{1F600}"));
    }
}
