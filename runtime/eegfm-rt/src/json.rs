//! A small JSON reader for bundle metadata (no dependency, enough for what numpy/json.dumps writes).

use crate::Error;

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
    pub fn get(&self, k: &str) -> Option<&Json> {
        match self {
            Json::Obj(v) => v.iter().find(|(a, _)| a == k).map(|(_, b)| b),
            _ => None,
        }
    }
    pub fn num(&self) -> Option<f64> {
        match self {
            Json::Num(x) => Some(*x),
            Json::Bool(b) => Some(*b as i32 as f64),
            _ => None,
        }
    }
    pub fn str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(v) => Some(v),
            _ => None,
        }
    }
    pub fn obj(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Obj(v) => Some(v),
            _ => None,
        }
    }
    pub fn parse(s: &str) -> Result<Json, Error> {
        let b = s.as_bytes();
        let mut p = 0;
        let v = value(b, &mut p)?;
        ws(b, &mut p);
        if p != b.len() {
            return Err(Error::Format("trailing characters after JSON".into()));
        }
        Ok(v)
    }
}

fn ws(b: &[u8], p: &mut usize) {
    while *p < b.len() && matches!(b[*p], b' ' | b'\n' | b'\r' | b'\t') {
        *p += 1;
    }
}

fn err<T>(m: &str) -> Result<T, Error> {
    Err(Error::Format(format!("JSON: {m}")))
}

fn value(b: &[u8], p: &mut usize) -> Result<Json, Error> {
    ws(b, p);
    match b.get(*p) {
        None => err("unexpected end"),
        Some(b'{') => {
            *p += 1;
            let mut v = Vec::new();
            ws(b, p);
            if b.get(*p) == Some(&b'}') {
                *p += 1;
                return Ok(Json::Obj(v));
            }
            loop {
                ws(b, p);
                let k = match value(b, p)? {
                    Json::Str(s) => s,
                    _ => return err("object key"),
                };
                ws(b, p);
                if b.get(*p) != Some(&b':') {
                    return err("expected ':'");
                }
                *p += 1;
                let x = value(b, p)?;
                v.push((k, x));
                ws(b, p);
                match b.get(*p) {
                    Some(b',') => *p += 1,
                    Some(b'}') => {
                        *p += 1;
                        return Ok(Json::Obj(v));
                    }
                    _ => return err("expected ',' or '}'"),
                }
            }
        }
        Some(b'[') => {
            *p += 1;
            let mut v = Vec::new();
            ws(b, p);
            if b.get(*p) == Some(&b']') {
                *p += 1;
                return Ok(Json::Arr(v));
            }
            loop {
                v.push(value(b, p)?);
                ws(b, p);
                match b.get(*p) {
                    Some(b',') => *p += 1,
                    Some(b']') => {
                        *p += 1;
                        return Ok(Json::Arr(v));
                    }
                    _ => return err("expected ',' or ']'"),
                }
            }
        }
        Some(b'"') => {
            *p += 1;
            let mut s = String::new();
            loop {
                let c = *b.get(*p).ok_or_else(|| Error::Format("JSON: open string".into()))?;
                *p += 1;
                match c {
                    b'"' => return Ok(Json::Str(s)),
                    b'\\' => {
                        let e = *b.get(*p).ok_or_else(|| Error::Format("JSON: open escape".into()))?;
                        *p += 1;
                        match e {
                            b'n' => s.push('\n'),
                            b't' => s.push('\t'),
                            b'r' => s.push('\r'),
                            b'b' => s.push('\u{8}'),
                            b'f' => s.push('\u{c}'),
                            b'u' => {
                                let h = std::str::from_utf8(b.get(*p..*p + 4).unwrap_or(b"0000")).unwrap_or("0000");
                                let mut u = u32::from_str_radix(h, 16).unwrap_or(0xfffd);
                                *p += 4;
                                if (0xd800..0xdc00).contains(&u) && b.get(*p..*p + 2) == Some(b"\\u") {
                                    let h2 = std::str::from_utf8(&b[*p + 2..*p + 6]).unwrap_or("0000");
                                    let lo = u32::from_str_radix(h2, 16).unwrap_or(0);
                                    u = 0x10000 + ((u - 0xd800) << 10) + (lo.wrapping_sub(0xdc00) & 0x3ff);
                                    *p += 6;
                                }
                                s.push(char::from_u32(u).unwrap_or('\u{fffd}'));
                            }
                            o => s.push(o as char),
                        }
                    }
                    _ => {
                        // copy a run of plain bytes (valid UTF-8 in, valid UTF-8 out)
                        let st = *p - 1;
                        while *p < b.len() && b[*p] != b'"' && b[*p] != b'\\' {
                            *p += 1;
                        }
                        s.push_str(std::str::from_utf8(&b[st..*p]).map_err(|_| Error::Format("JSON: utf-8".into()))?);
                    }
                }
            }
        }
        Some(b't') if b[*p..].starts_with(b"true") => {
            *p += 4;
            Ok(Json::Bool(true))
        }
        Some(b'f') if b[*p..].starts_with(b"false") => {
            *p += 5;
            Ok(Json::Bool(false))
        }
        Some(b'n') if b[*p..].starts_with(b"null") => {
            *p += 4;
            Ok(Json::Null)
        }
        Some(b'N') if b[*p..].starts_with(b"NaN") => {
            *p += 3;
            Ok(Json::Num(f64::NAN))
        }
        Some(b'I') if b[*p..].starts_with(b"Infinity") => {
            *p += 8;
            Ok(Json::Num(f64::INFINITY))
        }
        Some(_) => {
            let st = *p;
            if b[*p] == b'-' && b[*p + 1..].starts_with(b"Infinity") {
                *p += 9;
                return Ok(Json::Num(f64::NEG_INFINITY));
            }
            while *p < b.len() && matches!(b[*p], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                *p += 1;
            }
            let t = std::str::from_utf8(&b[st..*p]).unwrap_or("");
            t.parse::<f64>().map(Json::Num).map_err(|_| Error::Format(format!("JSON: bad token at {st}")))
        }
    }
}
