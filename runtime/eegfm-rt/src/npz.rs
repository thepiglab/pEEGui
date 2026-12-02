//! Minimal reader for the `.npz` files `np.savez` writes: a zip archive of stored (uncompressed) `.npy` members, with
//! zip64 extra fields (numpy opens every member with `force_zip64=True`). Arrays are read in place ([`View`]): the
//! model packs its weights straight from the archive bytes, so loading holds the archive plus the packed weights,
//! never a third decoded copy. (Adapted from an earlier ECG runtime by the same authors.)

use std::collections::HashMap;

use crate::Error;

/// One array of an archive, borrowed: dtype string as numpy writes it (`<f4`, `<f2`, `|i1`, ...), shape, raw bytes.
#[derive(Debug, Clone)]
pub struct View<'a> {
    pub descr: String,
    pub shape: Vec<usize>,
    pub data: &'a [u8],
}

impl<'a> View<'a> {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Values as f32 (float16, float64 and integers converted).
    pub fn to_f32(&self) -> Result<Vec<f32>, Error> {
        let d = self.data;
        Ok(match self.descr.as_str() {
            "<f4" => d.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "<f2" => d.chunks_exact(2).map(|c| crate::f16::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            "<f8" => d.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
            _ => self.to_i64()?.into_iter().map(|v| v as f32).collect(),
        })
    }
    pub fn to_i64(&self) -> Result<Vec<i64>, Error> {
        let d = self.data;
        Ok(match self.descr.as_str() {
            "<i8" => d.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect(),
            "<i4" => d.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect(),
            "|i1" => d.iter().map(|&c| c as i8 as i64).collect(),
            "|u1" | "|b1" => d.iter().map(|&c| c as i64).collect(),
            s => return Err(Error::Format(format!("dtype {s} where integers were expected"))),
        })
    }
    /// float16 bits (dtype `<f2`).
    pub fn f16_bits(&self) -> Result<Vec<u16>, Error> {
        if self.descr != "<f2" {
            return Err(Error::Format(format!("dtype {} where float16 was expected", self.descr)));
        }
        Ok(self.data.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }
    /// int8 values (dtype `|i1`).
    pub fn i8s(&self) -> Result<&'a [i8], Error> {
        if self.descr != "|i1" {
            return Err(Error::Format(format!("dtype {} where int8 was expected", self.descr)));
        }
        // SAFETY: u8 and i8 have the same size and alignment
        Ok(unsafe { std::slice::from_raw_parts(self.data.as_ptr() as *const i8, self.data.len()) })
    }
    /// A numpy unicode scalar (`<U...`), e.g. the bundle's JSON meta.
    pub fn string(&self) -> Result<String, Error> {
        if !self.descr.starts_with("<U") {
            return Err(Error::Format(format!("dtype {} where a string was expected", self.descr)));
        }
        let mut out = String::new();
        for c in self.data.chunks_exact(4) {
            let u = u32::from_le_bytes(c.try_into().unwrap());
            if u == 0 {
                break;
            }
            out.push(char::from_u32(u).unwrap_or('\u{fffd}'));
        }
        Ok(out)
    }
}

fn u16le(b: &[u8], o: usize) -> Result<u16, Error> {
    b.get(o..o + 2).map(|s| u16::from_le_bytes([s[0], s[1]])).ok_or_else(|| Error::Format("truncated zip".into()))
}
fn u32le(b: &[u8], o: usize) -> Result<u32, Error> {
    b.get(o..o + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| Error::Format("truncated zip".into()))
}
fn u64le(b: &[u8], o: usize) -> Result<u64, Error> {
    b.get(o..o + 8)
        .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
        .ok_or_else(|| Error::Format("truncated zip".into()))
}

/// Member name -> byte range of its (stored) contents.
pub fn zip_members(b: &[u8]) -> Result<Vec<(String, std::ops::Range<usize>)>, Error> {
    if b.len() < 22 {
        return Err(Error::Format("not a zip file".into()));
    }
    let mut eocd = None;
    let lo = b.len().saturating_sub(22 + 65535);
    let mut i = b.len() - 22;
    loop {
        if &b[i..i + 4] == b"PK\x05\x06" {
            eocd = Some(i);
            break;
        }
        if i == lo {
            break;
        }
        i -= 1;
    }
    let e = eocd.ok_or_else(|| Error::Format("zip end record not found".into()))?;
    let mut n_entries = u16le(b, e + 10)? as u64;
    let mut cd_off = u32le(b, e + 16)? as u64;
    if (n_entries == 0xFFFF || cd_off == 0xFFFF_FFFF) && e >= 20 && &b[e - 20..e - 16] == b"PK\x06\x07" {
        let z64 = u64le(b, e - 12)? as usize;
        if b.get(z64..z64 + 4) != Some(b"PK\x06\x06") {
            return Err(Error::Format("bad zip64 end record".into()));
        }
        n_entries = u64le(b, z64 + 32)?;
        cd_off = u64le(b, z64 + 48)?;
    }
    let mut out = Vec::with_capacity(n_entries as usize);
    let mut p = cd_off as usize;
    for _ in 0..n_entries {
        if b.get(p..p + 4) != Some(b"PK\x01\x02") {
            return Err(Error::Format("bad zip central directory".into()));
        }
        let method = u16le(b, p + 10)?;
        let mut csize = u32le(b, p + 20)? as u64;
        let mut usize_ = u32le(b, p + 24)? as u64;
        let nlen = u16le(b, p + 28)? as usize;
        let xlen = u16le(b, p + 30)? as usize;
        let clen = u16le(b, p + 32)? as usize;
        let mut loff = u32le(b, p + 42)? as u64;
        let name = String::from_utf8_lossy(b.get(p + 46..p + 46 + nlen).ok_or_else(|| Error::Format("truncated zip".into()))?)
            .into_owned();
        let mut x = p + 46 + nlen;
        let xend = x + xlen;
        while x + 4 <= xend {
            let id = u16le(b, x)?;
            let sz = u16le(b, x + 2)? as usize;
            if id == 1 {
                let mut q = x + 4;
                if usize_ == 0xFFFF_FFFF {
                    usize_ = u64le(b, q)?;
                    q += 8;
                }
                if csize == 0xFFFF_FFFF {
                    csize = u64le(b, q)?;
                    q += 8;
                }
                if loff == 0xFFFF_FFFF {
                    loff = u64le(b, q)?;
                }
            }
            x += 4 + sz;
        }
        if method != 0 {
            return Err(Error::Format(format!("{name}: compressed zip member (use np.savez, not savez_compressed)")));
        }
        if csize != usize_ {
            return Err(Error::Format(format!("{name}: stored member with differing sizes")));
        }
        let l = loff as usize;
        if b.get(l..l + 4) != Some(b"PK\x03\x04") {
            return Err(Error::Format(format!("{name}: bad local header")));
        }
        let start = l + 30 + u16le(b, l + 26)? as usize + u16le(b, l + 28)? as usize;
        let end = start + csize as usize;
        if end > b.len() {
            return Err(Error::Format(format!("{name}: truncated")));
        }
        out.push((name, start..end));
        p += 46 + nlen + xlen + clen;
    }
    Ok(out)
}

fn header_field<'a>(h: &'a str, key: &str) -> Option<&'a str> {
    let k = format!("'{key}'");
    let i = h.find(&k)? + k.len();
    let rest = h[i..].trim_start().strip_prefix(':')?.trim_start();
    Some(rest)
}

fn width(descr: &str) -> Result<usize, Error> {
    Ok(match descr {
        "<f8" | "<i8" => 8,
        "<f4" | "<i4" => 4,
        "<f2" => 2,
        "|i1" | "|u1" | "|b1" => 1,
        s if s.starts_with("<U") => 4 * s[2..].parse::<usize>().map_err(|_| Error::Format(format!("bad dtype {s}")))?,
        s => return Err(Error::Format(format!("unsupported npy dtype {s}"))),
    })
}

/// One `.npy` file (version 1 to 3, C order, little endian), borrowed.
pub fn parse_npy(b: &[u8]) -> Result<View<'_>, Error> {
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(Error::Format("not an npy array".into()));
    }
    let (hlen, hstart) = if b[6] == 1 { (u16le(b, 8)? as usize, 10) } else { (u32le(b, 8)? as usize, 12) };
    let h = std::str::from_utf8(b.get(hstart..hstart + hlen).ok_or_else(|| Error::Format("truncated npy".into()))?)
        .map_err(|_| Error::Format("npy header not utf-8".into()))?;
    let descr = header_field(h, "descr").ok_or_else(|| Error::Format("npy header without descr".into()))?;
    let descr = descr.trim_start_matches(['\'', '"']);
    let descr = descr[..descr.find(['\'', '"']).unwrap_or(descr.len())].to_string();
    let fortran = header_field(h, "fortran_order").map(|s| s.starts_with("True")).unwrap_or(false);
    let shp = header_field(h, "shape").ok_or_else(|| Error::Format("npy header without shape".into()))?;
    let shp = &shp[1..shp.find(')').ok_or_else(|| Error::Format("bad npy shape".into()))?];
    let shape: Vec<usize> = shp
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|_| Error::Format(format!("bad npy shape {shp}"))))
        .collect::<Result<_, _>>()?;
    if fortran && shape.len() > 1 {
        return Err(Error::Format("Fortran-order arrays are not supported".into()));
    }
    let n: usize = shape.iter().product();
    let w = width(&descr)?;
    let data = b.get(hstart + hlen..hstart + hlen + n * w).ok_or_else(|| Error::Format("npy data truncated".into()))?;
    Ok(View { descr, shape, data })
}

/// All arrays of an `.npz` (member names without the `.npy` suffix), borrowed from `bytes`.
pub fn read_npz(bytes: &[u8]) -> Result<HashMap<String, View<'_>>, Error> {
    let mut out = HashMap::new();
    for (name, r) in zip_members(bytes)? {
        let key = name.strip_suffix(".npy").unwrap_or(&name).to_string();
        out.insert(key, parse_npy(&bytes[r])?);
    }
    Ok(out)
}

/// One array of an archive, owned (the whole `.npy` member; `off` is where the values start).
#[derive(Debug, Clone)]
pub struct Array {
    pub descr: String,
    pub shape: Vec<usize>,
    pub buf: Vec<u8>,
    pub off: usize,
}

impl Array {
    /// Parse a whole `.npy` member, keeping its bytes.
    pub fn from_npy(buf: Vec<u8>) -> Result<Array, Error> {
        let (descr, shape, off) = {
            let v = parse_npy(&buf)?;
            let off = v.data.as_ptr() as usize - buf.as_ptr() as usize;
            (v.descr, v.shape, off)
        };
        Ok(Array { descr, shape, buf, off })
    }
    pub fn view(&self) -> View<'_> {
        let n: usize = self.shape.iter().product();
        let w = width(&self.descr).unwrap_or(1);
        View { descr: self.descr.clone(), shape: self.shape.clone(), data: &self.buf[self.off..self.off + n * w] }
    }
}

/// Reads an `.npz` written by `np.savez` as a stream of chunks (a download in progress), member by member from the
/// local file headers: each member's bytes are held only until it is complete, then handed back from `push`. Needs
/// stored members whose local header carries the sizes (np.savez on a seekable file: zip64 extra with the sizes);
/// a member written with a data descriptor (sizes after the data) is refused. The central directory at the end is
/// skipped.
#[derive(Default)]
pub struct StreamReader {
    head: Vec<u8>,
    name: String,
    need: usize,
    data: Vec<u8>,
    state: u8, // 0 local header (30 bytes), 1 name + extra, 2 data, 3 done
    xlen: usize,
    size: u64,
    pub bytes_in: u64,
}

impl StreamReader {
    pub fn new() -> StreamReader {
        StreamReader { need: 30, ..Default::default() }
    }

    /// True once the central directory (the end of the members) has been reached.
    pub fn done(&self) -> bool {
        self.state == 3
    }

    /// Feed the next bytes; returns the members completed by them (name without `.npy`, array).
    pub fn push(&mut self, mut chunk: &[u8]) -> Result<Vec<(String, Array)>, Error> {
        self.bytes_in += chunk.len() as u64;
        let mut out = Vec::new();
        while !chunk.is_empty() && self.state != 3 {
            match self.state {
                0 | 1 => {
                    let take = (self.need - self.head.len()).min(chunk.len());
                    self.head.extend_from_slice(&chunk[..take]);
                    chunk = &chunk[take..];
                    if self.head.len() < self.need {
                        continue;
                    }
                    if self.state == 0 {
                        let h = &self.head;
                        if &h[..4] != b"PK\x03\x04" {
                            if &h[..4] == b"PK\x01\x02" || &h[..4] == b"PK\x05\x06" || &h[..4] == b"PK\x06\x06" {
                                self.state = 3;
                                continue;
                            }
                            return Err(Error::Format("zip stream: bad local header".into()));
                        }
                        let flags = u16le(h, 6)?;
                        let method = u16le(h, 8)?;
                        if method != 0 {
                            return Err(Error::Format("zip stream: compressed member (use np.savez)".into()));
                        }
                        if flags & 8 != 0 {
                            return Err(Error::Format("zip stream: member sizes after the data (not seekable when \
                                                      written); load the whole file instead".into()));
                        }
                        self.size = u32le(h, 18)? as u64;
                        let nlen = u16le(h, 26)? as usize;
                        self.xlen = u16le(h, 28)? as usize;
                        self.need = 30 + nlen + self.xlen;
                        self.state = 1;
                    } else {
                        let nlen = self.need - 30 - self.xlen;
                        let h = &self.head;
                        self.name = String::from_utf8_lossy(&h[30..30 + nlen]).into_owned();
                        let usize32 = u32le(h, 22)?;
                        let mut x = 30 + nlen;
                        let xend = self.need;
                        while x + 4 <= xend {
                            let id = u16le(h, x)?;
                            let sz = u16le(h, x + 2)? as usize;
                            if id == 1 {
                                // zip64: uncompressed size then compressed size, each only if its 32-bit field is full
                                let mut q = x + 4;
                                let mut usz = usize32 as u64;
                                if usize32 == 0xFFFF_FFFF {
                                    usz = u64le(h, q)?;
                                    q += 8;
                                }
                                if self.size == 0xFFFF_FFFF {
                                    self.size = u64le(h, q)?;
                                } else {
                                    let _ = usz;
                                }
                            }
                            x += 4 + sz;
                        }
                        if self.size == 0xFFFF_FFFF {
                            return Err(Error::Format("zip stream: member size missing".into()));
                        }
                        self.data = Vec::with_capacity(self.size as usize);
                        self.state = 2;
                    }
                }
                _ => {
                    let left = self.size as usize - self.data.len();
                    let take = left.min(chunk.len());
                    self.data.extend_from_slice(&chunk[..take]);
                    chunk = &chunk[take..];
                    if self.data.len() == self.size as usize {
                        let buf = std::mem::take(&mut self.data);
                        let key = self.name.strip_suffix(".npy").unwrap_or(&self.name).to_string();
                        out.push((key, Array::from_npy(buf)?));
                        self.head.clear();
                        self.need = 30;
                        self.state = 0;
                    }
                }
            }
        }
        Ok(out)
    }
}
