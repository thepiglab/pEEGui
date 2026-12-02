//! Bundle loading shared by both architectures: arrays either borrowed from a whole archive in memory
//! (`npz::read_npz`) or owned, as a streaming download delivers them (`npz::StreamReader`). Owned arrays are dropped
//! as soon as they are converted, and matrices named in the meta's "matrices" list can be packed for the kernels the
//! moment they arrive, so a streamed load peaks at about the packed weights plus one member, not archive + weights.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use crate::json::Json;
use crate::kernels::{pack_panels, Linear, Weights};
use crate::model::LoadOptions;
use crate::npz::{read_npz, Array, StreamReader, View};
use crate::sha256::Sha256;
use crate::Error;

/// An owned bundle member: raw, or a matrix already packed into kernel panels.
pub enum Tensor {
    Raw(Array),
    Packed { w: Weights, shape: [usize; 2] },
}

/// Pack a 2-D matrix view (torch layout [n, k]) for the kernels, keeping its storage type (f16 kept unless
/// `f16_to_f32`; int8 without its scale, added by `Store::lin`). None for builds that keep torch layout
/// (Accelerate f32) or arrays that are not matrices.
pub fn pack_view(v: &View, opts: LoadOptions) -> Option<Weights> {
    if v.shape.len() != 2 {
        return None;
    }
    let (n, k) = (v.shape[0], v.shape[1]);
    let d = v.data;
    match v.descr.as_str() {
        "<f2" if !opts.f16_to_f32 => Some(Weights::F16(pack_panels(n, k, |j, kk| {
            let o = 2 * (j * k + kk);
            u16::from_le_bytes([d[o], d[o + 1]])
        }))),
        "|i1" => Some(Weights::I8 { q: pack_panels(n, k, |j, kk| d[j * k + kk] as i8), scale: Vec::new() }),
        "<f4" | "<f2" => {
            if cfg!(all(feature = "accelerate", target_os = "macos")) {
                return None;
            }
            let f16 = v.descr == "<f2";
            Some(Weights::F32(pack_panels(n, k, |j, kk| {
                let i = j * k + kk;
                if f16 {
                    crate::f16::f16_to_f32(u16::from_le_bytes([d[2 * i], d[2 * i + 1]]))
                } else {
                    f32::from_le_bytes([d[4 * i], d[4 * i + 1], d[4 * i + 2], d[4 * i + 3]])
                }
            })))
        }
        _ => None,
    }
}

/// The arrays of a bundle, borrowed or owned.
pub struct Store<'a> {
    borrowed: HashMap<String, View<'a>>,
    owned: RefCell<HashMap<String, Tensor>>,
    pub opts: LoadOptions,
}

impl<'a> Store<'a> {
    pub fn from_bytes(bytes: &'a [u8], opts: LoadOptions) -> Result<Store<'a>, Error> {
        Ok(Store { borrowed: read_npz(bytes)?, owned: RefCell::new(HashMap::new()), opts })
    }
    pub fn from_owned(m: HashMap<String, Tensor>, opts: LoadOptions) -> Store<'static> {
        Store { borrowed: HashMap::new(), owned: RefCell::new(m), opts }
    }
    pub fn has(&self, k: &str) -> bool {
        self.borrowed.contains_key(k) || self.owned.borrow().contains_key(k)
    }
    /// Run f on the array (an owned one is dropped afterwards: every array is read once).
    pub fn with<R>(&self, k: &str, f: impl FnOnce(&View) -> Result<R, Error>) -> Result<R, Error> {
        if let Some(v) = self.borrowed.get(k) {
            return f(v);
        }
        let t = self.owned.borrow_mut().remove(k).ok_or_else(|| Error::Format(format!("bundle: missing array {k}")))?;
        match t {
            Tensor::Raw(a) => f(&a.view()),
            Tensor::Packed { .. } => Err(Error::Format(format!("bundle: {k} was packed as a matrix"))),
        }
    }
    pub fn string(&self, k: &str) -> Result<String, Error> {
        self.with(k, |v| v.string())
    }
    pub fn vec(&self, k: &str, shape: &[usize]) -> Result<Vec<f32>, Error> {
        self.with(k, |v| {
            if v.shape != shape {
                return Err(Error::Format(format!("bundle: {k} has shape {:?}, expected {shape:?}", v.shape)));
            }
            v.to_f32()
        })
    }
    /// nn.Linear `k` ([n, k_in] weight, optional bias, int8 scale `k.weight.scale`).
    pub fn lin(&self, k: &str, bias: bool, n: usize, k_in: usize) -> Result<Linear, Error> {
        let wk = format!("{k}.weight");
        let b = if bias { Some(self.vec(&format!("{k}.bias"), &[n])?) } else { None };
        let b = b.as_deref();
        let taken = self.owned.borrow_mut().remove(&wk);
        let packed = match taken {
            Some(Tensor::Packed { w, shape }) => Some((w, shape)),
            Some(raw) => {
                self.owned.borrow_mut().insert(wk.clone(), raw);
                None
            }
            None => None,
        };
        if let Some((w, shape)) = packed {
            if shape != [n, k_in] {
                return Err(Error::Format(format!("bundle: {wk} has shape {shape:?}, expected [{n}, {k_in}]")));
            }
            let scale = if matches!(w, Weights::I8 { .. }) { Some(self.vec(&format!("{wk}.scale"), &[n])?) } else { None };
            return Ok(Linear::from_packed(w, scale.as_deref(), b, n, k_in));
        }
        let is_i8 = self.with_peek(&wk, |v| Ok(v.descr == "|i1"))?;
        let scale = if is_i8 { Some(self.vec(&format!("{wk}.scale"), &[n])?) } else { None };
        let opts = self.opts;
        self.with(&wk, |w| {
            if w.shape != [n, k_in] {
                return Err(Error::Format(format!("bundle: {wk} has shape {:?}, expected [{n}, {k_in}]", w.shape)));
            }
            Ok(match w.descr.as_str() {
                "<f2" if !opts.f16_to_f32 => Linear::from_f16(&w.f16_bits()?, b, n, k_in),
                "|i1" => Linear::from_i8(w.i8s()?, scale.as_deref().unwrap(), b, n, k_in),
                _ => Linear::from_f32(&w.to_f32()?, b, n, k_in),
            })
        })
    }
    /// Look at an array without consuming it.
    fn with_peek<R>(&self, k: &str, f: impl FnOnce(&View) -> Result<R, Error>) -> Result<R, Error> {
        if let Some(v) = self.borrowed.get(k) {
            return f(v);
        }
        let o = self.owned.borrow();
        match o.get(k) {
            Some(Tensor::Raw(a)) => f(&a.view()),
            Some(Tensor::Packed { .. }) => Err(Error::Format(format!("bundle: {k} was packed"))),
            None => Err(Error::Format(format!("bundle: missing array {k}"))),
        }
    }
}

/// Builds a bundle's arrays from a stream of chunks (a download), checking its SHA-256 on the way.
pub struct StreamLoader {
    reader: StreamReader,
    sha: Sha256,
    pub arrays: HashMap<String, Tensor>,
    pub meta: Option<String>,
    matrices: HashSet<String>,
    opts: LoadOptions,
}

impl StreamLoader {
    pub fn new(opts: LoadOptions) -> StreamLoader {
        StreamLoader { reader: StreamReader::new(), sha: Sha256::new(), arrays: HashMap::new(), meta: None,
                       matrices: HashSet::new(), opts }
    }
    pub fn bytes_in(&self) -> u64 {
        self.reader.bytes_in
    }
    pub fn sha256_hex(&self) -> String {
        self.sha.hex()
    }
    pub fn push(&mut self, chunk: &[u8]) -> Result<(), Error> {
        self.sha.update(chunk);
        for (name, a) in self.reader.push(chunk)? {
            if name == "meta" {
                let s = a.view().string()?;
                if let Ok(j) = Json::parse(&s) {
                    if let Some(list) = j.get("matrices").and_then(|v| v.arr()) {
                        self.matrices = list.iter().filter_map(|v| v.str().map(|s| format!("{s}"))).collect();
                    }
                }
                self.meta = Some(s);
                continue;
            }
            let packed = if self.matrices.contains(&name) { pack_view(&a.view(), self.opts) } else { None };
            let t = match packed {
                Some(w) => Tensor::Packed { w, shape: [a.shape[0], a.shape[1]] },
                None => Tensor::Raw(a),
            };
            self.arrays.insert(name, t);
        }
        Ok(())
    }
    pub fn complete(&self) -> bool {
        self.reader.done()
    }
}
