//! On-device runtime for the EEG foundation-model encoders. V1: `EEGHNet.embed` with fixed chunks (per-channel conv
//! encoder over 20-ms frames, chunks of 16 frames mean-pooled, a pre-norm RoPE Transformer over all chunks of all
//! channels of a window), from an `.npz` bundle written by the exporter (float32, float16 or
//! int8 matrices).
//!
//! ```no_run
//! let bytes = std::fs::read("bundle.npz").unwrap();
//! let enc = eegfm_rt::Encoder::from_npz(&bytes, eegfm_rt::LoadOptions::default()).unwrap();
//! let mut work = eegfm_rt::Work::default();
//! let (c, t) = (19, 2000);
//! let x = vec![0f32; c * t];               // preprocessed: 200 Hz, units of 100 uV
//! let ch: Vec<u32> = (1..=19).collect();    // channel ids (indices into enc.meta.vocab)
//! let mut out = vec![0f32; (c + 1) * enc.meta.d_main];
//! enc.embed(&x, &ch, t, &mut work, &mut out).unwrap(); // per_channel rows, then pooled
//! ```

// the multi-threaded wasm build (nightly) uses memory.atomic.wait32 / notify, still unstable intrinsics
#![cfg_attr(all(target_arch = "wasm32", target_feature = "atomics"), feature(stdarch_wasm_atomic_wait))]

pub mod f16;
pub mod json;
pub mod kernels;
pub mod load;
pub mod model;
pub mod model_flow;
pub mod model_v2;
pub mod npz;
pub mod par;
pub mod preprocess;
pub mod qgemm;
#[cfg(not(target_arch = "wasm32"))]
pub mod qgemm_opt;
pub mod scratch;
pub mod sha256;

pub use model::{Encoder, LoadOptions, Meta, Trace, Work};
pub use model_flow::{EncoderFlow, MetaFlow, TraceFlow, WorkFlow};
pub use model_v2::{EncoderV2, MetaV2, TraceV2, WorkV2};

use load::{Store, StreamLoader};

/// An encoder of any architecture (bundle meta "arch": "hnet" / absent = V1, "v2" = V2, "peeg_flow" = pEEG-Flow)
/// with its working buffers: what the WebAssembly bindings use, so they need not know which one a bundle holds.
pub enum Model {
    V1(Box<Encoder>, Work),
    V2(Box<EncoderV2>, WorkV2),
    Flow(Box<EncoderFlow>, WorkFlow),
}

fn arch_of(meta: &str) -> String {
    json::Json::parse(meta)
        .ok()
        .and_then(|j| j.get("arch").and_then(|v| v.str()).map(|s| s.to_string()))
        .unwrap_or_else(|| "hnet".into())
}

impl Model {
    fn from_store(l: &Store, meta: &str) -> Result<Model, Error> {
        match arch_of(meta).as_str() {
            "peeg_flow" => Ok(Model::Flow(Box::new(EncoderFlow::from_store(l, meta)?), WorkFlow::default())),
            "v2" => Ok(Model::V2(Box::new(EncoderV2::from_store(l, meta)?), WorkV2::default())),
            "hnet" => Ok(Model::V1(Box::new(Encoder::from_store(l, meta)?), Work::default())),
            a => Err(Error::Format(format!("unsupported arch {a}"))),
        }
    }
    /// Load a whole bundle held in memory (`bytes` can be dropped afterwards).
    pub fn from_npz(bytes: &[u8], opts: LoadOptions) -> Result<Model, Error> {
        let l = Store::from_bytes(bytes, opts)?;
        let meta = l.string("meta")?;
        Model::from_store(&l, &meta)
    }
    /// Finish a streamed load (every member received).
    pub fn from_stream(s: StreamLoader, opts: LoadOptions) -> Result<Model, Error> {
        if !s.complete() {
            return Err(Error::Format("bundle stream ended early (truncated download?)".into()));
        }
        let meta = s.meta.clone();
        let mut arrays = s.arrays;
        let meta = match meta {
            Some(m) => m,
            None => return Err(Error::Format("bundle: no meta".into())),
        };
        arrays.shrink_to_fit();
        let l = Store::from_owned(arrays, opts);
        Model::from_store(&l, &meta)
    }
    pub fn arch(&self) -> &'static str {
        match self {
            Model::V1(..) => "hnet",
            Model::V2(..) => "v2",
            Model::Flow(..) => "peeg_flow",
        }
    }
    pub fn d_model(&self) -> usize {
        match self {
            Model::V1(e, _) => e.meta.d_main,
            Model::V2(e, _) => e.meta.d_main,
            Model::Flow(e, _) => e.meta.d_main,
        }
    }
    pub fn depth(&self) -> usize {
        match self {
            Model::V1(e, _) => e.meta.main_depth,
            Model::V2(e, _) => e.meta.main_depth,
            Model::Flow(e, _) => e.meta.main_depth,
        }
    }
    pub fn n_params(&self) -> usize {
        match self {
            Model::V1(e, _) => e.meta.n_params,
            Model::V2(e, _) => e.meta.n_params,
            Model::Flow(e, _) => e.meta.n_params,
        }
    }
    pub fn format(&self) -> &str {
        match self {
            Model::V1(e, _) => &e.meta.format,
            Model::V2(e, _) => &e.meta.format,
            Model::Flow(e, _) => &e.meta.format,
        }
    }
    pub fn vocab(&self) -> &[String] {
        match self {
            Model::V1(e, _) => &e.meta.vocab,
            Model::V2(e, _) => &e.meta.vocab,
            Model::Flow(e, _) => &e.meta.vocab,
        }
    }
    pub fn meta_json(&self) -> &str {
        match self {
            Model::V1(e, _) => &e.meta.json,
            Model::V2(e, _) => &e.meta.json,
            Model::Flow(e, _) => &e.meta.json,
        }
    }
    /// x [C * T] (preprocessed), channel ids [C] -> out [(C + 1) * D] (per-channel rows, then pooled).
    pub fn embed(&mut self, x: &[f32], ch: &[u32], t: usize, out: &mut [f32]) -> Result<(), Error> {
        match self {
            Model::V1(e, w) => e.embed(x, ch, t, w, out),
            Model::V2(e, w) => e.embed(x, ch, t, w, out),
            Model::Flow(e, w) => e.embed(x, ch, t, w, out),
        }
    }
    /// V2 and pEEG-Flow: explicit electrode coordinates [C * 6] instead of channel ids.
    pub fn embed_coords(&mut self, x: &[f32], coords: &[f32], t: usize, out: &mut [f32]) -> Result<(), Error> {
        match self {
            Model::V1(..) => Err(Error::Input("this encoder (V1) reads channel ids, not coordinates".into())),
            Model::V2(e, w) => e.embed_coords(x, coords, t, w, out),
            Model::Flow(e, w) => e.embed_coords(x, coords, t, w, out),
        }
    }
    pub fn flops(&self, c: usize, t: usize) -> f64 {
        match self {
            Model::V1(e, _) => e.flops(c, t),
            Model::V2(e, _) => e.flops(c, t),
            Model::Flow(e, _) => e.flops(c, t),
        }
    }
    pub fn weight_bytes(&self) -> usize {
        match self {
            Model::V1(e, _) => e.weight_bytes(),
            Model::V2(e, _) => e.weight_bytes(),
            Model::Flow(e, _) => e.weight_bytes(),
        }
    }
    pub fn work_bytes(&self) -> usize {
        match self {
            Model::V1(_, w) => w.bytes(),
            Model::V2(_, w) => w.bytes(),
            Model::Flow(_, w) => w.bytes(),
        }
    }
}

#[derive(Debug)]
pub enum Error {
    Format(String),
    Input(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Format(s) => write!(f, "format: {s}"),
            Error::Input(s) => write!(f, "input: {s}"),
        }
    }
}

impl std::error::Error for Error {}
