//! WebAssembly bindings (wasm-bindgen) of eegfm-rt for the browser.
//!
//! ```js
//! const enc = new Encoder(bundleBytes);            // Uint8Array of the .npz bundle (V1 or V2: meta "arch")
//! // or streamed: const ld = new Loader(); ld.push(chunk)...; ld.sha256(); const enc = ld.finish();
//! enc.arch; enc.d_model; enc.depth; enc.n_params; enc.format;   // "hnet" | "v2", 768 / 1280, ..., "f32" | "f16" | "i8"
//! enc.channel_names();                              // string[]: the channel vocabulary (ids are indices)
//! const out = enc.embed(x, ch, T);                  // x Float32Array C*T (preprocessed), ch Int32Array C
//! // out: Float32Array (C + 1) * 768, per-channel rows then the pooled row
//! enc.memory_bytes(); enc.free();
//! const y = preprocess(rawMicrovolts, C, T, sfreq, 60);  // Float32Array C*T' at 200 Hz (notch 50 / 60 Hz)
//! ```

use eegfm_rt::load::StreamLoader;
use eegfm_rt::{LoadOptions, Model};
use wasm_bindgen::prelude::*;

#[cfg(target_feature = "atomics")]
#[wasm_bindgen(module = "/js/pool.js")]
extern "C" {
    #[wasm_bindgen(js_name = startWorkers)]
    fn start_workers(module: JsValue, memory: JsValue, n: usize) -> JsValue;
}

/// Multi-threaded build only: start `n` pool threads (workers sharing this module's memory); returns a Promise that
/// resolves when they are running. The calling thread works too, so n = cores - 1 uses every core. Call once,
/// after init. In single-threaded builds this resolves at once and does nothing.
#[wasm_bindgen(js_name = initThreadPool)]
pub fn init_thread_pool(n: usize) -> JsValue {
    #[cfg(target_feature = "atomics")]
    {
        start_workers(wasm_bindgen::module(), wasm_bindgen::memory(), n)
    }
    #[cfg(not(target_feature = "atomics"))]
    {
        let _ = n;
        JsValue::UNDEFINED
    }
}

/// Body of a pool worker (called by pool.js; never returns).
#[cfg(target_feature = "atomics")]
#[wasm_bindgen]
pub fn worker_main() {
    eegfm_rt::par::worker_main()
}

/// Use at most n threads (pool + caller) per window from now on (n >= 1; more than started has no effect).
#[wasm_bindgen]
pub fn set_threads(n: usize) {
    #[cfg(target_feature = "atomics")]
    eegfm_rt::par::set_threads(n);
    #[cfg(not(target_feature = "atomics"))]
    let _ = n;
}

/// Threads that work on a window (pool threads + the calling thread).
#[wasm_bindgen]
pub fn thread_count() -> usize {
    eegfm_rt::par::threads()
}

/// True when this build is the multi-threaded one (shared memory, atomics).
#[wasm_bindgen]
pub fn threaded() -> bool {
    cfg!(target_feature = "atomics")
}

/// Integer path for int8 matrices (int16 activations, i32x4.dot_i16x8_s): on by default in SIMD builds. Off
/// converts int8 panels to float32 as for the other formats.
#[wasm_bindgen]
pub fn set_int8_path(on: bool) {
    eegfm_rt::qgemm::set_enabled(on);
}

/// int8 matrices through the 7-bit-activation int8 dot product (relaxed-SIMD builds: i32x4.relaxed_dot_i8x16_i7x16;
/// a scalar emulation elsewhere). Faster where the CPU has an int8 dot instruction; coarser activations.
#[wasm_bindgen]
pub fn set_dot7(on: bool) {
    eegfm_rt::qgemm::set_dot7(on);
}

/// Which matrices take the 7-bit path (bits: 1 qkv, 2 attention proj, 4 MLP up, 8 MLP down, 16 other).
#[wasm_bindgen]
pub fn set_dot7_roles(mask: u8) {
    eegfm_rt::qgemm::set_dot7_roles(mask);
}

#[wasm_bindgen]
pub fn dot7() -> bool {
    eegfm_rt::qgemm::dot7()
}

#[wasm_bindgen]
pub fn int8_path() -> bool {
    eegfm_rt::qgemm::int16_enabled()
}

/// Rows per register tile of the f32 multiply (2 to 6; 0 = default).
#[wasm_bindgen]
pub fn set_tile_rows(r: usize) {
    eegfm_rt::kernels::set_tile_rows(r);
}

/// Run `reps` matrix multiplies of m x k by k x n (to time from JavaScript and pick the fastest kernel for this
/// device). mode 0: float32 weights with r-row register tiles; 1: int8 weights through the float kernel; 2: int8
/// weights through the int16 dot path; 3: int8 through the 7-bit dot path. Restores the int8 path switches it
/// changed; leaves the tile rows at r. Returns a checksum so the work is not optimised away.
#[wasm_bindgen]
pub fn bench_gemm(r: usize, m: usize, k: usize, n: usize, reps: usize, mode: Option<u8>) -> f64 {
    let mode = mode.unwrap_or(0);
    let w: Vec<f32> = (0..n * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 500.0).collect();
    let lin = if mode == 0 {
        eegfm_rt::kernels::Linear::from_f32(&w, None, n, k)
    } else {
        let q: Vec<i8> = (0..n * k).map(|i| ((i * 37 % 101) as i32 - 50) as i8).collect();
        eegfm_rt::kernels::Linear::from_i8(&q, &vec![0.01; n], None, n, k)
    };
    let x: Vec<f32> = (0..m * k).map(|i| ((i * 13 % 29) as f32 - 14.0) / 70.0).collect();
    let mut y = vec![0f32; m * n];
    let mut tmp = Vec::new();
    let (int0, dot0) = (eegfm_rt::qgemm::int16_enabled(), eegfm_rt::qgemm::dot7());
    eegfm_rt::qgemm::set_enabled(mode == 2);
    eegfm_rt::qgemm::set_dot7(mode == 3);
    eegfm_rt::kernels::set_tile_rows(r);
    for _ in 0..reps {
        lin.forward(&x, k, m, &mut y, n, false, &mut tmp);
    }
    eegfm_rt::qgemm::set_enabled(int0);
    eegfm_rt::qgemm::set_dot7(dot0);
    y.iter().map(|&v| v as f64).sum()
}

/// True when this build uses relaxed SIMD (fused multiply-add).
#[wasm_bindgen]
pub fn relaxed() -> bool {
    cfg!(target_feature = "relaxed-simd")
}

/// True when this build uses WebAssembly SIMD.
#[wasm_bindgen]
pub fn simd() -> bool {
    cfg!(target_feature = "simd128")
}

/// Size of this module's linear memory in bytes (it only grows; the peak of the session).
#[wasm_bindgen]
pub fn wasm_memory_bytes() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        (core::arch::wasm32::memory_size(0) * 65536) as f64
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        0.0
    }
}

/// The reference conditioning (see eegfm_rt::preprocess): raw [C * T] row-major in microvolts at `sfreq` ->
/// [C * T'] at 200 Hz in units of 100 uV, clipped to +-20 (T' = length / C). `notch`: mains frequency, default 60
/// (50 in Europe; 0 = none).
#[wasm_bindgen]
pub fn preprocess(raw: &[f32], c: usize, t: usize, sfreq: f64, notch: Option<f64>) -> Result<Vec<f32>, JsError> {
    eegfm_rt::preprocess::condition(raw, c, t, sfreq, notch.unwrap_or(60.0))
        .map(|(v, _)| v)
        .map_err(|e| JsError::new(&e.to_string()))
}

#[wasm_bindgen]
pub struct Encoder {
    m: Model,
}

fn js(e: eegfm_rt::Error) -> JsError {
    JsError::new(&e.to_string())
}

/// Streamed bundle load: push the download's chunks as they arrive (each member is converted and its bytes freed
/// as soon as it is complete, so wasm memory holds about the packed weights, never archive + weights), check
/// `sha256()` against the expected digest, then `finish()` returns the Encoder.
#[wasm_bindgen]
pub struct Loader {
    s: StreamLoader,
    opts: LoadOptions,
}

#[wasm_bindgen]
impl Loader {
    #[wasm_bindgen(constructor)]
    pub fn new(f16_to_f32: Option<bool>) -> Loader {
        let opts = LoadOptions { f16_to_f32: f16_to_f32.unwrap_or(false) };
        Loader { s: StreamLoader::new(opts), opts }
    }
    pub fn push(&mut self, chunk: &[u8]) -> Result<(), JsError> {
        self.s.push(chunk).map_err(js)
    }
    /// Bytes pushed so far.
    pub fn bytes(&self) -> f64 {
        self.s.bytes_in() as f64
    }
    /// SHA-256 (hex) of everything pushed so far.
    pub fn sha256(&self) -> String {
        self.s.sha256_hex()
    }
    /// Build the encoder (consumes the loader).
    pub fn finish(self) -> Result<Encoder, JsError> {
        Ok(Encoder { m: Model::from_stream(self.s, self.opts).map_err(js)? })
    }
}

#[wasm_bindgen]
impl Encoder {
    /// Load a whole bundle (.npz from the exporter) of either architecture. float16 matrices stay float16.
    #[wasm_bindgen(constructor)]
    pub fn new(bundle: &[u8]) -> Result<Encoder, JsError> {
        Encoder::with_options(bundle, false)
    }
    /// As the constructor; f16_to_f32 converts float16 matrices to float32 at load (more memory, the f32 kernels).
    pub fn with_options(bundle: &[u8], f16_to_f32: bool) -> Result<Encoder, JsError> {
        Ok(Encoder { m: Model::from_npz(bundle, LoadOptions { f16_to_f32 }).map_err(js)? })
    }
    /// "hnet" (V1) or "v2".
    #[wasm_bindgen(getter)]
    pub fn arch(&self) -> String {
        self.m.arch().into()
    }
    #[wasm_bindgen(getter)]
    pub fn d_model(&self) -> usize {
        self.m.d_model()
    }
    #[wasm_bindgen(getter)]
    pub fn depth(&self) -> usize {
        self.m.depth()
    }
    #[wasm_bindgen(getter)]
    pub fn n_params(&self) -> usize {
        self.m.n_params()
    }
    #[wasm_bindgen(getter)]
    pub fn format(&self) -> String {
        self.m.format().into()
    }
    pub fn channel_names(&self) -> Vec<String> {
        self.m.vocab().to_vec()
    }
    pub fn meta_json(&self) -> String {
        self.m.meta_json().into()
    }
    /// Embeddings of one window: x [C * T] row-major, ch [C] channel ids -> [(C + 1) * d_model].
    pub fn embed(&mut self, x: &[f32], ch: &[i32], t: usize) -> Result<Vec<f32>, JsError> {
        if ch.iter().any(|&v| v < 0) {
            return Err(JsError::new("negative channel id"));
        }
        let ch: Vec<u32> = ch.iter().map(|&v| v as u32).collect();
        let mut out = vec![0f32; (ch.len() + 1) * self.m.d_model()];
        self.m.embed(x, &ch, t, &mut out).map_err(js)?;
        Ok(out)
    }
    /// V2 only: embeddings with explicit electrode coordinates [C * 6] instead of channel ids.
    pub fn embed_coords(&mut self, x: &[f32], coords: &[f32], t: usize) -> Result<Vec<f32>, JsError> {
        let mut out = vec![0f32; (coords.len() / 6 + 1) * self.m.d_model()];
        self.m.embed_coords(x, coords, t, &mut out).map_err(js)?;
        Ok(out)
    }
    /// Floating-point operations of one window of C x T.
    pub fn flops(&self, c: usize, t: usize) -> f64 {
        self.m.flops(c, t)
    }
    /// Bytes of the packed weights plus the working buffers of the last window shape.
    pub fn memory_bytes(&self) -> f64 {
        (self.m.weight_bytes() + self.m.work_bytes()) as f64
    }
    pub fn weight_bytes(&self) -> f64 {
        self.m.weight_bytes() as f64
    }
    pub fn work_bytes(&self) -> f64 {
        self.m.work_bytes() as f64
    }
}
