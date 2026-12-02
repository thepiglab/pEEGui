//! `EEGV2.embed(x, ch)["pooled"]` (the reference PyTorch model) with the multi-scale tri-input stem, float32, as
//! PyTorch computes it on CPU:
//!
//! 1. input scaling: clamp(x, +-input_clip) (tri / dual input; single input: s asinh(x / s) when input_compress = s
//!    > 0, else the clamp); T < P zero-padded to P; S_m = T / P macro patches of P samples (trailing samples
//!    dropped);
//! 2. `MultiScalePatchStemV2`, per macro patch: coarse branch = LayerNorm(Hann rFFT features of the P samples)
//!    -> Linear, GELU, Linear, + slow_proj([mean, mean, std, std] of the two halves); fine branch, per half patch
//!    (P / 2 samples): [x, k asinh(x / k), clamp((x - mean) / (std + 0.05), +-6)] (tri input) -> Conv1d(k 9, s 2,
//!    p 4), GroupNorm(8), GELU, Conv1d(k 5, s 2, p 2), GroupNorm(8), GELU -> [adaptive avg pool 4 | adaptive max
//!    pool 4] -> time_proj; and LayerNorm(Hann rFFT features of the half) -> Linear, GELU, Linear; the two fused by
//!    fine_fuse + GELU; then fuse([fine | coarse]) + RMSNorm -> 2 tokens per macro patch (channel-major order);
//!    Hann rFFT features = [log1p(|X| 100), Re X / (|X| + 1e-6), Im X / (|X| + 1e-6)] over the first n_bins bins
//!    (a direct DFT in f64 here; torch uses pocketfft in f32);
//! 3. + ElectrodePE6D(coords): from channel ids the table pe_table[ch] (computed by torch at export), or from
//!    explicit [C, 6] coordinates the PE MLP itself (Fourier features -> Linear, GELU, Linear; all-zero -> unk);
//! 4. pre-norm Transformer blocks (RMSNorm, qkv, per-head RMSNorm of q and k, RoPE at token-centre times
//!    (s + 0.5) t_scale in 50-ms units, softmax attention, proj, residual; RMSNorm, SwiGLU MLP, residual);
//!    attn_pattern alt_full: even layers (0, 2, ...) attend only within the token's channel, odd layers over all
//!    tokens; final RMSNorm;
//! 5. per channel the mean over its tokens; pooled = mean over channels.

use crate::json::Json;
use crate::kernels::{self, Linear, NR, QB};
use crate::load::Store;
use crate::par::{self, SyncPtr};
use crate::scratch::{self, grow, Scratch};
use crate::Error;

#[derive(Clone, Debug)]
pub struct MetaV2 {
    pub json: String,
    pub format: String,
    pub patch: usize,
    pub sub: usize,
    pub in_ch: usize,
    pub tri: bool,
    pub dual: bool,
    pub knee: f32,
    pub asinh_input: bool,
    pub clip: f32,
    pub compress: f32,
    pub d_main: usize,
    pub main_depth: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    pub d_stem: usize,
    pub half: usize,
    pub n_bins: usize,
    pub n_bins_fine: usize,
    pub conv1: (usize, usize, usize),
    pub conv2: (usize, usize, usize),
    pub gn_groups: usize,
    pub gn_eps: f32,
    pub ln_eps: f32,
    pub pool_bins: usize,
    pub amp_scale: f32,
    pub phase_eps: f32,
    pub znorm_eps: f32,
    pub znorm_clip: f32,
    pub alt_full: bool,
    pub t_scale: f32,
    pub t_offset: f32,
    pub pe_freqs: usize,
    pub pe_hidden: usize,
    pub norm_eps: f32,
    pub vocab: Vec<String>,
    pub n_params: usize,
    pub n_params_ckpt: usize,
}

fn num(j: &Json, k: &str) -> Result<f64, Error> {
    j.get(k).and_then(|v| v.num()).ok_or_else(|| Error::Format(format!("meta: missing number {k}")))
}

fn conv(j: &Json, k: &str) -> Result<(usize, usize, usize), Error> {
    let c = j.get(k).ok_or_else(|| Error::Format(format!("meta: missing {k}")))?;
    Ok((num(c, "kernel")? as usize, num(c, "stride")? as usize, num(c, "padding")? as usize))
}

impl MetaV2 {
    pub fn parse(s: &str) -> Result<MetaV2, Error> {
        let j = Json::parse(s)?;
        if j.get("format").and_then(|v| v.str()) != Some("eegfm-embed") || j.get("arch").and_then(|v| v.str()) != Some("v2") {
            return Err(Error::Format("not an eegfm-embed v2 bundle".into()));
        }
        if num(&j, "tokens_per_patch")? as usize != 2 {
            return Err(Error::Format("only the multi-scale stem (2 tokens per patch) is implemented".into()));
        }
        let u = |k: &str| num(&j, k).map(|v| v as usize);
        let f = |k: &str| num(&j, k).map(|v| v as f32);
        let b = |k: &str| num(&j, k).map(|v| v != 0.0);
        let vocab = j
            .get("channel_vocab")
            .and_then(|v| v.arr())
            .ok_or_else(|| Error::Format("meta: channel_vocab".into()))?
            .iter()
            .map(|v| v.str().unwrap_or("").to_string())
            .collect();
        let pattern = j.get("attn_pattern").and_then(|v| v.str()).unwrap_or("full");
        if pattern != "full" && pattern != "alt_full" {
            return Err(Error::Format(format!("attn_pattern {pattern} not implemented")));
        }
        Ok(MetaV2 {
            json: s.to_string(),
            format: j.get("weights").and_then(|v| v.str()).unwrap_or("f32").to_string(),
            patch: u("patch_samples")?,
            sub: u("sub_samples")?,
            in_ch: u("stem_in_ch")?,
            tri: b("tri_input")?,
            dual: b("dual_input")?,
            knee: f("compress_knee")?,
            asinh_input: j.get("input_scale_mode").and_then(|v| v.str()) == Some("asinh"),
            clip: f("input_clip")?,
            compress: f("input_compress")?,
            d_main: u("d_main")?,
            main_depth: u("main_depth")?,
            n_heads: u("n_heads")?,
            head_dim: u("head_dim")?,
            mlp_hidden: u("mlp_hidden")?,
            d_stem: u("d_stem")?,
            half: u("stem_half")?,
            n_bins: u("n_bins")?,
            n_bins_fine: u("n_bins_fine")?,
            conv1: conv(&j, "conv1")?,
            conv2: conv(&j, "conv2")?,
            gn_groups: u("gn_groups")?,
            gn_eps: f("gn_eps")?,
            ln_eps: f("ln_eps")?,
            pool_bins: u("pool_bins")?,
            amp_scale: f("fft_amp_scale")?,
            phase_eps: f("phase_eps")?,
            znorm_eps: f("znorm_eps")?,
            znorm_clip: f("znorm_clip")?,
            alt_full: pattern == "alt_full",
            t_scale: f("t_scale")?,
            t_offset: f("t_offset")?,
            pe_freqs: u("pe_freqs")?,
            pe_hidden: u("pe_hidden")?,
            norm_eps: f("norm_eps")?,
            vocab,
            n_params: u("n_params_embed")?,
            n_params_ckpt: u("n_params_ckpt")?,
        })
    }

    fn l1(&self) -> usize {
        (self.sub + 2 * self.conv1.2 - self.conv1.0) / self.conv1.1 + 1
    }
    fn l2(&self) -> usize {
        (self.l1() + 2 * self.conv2.2 - self.conv2.0) / self.conv2.1 + 1
    }
    /// Macro patches and tokens per channel for T samples.
    pub fn patches(&self, t: usize) -> (usize, usize) {
        let sm = (t.max(self.patch)) / self.patch;
        (sm, 2 * sm)
    }
}

struct Block {
    n1: Vec<f32>,
    n2: Vec<f32>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    qkv: Linear,
    proj: Linear,
    up: Linear,
    down: Linear,
}

/// Hann-windowed DFT of one length (window from the bundle, twiddles in f64).
struct Dft {
    n: usize,
    bins: usize,
    w: Vec<f32>,
    cos: Vec<f64>,
    sin: Vec<f64>,
}

impl Dft {
    fn new(w: Vec<f32>, bins: usize) -> Dft {
        let n = w.len();
        let mut cos = vec![0f64; n];
        let mut sin = vec![0f64; n];
        for i in 0..n {
            let a = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
            cos[i] = a.cos();
            sin[i] = a.sin();
        }
        Dft { n, bins, w, cos, sin }
    }
    /// patch_fft_features: out [3 bins] = [log1p(|X| amp), Re / (|X| + eps), Im / (|X| + eps)].
    fn features(&self, x: &[f32], xw: &mut [f64], out: &mut [f32], amp_scale: f32, eps: f32) {
        let (n, nb) = (self.n, self.bins);
        for i in 0..n {
            xw[i] = (x[i] * self.w[i]) as f64;
        }
        for k in 0..nb {
            let (mut re, mut im) = (0f64, 0f64);
            let mut idx = 0usize;
            for i in 0..n {
                re += xw[i] * self.cos[idx];
                im -= xw[i] * self.sin[idx];
                idx += k;
                if idx >= n {
                    idx -= n;
                }
            }
            let (re, im) = (re as f32, im as f32);
            let amp = (re as f64).hypot(im as f64) as f32;
            out[k] = ((amp * amp_scale) as f64).ln_1p() as f32;
            let den = amp + eps;
            out[nb + k] = re / den;
            out[2 * nb + k] = im / den;
        }
    }
}

/// The V2 encoder, weights packed for the kernels.
pub struct EncoderV2 {
    pub meta: MetaV2,
    // stem, coarse
    coarse_ln: (Vec<f32>, Vec<f32>),
    coarse_fc1: Linear,
    coarse_fc2: Linear,
    slow_proj: Linear,
    dft: Dft,
    // stem, fine
    conv1: Linear,
    gn1: (Vec<f32>, Vec<f32>),
    conv2: Linear,
    gn2: (Vec<f32>, Vec<f32>),
    time_proj: Linear,
    fine_ln: (Vec<f32>, Vec<f32>),
    fine_fc1: Linear,
    fine_fc2: Linear,
    dft_fine: Dft,
    fine_fuse: Linear,
    fuse: Linear,
    fuse_norm: Vec<f32>,
    // channel PE
    pe_table: Vec<f32>,
    pe_fc1: Linear,
    pe_fc2: Linear,
    pe_unk: Vec<f32>,
    pe_freqs: Vec<f32>,
    pub coord_table: Vec<f32>,
    // main
    rope_inv: Vec<f32>,
    blocks: Vec<Block>,
    norm: Vec<f32>,
}

/// Intermediates of one window (to localise differences against the Python fixture).
#[derive(Default, Debug)]
pub struct TraceV2 {
    /// stem tokens [C*S, D]
    pub stem: Vec<f32>,
    /// main Transformer input (stem + PE) [C*S, D]
    pub tok: Vec<f32>,
    /// after blocks 0 and 1 [C*S, D]
    pub blk0: Vec<f32>,
    pub blk1: Vec<f32>,
    /// after the final norm [C*S, D]
    pub z: Vec<f32>,
}

const MLP_ROWS: usize = 384;

/// Native profiling of one window's phases (stem, norms + q/k, attention, matrix multiplies): set_profile(true),
/// run a window, take_profile() -> [(phase, seconds)]. Off by default (no cost).
static PROFILE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    static PROF: std::cell::RefCell<Vec<(&'static str, f64)>> = const { std::cell::RefCell::new(Vec::new()) };
}
pub fn set_profile(on: bool) {
    PROFILE.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub fn take_profile() -> Vec<(&'static str, f64)> {
    PROF.with(|p| std::mem::take(&mut *p.borrow_mut()))
}
#[cfg(not(target_arch = "wasm32"))]
struct Clock(Option<std::time::Instant>);
#[cfg(not(target_arch = "wasm32"))]
impl Clock {
    fn new() -> Clock {
        Clock(PROFILE.load(std::sync::atomic::Ordering::Relaxed).then(std::time::Instant::now))
    }
    fn lap(&mut self, name: &'static str) {
        if let Some(t) = self.0 {
            let now = std::time::Instant::now();
            let dt = (now - t).as_secs_f64();
            PROF.with(|p| {
                let mut p = p.borrow_mut();
                match p.iter_mut().find(|(n, _)| *n == name) {
                    Some(e) => e.1 += dt,
                    None => p.push((name, dt)),
                }
            });
            self.0 = Some(now);
        }
    }
}
#[cfg(target_arch = "wasm32")]
struct Clock;
#[cfg(target_arch = "wasm32")]
impl Clock {
    fn new() -> Clock {
        Clock
    }
    fn lap(&mut self, _: &'static str) {}
}

/// Working buffers for one (C, T) shape, reused while the shape stays.
#[derive(Default)]
pub struct WorkV2 {
    shape: (usize, usize),
    x: Vec<f32>,
    hn: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    mlp: Vec<f32>,
    gated: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    tmp: Vec<f32>,
    pe: Vec<f32>,
    xs: Vec<f32>,
}

impl WorkV2 {
    pub fn bytes(&self) -> usize {
        4 * [&self.x, &self.hn, &self.qkv, &self.att, &self.mlp, &self.gated, &self.cos, &self.sin, &self.tmp,
             &self.pe, &self.xs]
            .iter()
            .map(|v| v.capacity())
            .sum::<usize>()
            + crate::scratch::with(|s| s.bytes())
    }
    fn ensure(&mut self, m: &MetaV2, c: usize, t: usize) {
        if self.shape == (c, t) {
            return;
        }
        self.shape = (c, t);
        let (sm, s) = m.patches(t);
        let n = c * s;
        let (dm, hm, hd) = (m.d_main, m.mlp_hidden, m.head_dim);
        let rs = |v: &mut Vec<f32>, len: usize| {
            v.clear();
            v.resize(len, 0.0);
        };
        rs(&mut self.x, n * dm);
        rs(&mut self.hn, n * dm);
        rs(&mut self.qkv, n * 3 * dm);
        rs(&mut self.att, n * dm);
        let mr = n.min(MLP_ROWS);
        rs(&mut self.mlp, mr * 2 * hm);
        rs(&mut self.gated, mr * hm);
        rs(&mut self.cos, s * hd / 2);
        rs(&mut self.sin, s * hd / 2);
        rs(&mut self.tmp, kernels::KC * NR);
        rs(&mut self.pe, c * dm);
        rs(&mut self.xs, c * sm * m.patch);
    }
}

fn par_ranges(total: usize, step: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    let pieces = total.div_ceil(step.max(1));
    par::par_for(pieces, &|i| f(i * step, ((i + 1) * step).min(total)));
}

fn row_step(rows: usize) -> usize {
    rows.div_ceil(4 * par::threads()).max(16)
}

/// Buffer i of the thread's V2 scratch, at least len long.
fn buf(v: &mut Vec<Vec<f32>>, i: usize, len: usize) -> &mut [f32] {
    while v.len() <= i {
        v.push(Vec::new());
    }
    grow(&mut v[i], len);
    &mut v[i][..len]
}

/// LayerNorm of every row of width d (biased variance, statistics in f64).
fn layer_norm(x: &mut [f32], d: usize, w: &[f32], b: &[f32], eps: f32) {
    for row in x.chunks_exact_mut(d) {
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
        let var = row.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / d as f64;
        let mean = mean as f32;
        let r = (1.0 / (var + eps as f64).sqrt()) as f32;
        for c in 0..d {
            row[c] = (row[c] - mean) * r * w[c] + b[c];
        }
    }
}

/// GroupNorm over one sample laid out [L, ch] (position-major): groups of ch / g channels x L positions.
fn group_norm(x: &mut [f32], l: usize, ch: usize, g: usize, w: &[f32], b: &[f32], eps: f32) {
    let cg = ch / g;
    for gi in 0..g {
        let (c0, c1) = (gi * cg, (gi + 1) * cg);
        let mut s = 0f64;
        for p in 0..l {
            for c in c0..c1 {
                s += x[p * ch + c] as f64;
            }
        }
        let cnt = (l * cg) as f64;
        let mean = s / cnt;
        let mut v = 0f64;
        for p in 0..l {
            for c in c0..c1 {
                let d = x[p * ch + c] as f64 - mean;
                v += d * d;
            }
        }
        let r = (1.0 / (v / cnt + eps as f64).sqrt()) as f32;
        let mean = mean as f32;
        for p in 0..l {
            for c in c0..c1 {
                let i = p * ch + c;
                x[i] = (x[i] - mean) * r * w[c] + b[c];
            }
        }
    }
}

/// im2col of a 1-D conv over input laid out [L_in, ch] (position-major; `chan_major` = input [ch, L_in] instead):
/// rows [L_out, ch * k] with column i * k + kk (torch weight [out, ch, k] flattened).
#[allow(clippy::too_many_arguments)]
fn im2col(x: &[f32], l_in: usize, ch: usize, chan_major: bool, k: usize, s: usize, p: usize, l_out: usize,
          out: &mut [f32]) {
    let w = ch * k;
    for o in 0..l_out {
        let row = &mut out[o * w..(o + 1) * w];
        for kk in 0..k {
            let pos = (o * s + kk) as isize - p as isize;
            let inside = pos >= 0 && (pos as usize) < l_in;
            for i in 0..ch {
                row[i * k + kk] = if !inside {
                    0.0
                } else if chan_major {
                    x[i * l_in + pos as usize]
                } else {
                    x[pos as usize * ch + i]
                };
            }
        }
    }
}

fn mean_std(x: &[f32]) -> (f32, f32) {
    let n = x.len() as f64;
    let m = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let v = x.iter().map(|&v| (v as f64 - m) * (v as f64 - m)).sum::<f64>() / n;
    (m as f32, v.sqrt() as f32)
}

impl EncoderV2 {
    pub fn from_store(l: &Store, meta_json: &str) -> Result<EncoderV2, Error> {
        let meta = MetaV2::parse(meta_json)?;
        let m = &meta;
        let (d, half, ds, hm, hd) = (m.d_main, m.half, m.d_stem, m.mlp_hidden, m.head_dim);
        if m.n_heads * hd != d || hd % 2 != 0 || half * 2 != d || m.sub * 2 != m.patch || ds % m.gn_groups != 0 {
            return Err(Error::Format("meta: inconsistent dimensions".into()));
        }
        let (nb, nbf, nf) = (m.n_bins, m.n_bins_fine, m.pe_freqs);
        let ln = |k: &str, n: usize| -> Result<(Vec<f32>, Vec<f32>), Error> {
            Ok((l.vec(&format!("{k}.weight"), &[n])?, l.vec(&format!("{k}.bias"), &[n])?))
        };
        // conv weights [out, in, k] -> Linear [out, in * k]
        let conv_lin = |k: &str, out: usize, inp: usize, ker: usize| -> Result<Linear, Error> {
            let w = l.vec(&format!("{k}.weight"), &[out, inp, ker])?;
            let b = l.vec(&format!("{k}.bias"), &[out])?;
            Ok(Linear::from_f32(&w, Some(&b), out, inp * ker))
        };
        let mut blocks = Vec::new();
        for i in 0..m.main_depth {
            let p = format!("main.blocks.{i}");
            blocks.push(Block {
                n1: l.vec(&format!("{p}.n1.weight"), &[d])?,
                n2: l.vec(&format!("{p}.n2.weight"), &[d])?,
                qn: l.vec(&format!("{p}.attn.q_norm.weight"), &[hd])?,
                kn: l.vec(&format!("{p}.attn.k_norm.weight"), &[hd])?,
                qkv: role(l.lin(&format!("{p}.attn.qkv"), false, 3 * d, d)?, 1),
                proj: role(l.lin(&format!("{p}.attn.proj"), false, d, d)?, 2),
                up: role(l.lin(&format!("{p}.mlp.up"), false, 2 * hm, d)?, 4),
                down: role(l.lin(&format!("{p}.mlp.down"), false, d, hm)?, 8),
            });
        }
        let v = m.vocab.len();
        Ok(EncoderV2 {
            coarse_ln: ln("stem.coarse_fft_norm", 3 * nb)?,
            coarse_fc1: l.lin("stem.coarse_fc1", true, half, 3 * nb)?,
            coarse_fc2: l.lin("stem.coarse_fc2", true, half, half)?,
            slow_proj: l.lin("stem.slow_proj", true, half, 4)?,
            dft: Dft::new(l.vec("stem.w_fft", &[m.patch])?, nb),
            conv1: conv_lin("stem.conv1", ds, m.in_ch, m.conv1.0)?,
            gn1: ln("stem.gn1", ds)?,
            conv2: conv_lin("stem.conv2", ds, ds, m.conv2.0)?,
            gn2: ln("stem.gn2", ds)?,
            time_proj: l.lin("stem.time_proj", true, half, ds * 2 * m.pool_bins)?,
            fine_ln: ln("stem.fine_fft_norm", 3 * nbf)?,
            fine_fc1: l.lin("stem.fine_fc1", true, half, 3 * nbf)?,
            fine_fc2: l.lin("stem.fine_fc2", true, half, half)?,
            dft_fine: Dft::new(l.vec("stem.w_fft_fine", &[m.sub])?, nbf),
            fine_fuse: l.lin("stem.fine_fuse", true, half, d)?,
            fuse: l.lin("stem.fuse", true, d, d)?,
            fuse_norm: l.vec("stem.fuse_norm.weight", &[d])?,
            pe_table: l.vec("pe_table", &[v, d])?,
            pe_fc1: l.lin("ch_pe.fc1", true, m.pe_hidden, 6 + 12 * nf)?,
            pe_fc2: l.lin("ch_pe.fc2", true, d, m.pe_hidden)?,
            pe_unk: l.vec("ch_pe.unk", &[d])?,
            pe_freqs: l.vec("ch_pe.freqs", &[nf])?,
            coord_table: l.vec("coord_table", &[v, 6])?,
            rope_inv: l.vec("rope_inv", &[hd / 2])?,
            blocks,
            norm: l.vec("main.norm.weight", &[d])?,
            meta,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        let lins = [&self.coarse_fc1, &self.coarse_fc2, &self.slow_proj, &self.conv1, &self.conv2, &self.time_proj,
                    &self.fine_fc1, &self.fine_fc2, &self.fine_fuse, &self.fuse, &self.pe_fc1, &self.pe_fc2];
        let mut b: usize = lins.iter().map(|l| l.bytes()).sum();
        b += 4 * (self.pe_table.len() + self.coord_table.len() + self.norm.len() + self.fuse_norm.len()
            + self.pe_unk.len() + self.rope_inv.len());
        for k in &self.blocks {
            b += 4 * (k.n1.len() + k.n2.len() + k.qn.len() + k.kn.len())
                + k.qkv.bytes() + k.proj.bytes() + k.up.bytes() + k.down.bytes();
        }
        b
    }

    /// Floating-point operations of one window (matrix multiplies, attention and the stem's convolutions).
    pub fn flops(&self, c: usize, t: usize) -> f64 {
        let m = &self.meta;
        let (sm, s) = m.patches(t);
        let n = (c * s) as f64;
        let (d, hm, half, ds) = (m.d_main as f64, m.mlp_hidden as f64, m.half as f64, m.d_stem as f64);
        let nm = (c * sm) as f64;
        let stem = nm * (3.0 * m.n_bins as f64 * half + half * half + 4.0 * half)
            + n * ((m.l1() * m.in_ch * m.conv1.0) as f64 * ds + (m.l2() * m.conv2.0) as f64 * ds * ds
                + 8.0 * ds * half + 3.0 * m.n_bins_fine as f64 * half + half * half + d * half + d * d);
        let mut main = 0.0;
        for i in 0..m.main_depth {
            let keys = if m.alt_full && i % 2 == 0 { s as f64 } else { n };
            main += n * (4.0 * d * d + 3.0 * d * hm) + 2.0 * n * keys * d;
        }
        2.0 * (stem + main)
    }

    /// Embeddings of one window from channel ids: x [C * T] (preprocessed: 200 Hz, units of 100 uV), ch [C] ->
    /// out [(C + 1) * D]: per-channel rows, then the pooled row.
    pub fn embed(&self, x: &[f32], ch: &[u32], t: usize, work: &mut WorkV2, out: &mut [f32]) -> Result<(), Error> {
        self.embed_trace(x, ch, None, t, work, out, None)
    }

    /// As `embed`, with explicit electrode coordinates [C * 6] (mid xyz, half-difference xyz, ~10 cm units) through
    /// the PE network instead of the vocabulary table (`ch` is then only checked for length).
    pub fn embed_coords(&self, x: &[f32], coords: &[f32], t: usize, work: &mut WorkV2, out: &mut [f32])
                        -> Result<(), Error> {
        let c = coords.len() / 6;
        let ch = vec![0u32; c];
        self.embed_trace(x, &ch, Some(coords), t, work, out, None)
    }

    /// The channel PE of explicit coordinates (6 values) into out [D].
    pub fn pe_of_coords(&self, co: &[f32], out: &mut [f32]) {
        let nf = self.meta.pe_freqs;
        let c: Vec<f32> = co.iter().map(|&v| if v.is_nan() { 0.0 } else { v }).collect();
        if c.iter().map(|v| v.abs()).sum::<f32>() == 0.0 {
            out.copy_from_slice(&self.pe_unk);
            return;
        }
        let mut feat = vec![0f32; 6 + 12 * nf];
        feat[..6].copy_from_slice(&c);
        for i in 0..6 {
            for f in 0..nf {
                let a = c[i] * self.pe_freqs[f];
                feat[6 + i * nf + f] = (a as f64).sin() as f32;
                feat[6 + 6 * nf + i * nf + f] = (a as f64).cos() as f32;
            }
        }
        let mut h = vec![0f32; self.meta.pe_hidden];
        let mut tmp = Vec::new();
        let hl = h.len();
        self.pe_fc1.forward(&feat, feat.len(), 1, &mut h, hl, false, &mut tmp);
        kernels::gelu_slice(&mut h);
        self.pe_fc2.forward(&h, h.len(), 1, out, out.len(), false, &mut tmp);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_trace(&self, x: &[f32], ch: &[u32], coords: Option<&[f32]>, t: usize, work: &mut WorkV2,
                       out: &mut [f32], mut trace: Option<&mut TraceV2>) -> Result<(), Error> {
        let m = &self.meta;
        let c = ch.len();
        let (dm, hm, hd, p) = (m.d_main, m.mlp_hidden, m.head_dim, m.patch);
        if c == 0 || x.len() != c * t {
            return Err(Error::Input(format!("x has {} values, expected C * T = {c} * {t}", x.len())));
        }
        if t == 0 {
            return Err(Error::Input("T = 0".into()));
        }
        if let Some(co) = coords {
            if co.len() != 6 * c {
                return Err(Error::Input(format!("coords has {} values, expected C * 6", co.len())));
            }
        } else if let Some(&bad) = ch.iter().find(|&&v| v as usize >= m.vocab.len()) {
            return Err(Error::Input(format!("channel id {bad} outside the vocabulary ({} names)", m.vocab.len())));
        }
        if out.len() != (c + 1) * dm {
            return Err(Error::Input(format!("out has {} values, expected (C + 1) * D = {}", out.len(), (c + 1) * dm)));
        }
        work.ensure(m, c, t);
        let w = work;
        let (sm, s) = m.patches(t);
        let n = c * s;
        let eps = m.norm_eps;

        // ---- input scaling and patching (zero padding when T < P)
        let mut clk = Clock::new();
        let used = sm * p;
        for ci in 0..c {
            let src = &x[ci * t..(ci + 1) * t];
            let dst = &mut w.xs[ci * used..(ci + 1) * used];
            for i in 0..used {
                let v = if i < t { src[i] } else { 0.0 };
                dst[i] = if m.asinh_input && !(m.tri || m.dual) && m.compress > 0.0 {
                    ((v / m.compress) as f64).asinh() as f32 * m.compress
                } else {
                    v.clamp(-m.clip, m.clip)
                };
            }
        }
        // ---- channel PE
        for ci in 0..c {
            let pe = &mut w.pe[ci * dm..(ci + 1) * dm];
            match coords {
                Some(co) => self.pe_of_coords(&co[ci * 6..ci * 6 + 6], pe),
                None => pe.copy_from_slice(&self.pe_table[ch[ci] as usize * dm..(ch[ci] as usize + 1) * dm]),
            }
        }
        // ---- stem per channel (in parallel), + PE
        let mut stem_tr = trace.as_deref_mut().map(|tr| {
            tr.stem.clear();
            tr.stem.resize(n * dm, 0.0);
            SyncPtr::new(&mut tr.stem)
        });
        let stem_tr = stem_tr.take();
        {
            let xp = SyncPtr::new(&mut w.x[..n * dm]);
            let (xs, pe) = (&w.xs, &w.pe);
            par::par_for(c, &|ci| {
                scratch::with(|sc| {
                    // SAFETY: channel ci owns rows [ci s, (ci + 1) s)
                    let rows = unsafe { xp.slice(ci * s * dm, (ci + 1) * s * dm) };
                    self.stem_channel(&xs[ci * used..(ci + 1) * used], sm, sc, rows);
                    if let Some(st) = stem_tr.as_ref() {
                        unsafe { st.slice(ci * s * dm, (ci + 1) * s * dm) }.copy_from_slice(rows);
                    }
                    let pr = &pe[ci * dm..(ci + 1) * dm];
                    for row in rows.chunks_exact_mut(dm) {
                        for k in 0..dm {
                            row[k] += pr[k];
                        }
                    }
                })
            });
        }
        if let Some(tr) = trace.as_deref_mut() {
            tr.tok.clear();
            tr.tok.extend_from_slice(&w.x[..n * dm]);
        }
        clk.lap("stem + PE");

        // ---- RoPE tables: token-centre times (s + 0.5) t_scale
        let half = hd / 2;
        for si in 0..s {
            let pos = (si as f32 + m.t_offset) * m.t_scale;
            for i in 0..half {
                let ang = pos * self.rope_inv[i];
                w.cos[si * half + i] = (ang as f64).cos() as f32;
                w.sin[si * half + i] = (ang as f64).sin() as f32;
            }
        }
        let qscale = 1.0 / (hd as f32).sqrt();
        let step = row_step(n);

        // ---- Transformer
        for (bi, blk) in self.blocks.iter().enumerate() {
            clk.lap("other");
            rms_rows(&w.x[..n * dm], &mut w.hn[..n * dm], dm, &blk.n1, eps, step);
            clk.lap("norms, q/k norm + rope, gate");
            blk.qkv.forward_par(&w.hn, dm, n, &mut w.qkv, 3 * dm, false, &mut w.tmp);
            clk.lap("matmul qkv");
            {
                let qp = SyncPtr::new(&mut w.qkv[..n * 3 * dm]);
                let (cos, sin) = (&w.cos, &w.sin);
                par_ranges(n, step, &|a, b| {
                    for tok in a..b {
                        let si = tok % s;
                        let (cs, sn) = (&cos[si * half..(si + 1) * half], &sin[si * half..(si + 1) * half]);
                        // SAFETY: each piece owns its token rows
                        let row = unsafe { qp.slice(tok * 3 * dm, (tok + 1) * 3 * dm) };
                        for hh in 0..m.n_heads {
                            let q = &mut row[hh * hd..(hh + 1) * hd];
                            kernels::rms_norm_inplace(q, &blk.qn, eps);
                            rope(q, cs, sn);
                            for v in q.iter_mut() {
                                *v *= qscale;
                            }
                            let k = &mut row[dm + hh * hd..dm + (hh + 1) * hd];
                            kernels::rms_norm_inplace(k, &blk.kn, eps);
                            rope(k, cs, sn);
                        }
                    }
                });
            }
            let within = m.alt_full && bi % 2 == 0;
            clk.lap("norms, q/k norm + rope, gate");
            self.attention(&w.qkv[..n * 3 * dm], n, if within { s } else { n }, &mut w.att[..n * dm]);
            clk.lap(if within { "attention (channel)" } else { "attention (full)" });
            blk.proj.forward_par(&w.att, dm, n, &mut w.x, dm, true, &mut w.tmp);
            clk.lap("matmul proj");
            rms_rows(&w.x[..n * dm], &mut w.hn[..n * dm], dm, &blk.n2, eps, step);
            clk.lap("norms, q/k norm + rope, gate");
            let mut i0 = 0;
            while i0 < n {
                let mr = MLP_ROWS.min(n - i0);
                blk.up.forward_par(&w.hn[i0 * dm..], dm, mr, &mut w.mlp, 2 * hm, false, &mut w.tmp);
                clk.lap("matmul up");
                {
                    let gp = SyncPtr::new(&mut w.gated[..mr * hm]);
                    let mlp = &w.mlp;
                    par_ranges(mr, row_step(mr), &|a, b| {
                        // SAFETY: each piece owns its rows of gated
                        let g = unsafe { gp.slice(a * hm, b * hm) };
                        kernels::silu_gate(&mlp[a * 2 * hm..b * 2 * hm], hm, g);
                    });
                }
                clk.lap("norms, q/k norm + rope, gate");
                blk.down.forward_par(&w.gated, hm, mr, &mut w.x[i0 * dm..], dm, true, &mut w.tmp);
                clk.lap("matmul down");
                i0 += mr;
            }
            if let Some(tr) = trace.as_deref_mut() {
                if bi == 0 {
                    tr.blk0.clear();
                    tr.blk0.extend_from_slice(&w.x[..n * dm]);
                } else if bi == 1 {
                    tr.blk1.clear();
                    tr.blk1.extend_from_slice(&w.x[..n * dm]);
                }
            }
        }

        // ---- final norm, per-channel mean over tokens, pooled mean over channels
        {
            let xp = SyncPtr::new(&mut w.x[..n * dm]);
            let norm = &self.norm;
            par_ranges(n, step, &|a, b| {
                // SAFETY: each piece owns its rows
                let rows = unsafe { xp.slice(a * dm, b * dm) };
                for row in rows.chunks_exact_mut(dm) {
                    kernels::rms_norm_inplace(row, norm, eps);
                }
            });
        }
        if let Some(tr) = trace.as_deref_mut() {
            tr.z.clear();
            tr.z.extend_from_slice(&w.x[..n * dm]);
        }
        let (per, pooled) = out.split_at_mut(c * dm);
        for ci in 0..c {
            let o = &mut per[ci * dm..(ci + 1) * dm];
            o.fill(0.0);
            for si in 0..s {
                let row = &w.x[(ci * s + si) * dm..(ci * s + si + 1) * dm];
                for k in 0..dm {
                    o[k] += row[k];
                }
            }
            for v in o.iter_mut() {
                *v /= s as f32;
            }
        }
        pooled.fill(0.0);
        for ci in 0..c {
            for k in 0..dm {
                pooled[k] += per[ci * dm + k];
            }
        }
        for v in pooled.iter_mut() {
            *v /= c as f32;
        }
        Ok(())
    }

    /// Softmax attention of every token over the keys of its group: groups of `g` consecutive tokens (g = n: all
    /// tokens; g = S: within each channel). (group, head) pairs in parallel.
    fn attention(&self, qkv: &[f32], n: usize, g: usize, att: &mut [f32]) {
        let m = &self.meta;
        let (dm, hd, nh) = (m.d_main, m.head_dim, m.n_heads);
        let groups = n / g;
        let ap = SyncPtr::new(att);
        par::par_for(groups * nh, &|i| {
            let (gi, h) = (i / nh, i % nh);
            scratch::with(|sc| {
                let np = g.div_ceil(NR) * NR * hd;
                grow(&mut sc.kp, np);
                grow(&mut sc.vp, np);
                grow(&mut sc.sc, g.min(QB) * g);
                let q = &qkv[gi * g * 3 * dm..(gi + 1) * g * 3 * dm];
                // SAFETY: (group, head) writes only its rows and columns of att
                unsafe {
                    let o = ap.ptr().add(gi * g * dm);
                    kernels::attention_head(q, g, dm, hd, h, o, ap.len() - gi * g * dm, &mut sc.kp, &mut sc.vp,
                                            &mut sc.sc)
                };
            })
        });
    }

    /// One channel's stem: scaled samples xs [S_m P] -> tokens rows [2 S_m, D].
    fn stem_channel(&self, xs: &[f32], sm: usize, sc: &mut Scratch, rows: &mut [f32]) {
        let m = &self.meta;
        let (p, sub, d, half, ds, nb, nbf) = (m.patch, m.sub, m.d_main, m.half, m.d_stem, m.n_bins, m.n_bins_fine);
        let ss = 2 * sm;
        let (l1, l2) = (m.l1(), m.l2());
        let (k1, s1, p1) = m.conv1;
        let (k2, s2, p2) = m.conv2;
        let inc = m.in_ch;
        let pb = m.pool_bins;
        let Scratch { tmp, v2, .. } = sc;
        let mut xw = vec![0f64; p];
        // buffers: split v2 into independent slices
        let lens = [sm * 3 * nb, sm * half, sm * half, sm * 4, ss * inc * sub, ss * l1 * inc * k1, ss * l1 * ds,
                    ss * l2 * ds * k2, ss * l2 * ds, ss * 2 * ds * pb, ss * d, ss * 3 * nbf, ss * half, ss * half];
        for (i, &len) in lens.iter().enumerate() {
            buf(v2, i, len);
        }
        let [fc, hc1, hco, slow, sin_, col1, y1, col2, y2, pool, cat, ff, hf1, hfine] = &mut v2[..14] else {
            unreachable!()
        };
        let (fc, hc1, hco, slow) = (&mut fc[..lens[0]], &mut hc1[..lens[1]], &mut hco[..lens[2]], &mut slow[..lens[3]]);
        let (sin_, col1, y1, col2) = (&mut sin_[..lens[4]], &mut col1[..lens[5]], &mut y1[..lens[6]], &mut col2[..lens[7]]);
        let (y2, pool, cat, ff) = (&mut y2[..lens[8]], &mut pool[..lens[9]], &mut cat[..lens[10]], &mut ff[..lens[11]]);
        let (hf1, hfine) = (&mut hf1[..lens[12]], &mut hfine[..lens[13]]);

        for mi in 0..sm {
            let xm = &xs[mi * p..(mi + 1) * p];
            self.dft.features(xm, &mut xw, &mut fc[mi * 3 * nb..(mi + 1) * 3 * nb], m.amp_scale, m.phase_eps);
            let (a0, s0) = mean_std(&xm[..sub]);
            let (a1, s1_) = mean_std(&xm[sub..]);
            slow[mi * 4..mi * 4 + 4].copy_from_slice(&[a0, a1, s0, s1_]);
        }
        layer_norm(fc, 3 * nb, &self.coarse_ln.0, &self.coarse_ln.1, m.ln_eps);
        self.coarse_fc1.forward(fc, 3 * nb, sm, hc1, half, false, tmp);
        kernels::gelu_slice(hc1);
        self.coarse_fc2.forward(hc1, half, sm, hco, half, false, tmp);
        self.slow_proj.forward(slow, 4, sm, hco, half, true, tmp);

        // fine branch: inputs per half patch [in_ch, sub]
        for si in 0..ss {
            let xsub = &xs[si * sub..(si + 1) * sub];
            let dst = &mut sin_[si * inc * sub..(si + 1) * inc * sub];
            dst[..sub].copy_from_slice(xsub);
            if m.tri {
                let k = m.knee;
                for i in 0..sub {
                    dst[sub + i] = k * ((xsub[i] / k) as f64).asinh() as f32;
                }
                let (mu, sd) = mean_std(xsub);
                for i in 0..sub {
                    dst[2 * sub + i] = ((xsub[i] - mu) / (sd + m.znorm_eps)).clamp(-m.znorm_clip, m.znorm_clip);
                }
            } else if m.dual {
                for i in 0..sub {
                    dst[sub + i] = ((xsub[i] / m.knee) as f64).asinh() as f32;
                }
            }
            im2col(dst, sub, inc, true, k1, s1, p1, l1, &mut col1[si * l1 * inc * k1..(si + 1) * l1 * inc * k1]);
            self.dft_fine.features(xsub, &mut xw, &mut ff[si * 3 * nbf..(si + 1) * 3 * nbf], m.amp_scale, m.phase_eps);
        }
        self.conv1.forward(col1, inc * k1, ss * l1, y1, ds, false, tmp);
        for si in 0..ss {
            let y = &mut y1[si * l1 * ds..(si + 1) * l1 * ds];
            group_norm(y, l1, ds, m.gn_groups, &self.gn1.0, &self.gn1.1, m.gn_eps);
            kernels::gelu_slice(y);
            im2col(y, l1, ds, false, k2, s2, p2, l2, &mut col2[si * l2 * ds * k2..(si + 1) * l2 * ds * k2]);
        }
        self.conv2.forward(col2, ds * k2, ss * l2, y2, ds, false, tmp);
        for si in 0..ss {
            let y = &mut y2[si * l2 * ds..(si + 1) * l2 * ds];
            group_norm(y, l2, ds, m.gn_groups, &self.gn2.0, &self.gn2.1, m.gn_eps);
            kernels::gelu_slice(y);
            // adaptive avg / max pool to pb bins; flatten [2 ds, pb] channel-major
            let pr = &mut pool[si * 2 * ds * pb..(si + 1) * 2 * ds * pb];
            for b in 0..pb {
                let (lo, hi) = (b * l2 / pb, ((b + 1) * l2).div_ceil(pb));
                for cch in 0..ds {
                    let mut sum = 0f32;
                    let mut mx = f32::NEG_INFINITY;
                    for q in lo..hi {
                        let v = y[q * ds + cch];
                        sum += v;
                        mx = mx.max(v);
                    }
                    pr[cch * pb + b] = sum / (hi - lo) as f32;
                    pr[(ds + cch) * pb + b] = mx;
                }
            }
        }
        // h_time_f -> cat[:, :half]
        self.time_proj.forward(pool, 2 * ds * pb, ss, cat, d, false, tmp);
        layer_norm(ff, 3 * nbf, &self.fine_ln.0, &self.fine_ln.1, m.ln_eps);
        self.fine_fc1.forward(ff, 3 * nbf, ss, hf1, half, false, tmp);
        kernels::gelu_slice(hf1);
        // h_freq_f -> cat[:, half:]
        self.fine_fc2.forward(hf1, half, ss, &mut cat[half..], d, false, tmp);
        self.fine_fuse.forward(cat, d, ss, hfine, half, false, tmp);
        kernels::gelu_slice(hfine);
        for si in 0..ss {
            let row = &mut cat[si * d..(si + 1) * d];
            row[..half].copy_from_slice(&hfine[si * half..(si + 1) * half]);
            row[half..].copy_from_slice(&hco[(si / 2) * half..(si / 2 + 1) * half]);
        }
        self.fuse.forward(cat, d, ss, rows, d, false, tmp);
        for row in rows.chunks_exact_mut(d) {
            kernels::rms_norm_inplace(row, &self.fuse_norm, m.norm_eps);
        }
    }
}

/// RMSNorm of rows x -> y on the thread pool.
fn rms_rows(x: &[f32], y: &mut [f32], d: usize, wt: &[f32], eps: f32, step: usize) {
    let rows = x.len() / d;
    let yp = SyncPtr::new(y);
    par_ranges(rows, step, &|a, b| {
        // SAFETY: each piece owns its rows of y
        let yr = unsafe { yp.slice(a * d, b * d) };
        kernels::rms_norm(&x[a * d..b * d], yr, d, wt, eps);
    });
}

#[inline]
fn rope(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    let (a, b) = x.split_at_mut(half);
    for i in 0..half {
        let (x1, x2) = (a[i], b[i]);
        a[i] = x1 * cos[i] - x2 * sin[i];
        b[i] = x1 * sin[i] + x2 * cos[i];
    }
}

fn role(mut l: Linear, r: u8) -> Linear {
    l.role = r;
    l
}
