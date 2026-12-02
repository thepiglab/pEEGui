//! `EEGHNet.embed` (the reference PyTorch model) for fixed chunking, float32, as PyTorch computes it on CPU:
//!
//! 1. per channel: asinh(x / input_scale) (division in f32, asinh in f64 rounded to f32), frames of `frame_stride`
//!    samples (trailing samples dropped), stem Linear;
//! 2. ConvStack: per block depthwise 'same' conv with dilation (1, 2, 4, 1, ...) as a sum of shifted copies
//!    (`DepthwiseConv`, same order of adds), RMSNorm, up Linear to [a | g], silu(g) * a, down Linear, residual;
//!    then RMSNorm;
//! 3. fixed chunks of `target_ratio` frames (the last one shorter), mean-pooled through a cumulative sum as
//!    `chunking.chunk` does (torch's CPU cumsum accumulates float32 in float64; so does this);
//! 4. to_main Linear + ch_main[ch] + dur(fourier(log length)) (table exported by torch);
//! 5. all tokens of the window (channel-major, chunk-minor) through pre-norm Transformer blocks: RMSNorm, qkv,
//!    per-head RMSNorm of q and k, RoPE on the chunk centre (start + (length - 1) / 2 frames; inverse frequencies
//!    exported by torch; angle product in f32 as torch, cos / sin in f64 rounded), unmasked softmax attention,
//!    proj, residual; RMSNorm, up to [a | g], silu(g) * a, down, residual; final RMSNorm;
//! 6. per channel the mean over its chunks; pooled = mean over channels.
//!
//! RMSNorm eps is torch.finfo(float32).eps (nn.RMSNorm with eps=None), read from the bundle meta.

use crate::json::Json;
use crate::kernels::{self, Linear, NR, QB};
use crate::par::{self, SyncPtr};
use crate::scratch::{self, grow, Scratch};
use crate::load::Store;
use crate::Error;

#[derive(Clone, Debug)]
pub struct Meta {
    pub json: String,
    /// "f32" | "f16" | "i8" (the bundle's weight format)
    pub format: String,
    pub frame_stride: usize,
    pub input_scale: f32,
    pub d_enc: usize,
    pub enc_kernel: usize,
    pub enc_dilations: Vec<usize>,
    pub enc_hidden: usize,
    pub d_main: usize,
    pub main_depth: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    pub target_ratio: usize,
    pub norm_eps: f32,
    pub vocab: Vec<String>,
    /// parameters of the embed path (what the bundle holds, the dur Linear counted as such)
    pub n_params: usize,
    /// parameters of the checkpoint's whole encoder state (decoder, predictor, ... included)
    pub n_params_ckpt: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LoadOptions {
    /// f16 bundles: convert the matrices to f32 at load (twice the memory, the f32 kernels) instead of keeping
    /// them float16 and converting panel slices on the fly.
    pub f16_to_f32: bool,
}

struct ConvBlock {
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    norm: Vec<f32>,
    up: Linear,
    down: Linear,
    dil: usize,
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

/// The encoder, weights packed for the kernels.
pub struct Encoder {
    pub meta: Meta,
    stem_w: Vec<f32>,
    stem_b: Vec<f32>,
    conv: Vec<ConvBlock>,
    enc_norm: Vec<f32>,
    to_main: Linear,
    ch_main: Vec<f32>,
    dur: Vec<f32>,
    rope_inv: Vec<f32>,
    blocks: Vec<Block>,
    norm: Vec<f32>,
}

/// Intermediates of one window (for localising differences against the Python fixture).
#[derive(Default, Debug)]
pub struct Trace {
    /// encoder output after its RMSNorm [C, Tf, d_enc]
    pub enc: Vec<f32>,
    /// main Transformer input [C*S, D]
    pub tok: Vec<f32>,
    /// after the first Transformer block [C*S, D]
    pub blk0: Vec<f32>,
}

/// Rows of the MLP computed at a time (bounds the hidden-activation buffers).
const MLP_ROWS: usize = 384;

/// Working buffers shared by the threads for one (C, T) shape (all tokens of the window), allocated on first use
/// and reused while the shape stays (a new shape resizes them; capacity is kept). Per-thread buffers (one channel
/// of the encoder, one attention head, panel conversion) live in `crate::scratch`.
#[derive(Default)]
pub struct Work {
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
}

impl Work {
    /// Bytes of the shared buffers plus the calling thread's scratch (each pool thread holds a similar scratch).
    pub fn bytes(&self) -> usize {
        4 * [&self.x, &self.hn, &self.qkv, &self.att, &self.mlp, &self.gated, &self.cos, &self.sin, &self.tmp]
            .iter()
            .map(|v| v.capacity())
            .sum::<usize>()
            + crate::scratch::with(|s| s.bytes())
    }

    fn ensure(&mut self, m: &Meta, c: usize, t: usize) {
        if self.shape == (c, t) {
            return;
        }
        self.shape = (c, t);
        let tf = t / m.frame_stride;
        let s = tf.div_ceil(m.target_ratio);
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
    }
}

/// Run f(a, b) over [0, total) cut into pieces of `step`, on the thread pool.
fn par_ranges(total: usize, step: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    let pieces = total.div_ceil(step.max(1));
    par::par_for(pieces, &|i| f(i * step, ((i + 1) * step).min(total)));
}

/// Row pieces for cheap row-wise loops: about 4 per thread, at least 16 rows.
fn row_step(rows: usize) -> usize {
    rows.div_ceil(4 * par::threads()).max(16)
}

fn num(j: &Json, k: &str) -> Result<f64, Error> {
    j.get(k).and_then(|v| v.num()).ok_or_else(|| Error::Format(format!("meta: missing number {k}")))
}

impl Meta {
    fn parse(s: &str) -> Result<Meta, Error> {
        let j = Json::parse(s)?;
        if j.get("format").and_then(|v| v.str()) != Some("eegfm-embed") {
            return Err(Error::Format("not an eegfm-embed bundle".into()));
        }
        let u = |k: &str| num(&j, k).map(|v| v as usize);
        let vocab = j
            .get("channel_vocab")
            .and_then(|v| v.arr())
            .ok_or_else(|| Error::Format("meta: channel_vocab".into()))?
            .iter()
            .map(|v| v.str().unwrap_or("").to_string())
            .collect();
        let dil = j
            .get("enc_dilations")
            .and_then(|v| v.arr())
            .ok_or_else(|| Error::Format("meta: enc_dilations".into()))?
            .iter()
            .map(|v| v.num().unwrap_or(1.0) as usize)
            .collect();
        Ok(Meta {
            json: s.to_string(),
            format: j.get("weights").and_then(|v| v.str()).unwrap_or("f32").to_string(),
            frame_stride: u("frame_stride")?,
            input_scale: num(&j, "input_scale")? as f32,
            d_enc: u("d_enc")?,
            enc_kernel: u("enc_kernel")?,
            enc_dilations: dil,
            enc_hidden: u("enc_hidden")?,
            d_main: u("d_main")?,
            main_depth: u("main_depth")?,
            n_heads: u("n_heads")?,
            head_dim: u("head_dim")?,
            mlp_hidden: u("mlp_hidden")?,
            target_ratio: u("target_ratio")?,
            norm_eps: num(&j, "norm_eps")? as f32,
            vocab,
            n_params: u("n_params_embed")?,
            n_params_ckpt: u("n_params_ckpt")?,
        })
    }
}

impl Encoder {
    /// Load a bundle (`.npz` from the exporter); `bytes` can be dropped afterwards.
    pub fn from_npz(bytes: &[u8], opts: LoadOptions) -> Result<Encoder, Error> {
        let l = Store::from_bytes(bytes, opts)?;
        let meta = l.string("meta")?;
        Encoder::from_store(&l, &meta)
    }

    /// Build from a bundle's arrays and its meta JSON.
    pub fn from_store(l: &Store, meta_json: &str) -> Result<Encoder, Error> {
        let meta = Meta::parse(meta_json)?;
        let m = &meta;
        let (d, h, dm, hm, fs) = (m.d_enc, m.enc_hidden, m.d_main, m.mlp_hidden, m.frame_stride);
        if m.n_heads * m.head_dim != dm || m.head_dim % 2 != 0 || m.enc_dilations.is_empty() {
            return Err(Error::Format("meta: inconsistent dimensions".into()));
        }
        let mut conv = Vec::new();
        let mut i = 0;
        while l.has(&format!("encoder.blocks.{i}.dw.weight")) {
            let p = format!("encoder.blocks.{i}");
            conv.push(ConvBlock {
                dw_w: l.vec(&format!("{p}.dw.weight"), &[m.enc_kernel, d])?,
                dw_b: l.vec(&format!("{p}.dw.bias"), &[d])?,
                norm: l.vec(&format!("{p}.norm.weight"), &[d])?,
                up: l.lin(&format!("{p}.up"), false, 2 * h, d)?,
                down: l.lin(&format!("{p}.down"), false, d, h)?,
                dil: m.enc_dilations[i % m.enc_dilations.len()],
            });
            i += 1;
        }
        let mut blocks = Vec::new();
        for i in 0..m.main_depth {
            let p = format!("main.blocks.{i}");
            blocks.push(Block {
                n1: l.vec(&format!("{p}.n1.weight"), &[dm])?,
                n2: l.vec(&format!("{p}.n2.weight"), &[dm])?,
                qn: l.vec(&format!("{p}.attn.q_norm.weight"), &[m.head_dim])?,
                kn: l.vec(&format!("{p}.attn.k_norm.weight"), &[m.head_dim])?,
                qkv: role(l.lin(&format!("{p}.attn.qkv"), false, 3 * dm, dm)?, 1),
                proj: role(l.lin(&format!("{p}.attn.proj"), false, dm, dm)?, 2),
                up: role(l.lin(&format!("{p}.mlp.up"), false, 2 * hm, dm)?, 4),
                down: role(l.lin(&format!("{p}.mlp.down"), false, dm, hm)?, 8),
            });
        }
        let v = m.vocab.len();
        let enc = Encoder {
            stem_w: l.vec("stem.weight", &[d, fs])?,
            stem_b: l.vec("stem.bias", &[d])?,
            conv,
            enc_norm: l.vec("encoder.norm.weight", &[d])?,
            to_main: l.lin("to_main", true, dm, d)?,
            ch_main: l.vec("ch_main.weight", &[v, dm])?,
            dur: l.vec("dur_table", &[m.target_ratio, dm])?,
            rope_inv: l.vec("rope_inv", &[m.head_dim / 2])?,
            blocks,
            norm: l.vec("main.norm.weight", &[dm])?,
            meta,
        };
        Ok(enc)
    }

    /// Bytes held by the weights (as packed in memory).
    pub fn weight_bytes(&self) -> usize {
        let mut b = 4 * (self.stem_w.len() + self.stem_b.len() + self.enc_norm.len() + self.ch_main.len()
            + self.dur.len() + self.rope_inv.len() + self.norm.len());
        for c in &self.conv {
            b += 4 * (c.dw_w.len() + c.dw_b.len() + c.norm.len()) + c.up.bytes() + c.down.bytes();
        }
        b += self.to_main.bytes();
        for k in &self.blocks {
            b += 4 * (k.n1.len() + k.n2.len() + k.qn.len() + k.kn.len())
                + k.qkv.bytes() + k.proj.bytes() + k.up.bytes() + k.down.bytes();
        }
        b
    }

    /// Floating-point operations of one window (multiply-adds count 2), matrix multiplies only.
    pub fn flops(&self, c: usize, t: usize) -> f64 {
        let m = &self.meta;
        let tf = (t / m.frame_stride) as f64;
        let s = (t / m.frame_stride).div_ceil(m.target_ratio) as f64;
        let n = c as f64 * s;
        let (d, h, dm, hm) = (m.d_enc as f64, m.enc_hidden as f64, m.d_main as f64, m.mlp_hidden as f64);
        let enc = c as f64 * tf * self.conv.len() as f64 * (d * 2.0 * h + h * d) + c as f64 * s * d * dm;
        let main = m.main_depth as f64 * (n * (dm * 3.0 * dm + dm * dm + dm * 2.0 * hm + hm * dm) + 2.0 * n * n * dm);
        2.0 * (enc + main)
    }

    /// Embeddings of one window: x [C * T] row-major (preprocessed: 200 Hz, units of 100 uV), channel ids ch [C]
    /// -> out [(C + 1) * D]: per-channel rows, then the pooled row.
    pub fn embed(&self, x: &[f32], ch: &[u32], t: usize, work: &mut Work, out: &mut [f32]) -> Result<(), Error> {
        self.embed_trace(x, ch, t, work, out, None)
    }

    pub fn embed_trace(&self, x: &[f32], ch: &[u32], t: usize, work: &mut Work, out: &mut [f32],
                       mut trace: Option<&mut Trace>) -> Result<(), Error> {
        let m = &self.meta;
        let c = ch.len();
        let (fs, d, dm, hm, hd, r) = (m.frame_stride, m.d_enc, m.d_main, m.mlp_hidden, m.head_dim, m.target_ratio);
        if c == 0 || x.len() != c * t {
            return Err(Error::Input(format!("x has {} values, expected C * T = {c} * {t}", x.len())));
        }
        if t < fs {
            return Err(Error::Input(format!("T = {t} is shorter than one frame ({fs} samples)")));
        }
        if let Some(&bad) = ch.iter().find(|&&v| v as usize >= m.vocab.len()) {
            return Err(Error::Input(format!("channel id {bad} outside the vocabulary ({} names)", m.vocab.len())));
        }
        if out.len() != (c + 1) * dm {
            return Err(Error::Input(format!("out has {} values, expected (C + 1) * D = {}", out.len(), (c + 1) * dm)));
        }
        work.ensure(m, c, t);
        let w = work;
        let tf = t / fs;
        let s = tf.div_ceil(r);
        let n = c * s;
        let eps = m.norm_eps;

        // ---- per channel (in parallel): frames, conv encoder, chunk means, token embedding
        let mut enc_tr = trace.as_deref_mut().map(|tr| {
            tr.enc.clear();
            tr.enc.resize(c * tf * d, 0.0);
            SyncPtr::new(&mut tr.enc)
        });
        let enc_tr = enc_tr.take();
        let xp = SyncPtr::new(&mut w.x[..n * dm]);
        par::par_for(c, &|ci| {
            scratch::with(|sc| {
                // SAFETY: channel ci owns rows [ci s, (ci + 1) s) of x and its slice of the trace
                let rows = unsafe { xp.slice(ci * s * dm, (ci + 1) * s * dm) };
                let et = enc_tr.as_ref().map(|p| unsafe { p.slice(ci * tf * d, (ci + 1) * tf * d) });
                self.encode_channel(&x[ci * t..(ci + 1) * t], ch[ci], tf, sc, rows, et);
            })
        });
        if let Some(tr) = trace.as_deref_mut() {
            tr.tok.clear();
            tr.tok.extend_from_slice(&w.x[..n * dm]);
        }

        // ---- RoPE tables: positions are the chunk centres in frames
        let half = hd / 2;
        for si in 0..s {
            let len = ((si + 1) * r).min(tf) - si * r;
            let pos = (si * r) as f32 + (len as f32 - 1.0) / 2.0;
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
            rms_rows(&w.x[..n * dm], &mut w.hn[..n * dm], dm, &blk.n1, eps, step);
            blk.qkv.forward_par(&w.hn, dm, n, &mut w.qkv, 3 * dm, false, &mut w.tmp);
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
            self.attention(&w.qkv[..n * 3 * dm], n, &mut w.att[..n * dm]);
            blk.proj.forward_par(&w.att, dm, n, &mut w.x, dm, true, &mut w.tmp);
            rms_rows(&w.x[..n * dm], &mut w.hn[..n * dm], dm, &blk.n2, eps, step);
            let mut i0 = 0;
            while i0 < n {
                let mr = MLP_ROWS.min(n - i0);
                blk.up.forward_par(&w.hn[i0 * dm..], dm, mr, &mut w.mlp, 2 * hm, false, &mut w.tmp);
                {
                    let gp = SyncPtr::new(&mut w.gated[..mr * hm]);
                    let mlp = &w.mlp;
                    par_ranges(mr, row_step(mr), &|a, b| {
                        // SAFETY: each piece owns its rows of gated
                        let g = unsafe { gp.slice(a * hm, b * hm) };
                        kernels::silu_gate(&mlp[a * 2 * hm..b * 2 * hm], hm, g);
                    });
                }
                blk.down.forward_par(&w.gated, hm, mr, &mut w.x[i0 * dm..], dm, true, &mut w.tmp);
                i0 += mr;
            }
            if bi == 0 {
                if let Some(tr) = trace.as_deref_mut() {
                    tr.blk0.clear();
                    tr.blk0.extend_from_slice(&w.x[..n * dm]);
                }
            }
        }

        // ---- final norm, per-channel mean over chunks, pooled mean over channels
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

    /// Attention over all tokens, heads in parallel (each with its thread's scratch).
    fn attention(&self, qkv: &[f32], n: usize, att: &mut [f32]) {
        let m = &self.meta;
        let (dm, hd) = (m.d_main, m.head_dim);
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        {
            let _ = hd;
            return scratch::with(|sc| {
                grow(&mut sc.sc, n.min(QB) * n);
                kernels::attention(qkv, n, dm, m.n_heads, att, &mut sc.kp, &mut sc.vp, &mut sc.sc)
            });
        }
        #[allow(unreachable_code)]
        let ap = SyncPtr::new(att);
        par::par_for(m.n_heads, &|h| {
            scratch::with(|sc| {
                let np = n.div_ceil(NR) * NR * hd;
                grow(&mut sc.kp, np);
                grow(&mut sc.vp, np);
                grow(&mut sc.sc, n.min(QB) * n);
                // SAFETY: head h writes only its columns of att
                unsafe { kernels::attention_head(qkv, n, dm, hd, h, ap.ptr(), ap.len(), &mut sc.kp, &mut sc.vp, &mut sc.sc) };
            })
        });
    }

    /// One channel: frames, conv encoder, chunk means, tokens into rows [S, D] (and the encoder output into `enc`).
    fn encode_channel(&self, xs: &[f32], ch: u32, tf: usize, sc: &mut Scratch, rows: &mut [f32],
                      enc: Option<&mut [f32]>) {
        let m = &self.meta;
        let (fs, d, h, dm, r, eps) = (m.frame_stride, m.d_enc, m.enc_hidden, m.d_main, m.target_ratio, m.norm_eps);
        let s = tf.div_ceil(r);
        grow(&mut sc.asx, tf * fs);
        grow(&mut sc.fr, tf * d);
        grow(&mut sc.dwo, tf * d);
        grow(&mut sc.nrm, tf * d);
        grow(&mut sc.up, tf * 2 * h);
        grow(&mut sc.gate, tf * h);
        grow(&mut sc.ctok, s * d);
        let Scratch { tmp, asx, fr, dwo, nrm, up, gate, ctok, .. } = sc;
        let (asx, fr, dwo, nrm) = (&mut asx[..tf * fs], &mut fr[..tf * d], &mut dwo[..tf * d], &mut nrm[..tf * d]);
        let (up, gate, ctok) = (&mut up[..tf * 2 * h], &mut gate[..tf * h], &mut ctok[..s * d]);
        for (a, &v) in asx.iter_mut().zip(&xs[..tf * fs]) {
            *a = ((v / m.input_scale) as f64).asinh() as f32;
        }
        for f in 0..tf {
            let xf = &asx[f * fs..f * fs + fs];
            let row = &mut fr[f * d..f * d + d];
            for o in 0..d {
                let wr = &self.stem_w[o * fs..o * fs + fs];
                let mut acc = 0f32;
                for i in 0..fs {
                    acc += xf[i] * wr[i];
                }
                row[o] = acc + self.stem_b[o];
            }
        }
        for blk in &self.conv {
            depthwise(fr, dwo, tf, d, &blk.dw_w, &blk.dw_b, blk.dil);
            kernels::rms_norm(dwo, nrm, d, &blk.norm, eps);
            blk.up.forward(nrm, d, tf, up, 2 * h, false, tmp);
            kernels::silu_gate(up, h, gate);
            blk.down.forward(gate, h, tf, fr, d, true, tmp);
        }
        for row in fr.chunks_exact_mut(d) {
            kernels::rms_norm_inplace(row, &self.enc_norm, eps);
        }
        if let Some(e) = enc {
            e.copy_from_slice(fr);
        }
        // chunk means as torch: float32 cumsum (accumulated in float64) at chunk edges, difference, / length
        let mut run = vec![0f64; d];
        let mut prev = vec![0f32; d];
        for si in 0..s {
            let (a, b) = (si * r, ((si + 1) * r).min(tf));
            for f in a..b {
                for (acc, &v) in run.iter_mut().zip(&fr[f * d..f * d + d]) {
                    *acc += v as f64;
                }
            }
            let len = (b - a) as f32;
            let tok = &mut ctok[si * d..si * d + d];
            for k in 0..d {
                let cur = run[k] as f32;
                tok[k] = (cur - prev[k]) / len;
                prev[k] = cur;
            }
        }
        self.to_main.forward(ctok, d, s, rows, dm, false, tmp);
        let pe = &self.ch_main[ch as usize * dm..(ch as usize + 1) * dm];
        for (si, row) in rows.chunks_exact_mut(dm).enumerate() {
            let len = ((si + 1) * r).min(tf) - si * r;
            let du = &self.dur[(len - 1) * dm..len * dm];
            for k in 0..dm {
                row[k] = (row[k] + pe[k]) + du[k];
            }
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

/// layers.apply_rope: halves (x1, x2) -> (x1 cos - x2 sin, x1 sin + x2 cos).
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

/// layers.DepthwiseConv: 'same' depthwise conv over frames [tf, d] as a sum of k shifted copies, in torch's order:
/// y = x[t - pad] * w0 + b, then y += x[t - pad + j dil] * w_j.
fn depthwise(x: &[f32], y: &mut [f32], tf: usize, d: usize, w: &[f32], b: &[f32], dil: usize) {
    let k = w.len() / d;
    let pad = dil * (k - 1) / 2;
    for t in 0..tf {
        let yr = &mut y[t * d..t * d + d];
        let src = |j: usize| -> Option<&[f32]> {
            let u = t + j * dil;
            if u < pad || u - pad >= tf { None } else { Some(&x[(u - pad) * d..(u - pad + 1) * d]) }
        };
        match src(0) {
            Some(xr) => {
                for c in 0..d {
                    yr[c] = xr[c] * w[c] + b[c];
                }
            }
            None => {
                for c in 0..d {
                    yr[c] = 0.0 * w[c] + b[c];
                }
            }
        }
        for j in 1..k {
            if let Some(xr) = src(j) {
                let wj = &w[j * d..(j + 1) * d];
                for c in 0..d {
                    yr[c] += xr[c] * wj[c];
                }
            }
        }
    }
}

fn role(mut l: Linear, r: u8) -> Linear {
    l.role = r;
    l
}
