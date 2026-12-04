//! `PEEGFlow.embed(x, ch)` : Tokenization-free Geometric SplitUNet encoder +
//! global spatiotemporal RoPE Transformer bottleneck, optimized for fast CPU inference:
//!
//! 1. Bijective waveform encoding: `clamp(x, +-input_clip)`, then `flow_knee * asinh(x / (flow_scale * flow_knee))`
//!    (or `x / flow_scale` when `flow_knee <= 0`); right-padded to a multiple of 8 (reflect when `T_orig > pad`,
//!    zero otherwise).
//! 2. Constant `t_eval` AdaGN folding (applied at export time): `t_emb = time_mlp(t_eval)` and every block's
//!    `(s1, b1, g2)` are folded directly into `gn1` and `conv2`, and `main_t_proj` into `(main_scale, main_bias)` —
//!    exact mathematical identity with zero runtime cost.
//! 3. Zero-`im2col` 4-stage U-Net encoder (`in_conv -> enc0 -> down0 -> enc1 -> down1 -> enc2 -> down2 -> enc3`):
//!    feature maps live in channel-major padded layout `[C, T + 4, D]` with 4 zero separator rows around each
//!    channel so every `Conv1d(k=7, p=3)` executes as 7 L2-tiled contiguous GEMM taps and every
//!    `Conv1d(k=4, s=2, p=1)` executes as 4 strided-input GEMM taps — zero `im2col` copies.
//! 4. Permutation-equivariant `CoordSpatialAttn` (`enc1`, `enc2`, `enc3`) with precomputed 6D electrode PE and
//!    once-per-window `[H, C, C]` pairwise geometric attention biases.
//! 5. Global spatiotemporal Transformer bottleneck (`self.main`) at 8x (25 Hz, RoPE at `(t + 0.5) * 0.8`), optional
//!    multi-scale skip readout (skipped at zero cost when `ms_gate == 0`), exact `adaptive_avg_pool1d` to
//!    `flow_token_hz` (4 Hz), per-channel mean, and pooled mean.

use crate::json::Json;
use crate::kernels::{self, Linear, NR};
use crate::load::Store;
use crate::par::{self, SyncPtr};
use crate::scratch::{self, grow};
use crate::Error;

const PAD_SEP: usize = 4;
const MLP_ROWS: usize = 1200;
const CONV_TILE_ROWS: usize = 2048;

#[derive(Clone, Debug)]
pub struct MetaFlow {
    pub json: String,
    pub format: String,
    pub d_main: usize,
    pub stage_dims: [usize; 4],
    pub gn_groups: [usize; 4],
    pub gn_eps: f32,
    pub spatial_heads: [usize; 3],
    pub pair_hidden: [usize; 3],
    pub pe_freqs: usize,
    pub pe_hidden_spatial: [usize; 3],
    pub pe_hidden_main: usize,
    pub main_depth: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    pub alt_full: bool,
    pub t_scale: f32,
    pub t_offset: f32,
    pub norm_eps: f32,
    pub flow_scale: f32,
    pub flow_knee: f32,
    pub flow_eval_t: f32,
    pub flow_token_hz: f32,
    pub input_clip: f32,
    pub has_ms_skip: bool,
    pub vocab: Vec<String>,
    pub n_params: usize,
    pub n_params_ckpt: usize,
}

fn num(j: &Json, k: &str) -> Result<f64, Error> {
    j.get(k).and_then(|v| v.num()).ok_or_else(|| Error::Format(format!("meta: missing number {k}")))
}

fn uarr<const N: usize>(j: &Json, k: &str) -> Result<[usize; N], Error> {
    let a = j.get(k).and_then(|v| v.arr()).ok_or_else(|| Error::Format(format!("meta: missing array {k}")))?;
    if a.len() != N {
        return Err(Error::Format(format!("meta: {k} has len {}, expected {N}", a.len())));
    }
    let mut out = [0usize; N];
    for (i, v) in a.iter().enumerate() {
        out[i] = v.num().ok_or_else(|| Error::Format(format!("meta: {k}[{i}] not number")))? as usize;
    }
    Ok(out)
}

impl MetaFlow {
    pub fn parse(s: &str) -> Result<MetaFlow, Error> {
        let j = Json::parse(s)?;
        if j.get("format").and_then(|v| v.str()) != Some("eegfm-embed")
            || j.get("arch").and_then(|v| v.str()) != Some("peeg_flow")
        {
            return Err(Error::Format("not an eegfm-embed peeg_flow bundle".into()));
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
        let pattern = j.get("attn_pattern").and_then(|v| v.str()).unwrap_or("alt_full");
        if pattern != "full" && pattern != "alt_full" {
            return Err(Error::Format(format!("attn_pattern {pattern} not implemented")));
        }
        Ok(MetaFlow {
            json: s.to_string(),
            format: j.get("weights").and_then(|v| v.str()).unwrap_or("f32").to_string(),
            d_main: u("d_main")?,
            stage_dims: uarr::<4>(&j, "stage_dims")?,
            gn_groups: uarr::<4>(&j, "gn_groups")?,
            gn_eps: f("gn_eps")?,
            spatial_heads: uarr::<3>(&j, "spatial_heads")?,
            pair_hidden: uarr::<3>(&j, "pair_hidden")?,
            pe_freqs: u("pe_freqs")?,
            pe_hidden_spatial: uarr::<3>(&j, "pe_hidden_spatial")?,
            pe_hidden_main: u("pe_hidden_main")?,
            main_depth: u("main_depth")?,
            n_heads: u("n_heads")?,
            head_dim: u("head_dim")?,
            mlp_hidden: u("mlp_hidden")?,
            alt_full: pattern == "alt_full",
            t_scale: f("t_scale")?,
            t_offset: f("t_offset")?,
            norm_eps: f("norm_eps")?,
            flow_scale: f("flow_scale")?,
            flow_knee: f("flow_knee")?,
            flow_eval_t: f("flow_eval_t")?,
            flow_token_hz: f("flow_token_hz")?,
            input_clip: f("input_clip")?,
            has_ms_skip: b("has_ms_skip")?,
            vocab,
            n_params: u("n_params_embed")?,
            n_params_ckpt: u("n_params_ckpt")?,
        })
    }

    pub fn t_pad(&self, t_orig: usize) -> usize {
        let pad = (8 - (t_orig % 8)) % 8;
        t_orig + pad
    }

    pub fn token_count(&self, t_orig: usize) -> usize {
        let step_samples = ((200.0f32 / self.flow_token_hz).round() as usize).max(8);
        (t_orig / step_samples).max(1)
    }
}

/// 1-D convolution stored as `K` separate `[out, in]` `Linear` tap matrices (zero `im2col`).
struct Conv1dTaps {
    taps: Vec<Linear>,
}

impl Conv1dTaps {
    fn load(l: &Store, prefix: &str, out_ch: usize, in_ch: usize, k: usize, r: u8) -> Result<Conv1dTaps, Error> {
        let mut taps = Vec::with_capacity(k);
        for i in 0..k {
            let mut lin = l.lin(&format!("{prefix}.tap{i}"), i == 0, out_ch, in_ch)?;
            lin.role = r;
            taps.push(lin);
        }
        Ok(Conv1dTaps { taps })
    }

    fn bytes(&self) -> usize {
        self.taps.iter().map(|t| t.bytes()).sum()
    }

    /// `Conv1d(d -> d, k=7, s=1, p=3)` on channel-major padded layout `[C, T + 4, d]`:
    /// valid channel `c` occupies rows `4 + c*(T+4) .. 4 + c*(T+4) + T` surrounded by 4 zero rows.
    /// Uses single-quantize fused multi-tap path in dot7 mode, or L2-tiled contiguous GEMM taps otherwise.
    fn forward_k7_padded(&self, x: &[f32], y: &mut [f32], c: usize, t: usize, d: usize, acc_out: bool,
                         tmp: &mut Vec<f32>) {
        debug_assert_eq!(self.taps.len(), 7);
        #[cfg(not(target_arch = "wasm32"))]
        if crate::qgemm::dot7()
            && crate::qgemm::forward_conv_k7_q7(x, c, t, d, PAD_SEP, &self.taps, y, acc_out)
        {
            return;
        }
        let m_tot = c * (t + PAD_SEP) - PAD_SEP;
        let tile = if d <= 320 { CONV_TILE_ROWS * 2 } else { CONV_TILE_ROWS };
        let mut r0 = 0;
        while r0 < m_tot {
            let mb = tile.min(m_tot - r0);
            let y_slice = &mut y[(PAD_SEP + r0) * d..(PAD_SEP + r0 + mb) * d];
            for (kk, tap) in self.taps.iter().enumerate() {
                let x_off = (1 + kk + r0) * d;
                tap.forward_par(&x[x_off..], d, mb, y_slice, d, acc_out || kk > 0, tmp);
            }
            r0 += mb;
        }
    }

    /// `Conv1d(d_in -> d_out, k=4, s=2, p=1)` from `[C, T_in + 4, d_in]` (clean zero pad rows) to padded
    /// `y [C, T_out + 4, d_out]`. Uses fused single-quantize direct-write path in dot7 mode.
    #[allow(clippy::too_many_arguments)]
    fn forward_down_k4(&self, x: &[f32], tmp_out: &mut [f32], y: &mut [f32], c: usize, t_in: usize, d_in: usize,
                       d_out: usize, tmp: &mut Vec<f32>) {
        debug_assert_eq!(self.taps.len(), 4);
        debug_assert_eq!(t_in % 2, 0);
        #[cfg(not(target_arch = "wasm32"))]
        if crate::qgemm::dot7()
            && crate::qgemm::forward_down_k4_q7(x, c, t_in, d_in, d_out, PAD_SEP, &self.taps, y)
        {
            return;
        }
        let t_out = t_in / 2;
        let m_out = c * (t_out + 2) - 2;
        let tile = CONV_TILE_ROWS;
        let mut r0 = 0;
        while r0 < m_out {
            let mb = tile.min(m_out - r0);
            let y_slice = &mut tmp_out[r0 * d_out..(r0 + mb) * d_out];
            for (kk, tap) in self.taps.iter().enumerate() {
                let x_off = (3 + kk + 2 * r0) * d_in;
                tap.forward_par(&x[x_off..], 2 * d_in, mb, y_slice, d_out, kk > 0, tmp);
            }
            r0 += mb;
        }
        // Pack valid [C, T_out, d_out] into padded [C, T_out + 4, d_out] and clear separators.
        let stride_out = t_out + PAD_SEP;
        let yp = SyncPtr::new(y);
        par::par_for(c, &|ci| {
            let src = &tmp_out[ci * (t_out + 2) * d_out..(ci * (t_out + 2) + t_out) * d_out];
            let dst_base = (PAD_SEP + ci * stride_out) * d_out;
            // SAFETY: each channel owns its disjoint slice in `y`
            unsafe {
                yp.slice(dst_base, dst_base + t_out * d_out).copy_from_slice(src);
                // zero separator before channel ci
                yp.slice(ci * stride_out * d_out, dst_base).fill(0.0);
            }
        });
        // zero trailing separator after last channel
        let tail = (PAD_SEP + c * stride_out - PAD_SEP) * d_out;
        y[tail..tail + PAD_SEP * d_out].fill(0.0);
    }
}

struct ElectrodePe {
    pe_table: Vec<f32>,
    fc1: Linear,
    fc2: Linear,
    unk: Vec<f32>,
    freqs: Vec<f32>,
    dim: usize,
    hidden: usize,
}

impl ElectrodePe {
    fn load(l: &Store, prefix: &str, table_name: &str, v: usize, dim: usize, nf: usize, hidden: usize)
            -> Result<ElectrodePe, Error> {
        Ok(ElectrodePe {
            pe_table: l.vec(table_name, &[v, dim])?,
            fc1: l.lin(&format!("{prefix}.fc1"), true, hidden, 6 + 12 * nf)?,
            fc2: l.lin(&format!("{prefix}.fc2"), true, dim, hidden)?,
            unk: l.vec(&format!("{prefix}.unk"), &[dim])?,
            freqs: l.vec(&format!("{prefix}.freqs"), &[nf])?,
            dim,
            hidden,
        })
    }

    fn bytes(&self) -> usize {
        self.fc1.bytes() + self.fc2.bytes() + 4 * (self.pe_table.len() + self.unk.len() + self.freqs.len())
    }

    fn pe_of_coords(&self, co: &[f32], out: &mut [f32]) {
        let nf = self.freqs.len();
        let mut c = [0f32; 6];
        let mut asum = 0f32;
        for i in 0..6 {
            let v = if co[i].is_nan() { 0.0 } else { co[i] };
            c[i] = v;
            asum += v.abs();
        }
        if asum == 0.0 {
            out.copy_from_slice(&self.unk);
            return;
        }
        let mut feat = vec![0f32; 6 + 12 * nf];
        feat[..6].copy_from_slice(&c);
        for i in 0..6 {
            for f in 0..nf {
                let a = c[i] * self.freqs[f];
                feat[6 + i * nf + f] = (a as f64).sin() as f32;
                feat[6 + 6 * nf + i * nf + f] = (a as f64).cos() as f32;
            }
        }
        let mut h = vec![0f32; self.hidden];
        let mut tmp = Vec::new();
        self.fc1.forward(&feat, feat.len(), 1, &mut h, self.hidden, false, &mut tmp);
        kernels::gelu_slice(&mut h);
        self.fc2.forward(&h, self.hidden, 1, out, self.dim, false, &mut tmp);
    }

    fn fill(&self, ch: &[u32], coords: Option<&[f32]>, out: &mut [f32]) {
        let d = self.dim;
        for (ci, &id) in ch.iter().enumerate() {
            let dst = &mut out[ci * d..(ci + 1) * d];
            match coords {
                Some(co) => self.pe_of_coords(&co[ci * 6..ci * 6 + 6], dst),
                None => dst.copy_from_slice(&self.pe_table[id as usize * d..(id as usize + 1) * d]),
            }
        }
    }
}

struct SpatialAttn {
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    norm: Vec<f32>,
    ch_pe: ElectrodePe,
    qkv: Linear,
    qn: Vec<f32>,
    kn: Vec<f32>,
    proj: Linear,
    pair_fc1: Linear,
    pair_fc2: Linear,
    pair_hidden: usize,
}

impl SpatialAttn {
    fn load(l: &Store, prefix: &str, pe_tbl: &str, v: usize, dim: usize, n_heads: usize, pe_freqs: usize,
            pe_hidden: usize, pair_hidden: usize) -> Result<SpatialAttn, Error> {
        let hd = dim / n_heads;
        Ok(SpatialAttn {
            dim,
            n_heads,
            head_dim: hd,
            norm: l.vec(&format!("{prefix}.norm.weight"), &[dim])?,
            ch_pe: ElectrodePe::load(l, &format!("{prefix}.ch_pe"), pe_tbl, v, dim, pe_freqs, pe_hidden)?,
            qkv: role(l.lin(&format!("{prefix}.qkv"), false, 3 * dim, dim)?, 1),
            qn: l.vec(&format!("{prefix}.q_norm.weight"), &[hd])?,
            kn: l.vec(&format!("{prefix}.k_norm.weight"), &[hd])?,
            proj: role(l.lin(&format!("{prefix}.proj"), false, dim, dim)?, 2),
            pair_fc1: l.lin(&format!("{prefix}.pair_fc1"), true, pair_hidden, 4)?,
            pair_fc2: l.lin(&format!("{prefix}.pair_fc2"), false, n_heads, pair_hidden)?,
            pair_hidden,
        })
    }

    fn bytes(&self) -> usize {
        self.ch_pe.bytes()
            + self.qkv.bytes()
            + self.proj.bytes()
            + self.pair_fc1.bytes()
            + self.pair_fc2.bytes()
            + 4 * (self.norm.len() + self.qn.len() + self.kn.len())
    }

    /// Precompute pairwise attention bias `[n_heads, C, C]` from `pair_geo [C * C, 4]`.
    fn compute_pair_bias(&self, pair_geo: &[f32], c: usize, out_hcc: &mut Vec<f32>) {
        let cc = c * c;
        let ph = self.pair_hidden;
        let nh = self.n_heads;
        let mut h = vec![0f32; cc * ph];
        let mut b_cch = vec![0f32; cc * nh];
        let mut tmp = Vec::new();
        self.pair_fc1.forward(pair_geo, 4, cc, &mut h, ph, false, &mut tmp);
        kernels::silu_slice(&mut h);
        self.pair_fc2.forward(&h, ph, cc, &mut b_cch, nh, false, &mut tmp);
        out_hcc.clear();
        out_hcc.resize(nh * cc, 0.0);
        for ij in 0..cc {
            for hh in 0..nh {
                out_hcc[hh * cc + ij] = b_cch[ij * nh + hh];
            }
        }
    }

    /// Run `CoordSpatialAttn` in-place on `h [C, T + 4, D]`, reusing scratch `u_tcd`, `qkv`, `att`, `pe`.
    #[allow(clippy::too_many_arguments)]
    fn forward(&self, h: &mut [f32], c: usize, t: usize, ch: &[u32], coords: Option<&[f32]>, pair_geo: &[f32],
               eps: f32, pe_buf: &mut [f32], u_tcd: &mut [f32], qkv: &mut [f32], att: &mut [f32],
               pair_bias: &mut Vec<f32>, tmp: &mut Vec<f32>) {
        let (d, nh, hd) = (self.dim, self.n_heads, self.head_dim);
        let tc = t * c;
        let stride = t + PAD_SEP;

        self.ch_pe.fill(ch, coords, &mut pe_buf[..c * d]);
        self.compute_pair_bias(pair_geo, c, pair_bias);

        // 1 + 2. Fused transpose + PE + RMSNorm + quantize7 -> QKV (skips u_tcd DRAM traffic in dot7 mode!)
        #[cfg(not(target_arch = "wasm32"))]
        let did_fused_qkv = crate::qgemm_opt::forward_spatial_qkv_q7(
            h, c, t, d, PAD_SEP, &pe_buf[..c * d], &self.norm, eps, &self.qkv, &mut qkv[..tc * 3 * d],
        );
        #[cfg(target_arch = "wasm32")]
        let did_fused_qkv = false;

        if !did_fused_qkv {
            let up = SyncPtr::new(&mut u_tcd[..tc * d]);
            let norm = &self.norm;
            let pe = &pe_buf[..c * d];
            let pieces = (4 * par::threads()).min(t).max(1);
            par::par_for(pieces, &|pi| {
                let (t0, t1) = (pi * t / pieces, (pi + 1) * t / pieces);
                for ti in t0..t1 {
                    for ci in 0..c {
                        let pr = &pe[ci * d..(ci + 1) * d];
                        let h_base = (PAD_SEP + ci * stride) * d;
                        let src = &h[h_base + ti * d..h_base + (ti + 1) * d];
                        // SAFETY: each piece owns disjoint ti ranges in u_tcd
                        let dst = unsafe { up.slice((ti * c + ci) * d, (ti * c + ci + 1) * d) };
                        let mut ss = 0f32;
                        for k in 0..d {
                            let v = src[k] + pr[k];
                            dst[k] = v;
                            ss += v * v;
                        }
                        let inv = 1.0 / (ss / d as f32 + eps).sqrt();
                        for k in 0..d {
                            dst[k] = dst[k] * inv * norm[k];
                        }
                    }
                }
            });
            self.qkv.forward_par(&u_tcd[..tc * d], d, tc, &mut qkv[..tc * 3 * d], 3 * d, false, tmp);
        }

        // 3. Per-timestep cross-electrode attention over C channels (parallel over t, L1-packed Q/K/V per head)
        {
            let qscale = 1.0 / (hd as f32).sqrt();
            let mut qn_scaled = [0f32; 256];
            debug_assert!(hd <= 256);
            for j in 0..hd {
                qn_scaled[j] = self.qn[j] * qscale;
            }
            let qns = &qn_scaled[..hd];
            let kn = &self.kn;
            let qp = SyncPtr::new(&mut qkv[..tc * 3 * d]);
            let ap = SyncPtr::new(&mut att[..tc * d]);
            let pb = &pair_bias[..nh * c * c];
            let step = t.div_ceil(4 * par::threads()).max(4);
            let pieces = t.div_ceil(step);
            par::par_for(pieces, &|pi| {
                let (t0, t1) = (pi * step, ((pi + 1) * step).min(t));
                scratch::with(|sc| {
                    grow(&mut sc.sc, c);
                    grow(&mut sc.kp, 3 * c * hd);
                    let scores = &mut sc.sc[..c];
                    let (q_loc, kv_loc) = sc.kp[..3 * c * hd].split_at_mut(c * hd);
                    let (k_loc, v_loc) = kv_loc.split_at_mut(c * hd);
                    for ti in t0..t1 {
                        // SAFETY: timestep ti owns its [C, 3D] qkv and [C, D] att slices
                        let qt = unsafe { qp.slice(ti * c * 3 * d, (ti + 1) * c * 3 * d) };
                        let at = unsafe { ap.slice(ti * c * d, (ti + 1) * c * d) };
                        for hh in 0..nh {
                            // Pack contiguous Q, K (with QK-RMSNorm + qscale fused), and V for this head into L1!
                            for ci in 0..c {
                                let row = &qt[ci * 3 * d..(ci + 1) * 3 * d];
                                let qd = &mut q_loc[ci * hd..(ci + 1) * hd];
                                kernels::rms_norm_row(&row[hh * hd..(hh + 1) * hd], qd, qns, eps);
                                let kd = &mut k_loc[ci * hd..(ci + 1) * hd];
                                kernels::rms_norm_row(&row[d + hh * hd..d + (hh + 1) * hd], kd, kn, eps);
                                v_loc[ci * hd..(ci + 1) * hd].copy_from_slice(&row[2 * d + hh * hd..2 * d + (hh + 1) * hd]);
                            }
                            let b_h = &pb[hh * c * c..(hh + 1) * c * c];
                            for qi in 0..c {
                                let qv = &q_loc[qi * hd..(qi + 1) * hd];
                                let br = &b_h[qi * c..(qi + 1) * c];
                                for ki in 0..c {
                                    let kv = &k_loc[ki * hd..(ki + 1) * hd];
                                    scores[ki] = br[ki] + kernels::dot_f32(qv, kv);
                                }
                                kernels::softmax_row(scores);
                                let out_h = &mut at[qi * d + hh * hd..qi * d + (hh + 1) * hd];
                                out_h.fill(0.0);
                                for vi in 0..c {
                                    let w = scores[vi];
                                    let vv = &v_loc[vi * hd..(vi + 1) * hd];
                                    for j in 0..hd {
                                        out_h[j] += w * vv[j];
                                    }
                                }
                            }
                        }
                    }
                });
            });
        }

        // 4. Batched output projection [T * C, D] -> [T * C, D] (into u_tcd)
        self.proj.forward_par(&att[..tc * d], d, tc, &mut u_tcd[..tc * d], d, false, tmp);

        // 5. Fused transpose [T, C, D] -> [C, T, D] + residual add into h (parallel over contiguous t-blocks)
        {
            let hp = SyncPtr::new(h);
            let u = &u_tcd[..tc * d];
            let pieces = (4 * par::threads()).min(t).max(1);
            par::par_for(pieces, &|pi| {
                let (t0, t1) = (pi * t / pieces, (pi + 1) * t / pieces);
                for ti in t0..t1 {
                    for ci in 0..c {
                        let src = &u[(ti * c + ci) * d..(ti * c + ci + 1) * d];
                        let h_off = (PAD_SEP + ci * stride + ti) * d;
                        // SAFETY: each piece owns disjoint ti ranges for every ci
                        let dst = unsafe { hp.slice(h_off, h_off + d) };
                        for k in 0..d {
                            dst[k] += src[k];
                        }
                    }
                }
            });
        }
    }
}

struct GeoBlock {
    dim: usize,
    gn_groups: usize,
    gn1_w: Vec<f32>,
    gn1_b: Vec<f32>,
    conv1: Conv1dTaps,
    gn2_w: Vec<f32>,
    gn2_b: Vec<f32>,
    conv2: Conv1dTaps,
    spatial: Option<SpatialAttn>,
}

impl GeoBlock {
    #[allow(clippy::too_many_arguments)]
    fn load(l: &Store, prefix: &str, dim: usize, gn_groups: usize, spatial_cfg: Option<(&str, usize, usize, usize, usize)>,
            vocab_len: usize) -> Result<GeoBlock, Error> {
        let spatial = match spatial_cfg {
            Some((pe_tbl, nh, pe_freqs, pe_hid, pair_hid)) => Some(SpatialAttn::load(
                l, &format!("{prefix}.spatial"), pe_tbl, vocab_len, dim, nh, pe_freqs, pe_hid, pair_hid,
            )?),
            None => None,
        };
        Ok(GeoBlock {
            dim,
            gn_groups,
            gn1_w: l.vec(&format!("{prefix}.gn1.weight"), &[dim])?,
            gn1_b: l.vec(&format!("{prefix}.gn1.bias"), &[dim])?,
            conv1: Conv1dTaps::load(l, &format!("{prefix}.conv1"), dim, dim, 7, 16)?,
            gn2_w: l.vec(&format!("{prefix}.gn2.weight"), &[dim])?,
            gn2_b: l.vec(&format!("{prefix}.gn2.bias"), &[dim])?,
            conv2: Conv1dTaps::load(l, &format!("{prefix}.conv2"), dim, dim, 7, 16)?,
            spatial,
        })
    }

    fn bytes(&self) -> usize {
        self.conv1.bytes()
            + self.conv2.bytes()
            + self.spatial.as_ref().map(|s| s.bytes()).unwrap_or(0)
            + 4 * (self.gn1_w.len() + self.gn1_b.len() + self.gn2_w.len() + self.gn2_b.len())
    }
}

struct MainBlock {
    n1: Vec<f32>,
    n2: Vec<f32>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    qkv: Linear,
    proj: Linear,
    up: Linear,
    down: Linear,
}

/// The `PEEGFlow` encoder + global bottleneck Transformer, weights packed for the kernels.
pub struct EncoderFlow {
    pub meta: MetaFlow,
    // in_conv: [d0, 7] + bias [d0]
    in_conv_w: Vec<f32>,
    in_conv_b: Vec<f32>,
    // 4-stage encoder + 3 downsamplers
    enc0: GeoBlock,
    down0: Conv1dTaps,
    enc1: GeoBlock,
    down1: Conv1dTaps,
    enc2: GeoBlock,
    down2: Conv1dTaps,
    enc3: GeoBlock,
    // bottleneck conditioning (t_eval folded into scale & bias)
    main_scale: Vec<f32>,
    main_bias: Vec<f32>,
    ch_pe: ElectrodePe,
    pub coord_table: Vec<f32>,
    // main Transformer
    rope_inv: Vec<f32>,
    blocks: Vec<MainBlock>,
    norm: Vec<f32>,
    // optional multi-scale skip projection (folded with tanh(ms_gate))
    ms_proj: Option<Linear>,
}

/// Optional intermediate captures for equivalence debugging.
#[derive(Default, Debug)]
pub struct TraceFlow {
    pub h0: Vec<f32>,
    pub h1: Vec<f32>,
    pub h2: Vec<f32>,
    pub h3: Vec<f32>,
    pub z_main: Vec<f32>,
}

/// Phase profiler (identical API to `model_v2`).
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
    fn new() -> Clock { Clock }
    fn lap(&mut self, _: &'static str) {}
}

/// Reusable working buffers for one `(C, T)` shape.
#[derive(Default)]
pub struct WorkFlow {
    shape: (usize, usize),
    y_in: Vec<f32>,
    // 3 reusable U-Net buffers sized to max stage elements [C, T_stage + 4, d_stage]
    h: Vec<f32>,
    u: Vec<f32>,
    v: Vec<f32>,
    // spatial attention / main Transformer scratch
    qkv: Vec<f32>,
    att: Vec<f32>,
    z: Vec<f32>,
    hn: Vec<f32>,
    mlp: Vec<f32>,
    gated: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    pe: Vec<f32>,
    coords: Vec<f32>,
    pair_geo: Vec<f32>,
    pair_bias: Vec<f32>,
    ms_buf: Vec<f32>,
    tmp: Vec<f32>,
}

impl WorkFlow {
    pub fn bytes(&self) -> usize {
        4 * [&self.y_in, &self.h, &self.u, &self.v, &self.qkv, &self.att, &self.z, &self.hn, &self.mlp, &self.gated,
             &self.cos, &self.sin, &self.pe, &self.coords, &self.pair_geo, &self.pair_bias, &self.ms_buf, &self.tmp]
            .iter()
            .map(|v| v.capacity())
            .sum::<usize>()
            + crate::scratch::with(|s| s.bytes())
    }

    fn ensure(&mut self, m: &MetaFlow, c: usize, t_orig: usize) {
        if self.shape == (c, t_orig) {
            return;
        }
        self.shape = (c, t_orig);
        let t0 = m.t_pad(t_orig);
        let [d0, d1, d2, _d3] = m.stage_dims;
        let ts = [t0, t0 / 2, t0 / 4, t0 / 8];
        let tb = ts[3];
        let n = c * tb;
        let (dm, hm, hd) = (m.d_main, m.mlp_hidden, m.head_dim);

        let max_stage = (0..4)
            .map(|s| (PAD_SEP + c * (ts[s] + PAD_SEP)) * m.stage_dims[s])
            .max()
            .unwrap();
        let max_sp_tc_d = (1..4).map(|s| c * ts[s] * m.stage_dims[s]).max().unwrap();
        let max_qkv = (3 * max_sp_tc_d).max(n * 3 * dm);
        let max_att = max_sp_tc_d.max(n * dm);

        let rs = |v: &mut Vec<f32>, len: usize| {
            v.clear();
            v.resize(len, 0.0);
        };
        rs(&mut self.y_in, c * t0);
        rs(&mut self.h, max_stage);
        rs(&mut self.u, max_stage);
        rs(&mut self.v, max_stage);
        rs(&mut self.qkv, max_qkv);
        rs(&mut self.att, max_att);
        rs(&mut self.z, n * dm);
        rs(&mut self.hn, n * dm);
        let mr = n.min(MLP_ROWS);
        rs(&mut self.mlp, mr * 2 * hm);
        rs(&mut self.gated, mr * hm);
        rs(&mut self.cos, tb * hd / 2);
        rs(&mut self.sin, tb * hd / 2);
        rs(&mut self.pe, c * dm);
        rs(&mut self.coords, c * 6);
        rs(&mut self.pair_geo, c * c * 4);
        rs(&mut self.tmp, kernels::KC * NR);
        if m.has_ms_skip {
            rs(&mut self.ms_buf, n * (d0 + d1 + d2));
        } else {
            self.ms_buf.clear();
        }
    }
}

/// Compute `pairwise_electrode_features` `[C, C, 4]` matching `peeg_flow.py:L63-L86`.
fn pairwise_electrode_features(coords: &[f32], c: usize, out: &mut [f32]) {
    let mut clean = vec![0f32; c * 6];
    let mut valid = vec![false; c];
    for i in 0..c {
        let mut s = 0f32;
        for k in 0..6 {
            let v = coords[i * 6 + k];
            let v = if v.is_nan() { 0.0 } else { v };
            clean[i * 6 + k] = v;
            s += v.abs();
        }
        valid[i] = s > 0.0;
    }
    for i in 0..c {
        let ci = &clean[i * 6..i * 6 + 6];
        for j in 0..c {
            let dst = &mut out[(i * c + j) * 4..(i * c + j + 1) * 4];
            if !(valid[i] && valid[j]) {
                dst.fill(0.0);
                continue;
            }
            let cj = &clean[j * 6..j * 6 + 6];
            let (dx, dy, dz) = (ci[0] - cj[0], ci[1] - cj[1], ci[2] - cj[2]);
            let d_mid = (dx * dx + dy * dy + dz * dz + 1e-8).sqrt();
            let dot_mid = ci[0] * cj[0] + ci[1] * cj[1] + ci[2] * cj[2];
            let (mx, my, mz) = (ci[0] + cj[0], ci[1] - cj[1], ci[2] - cj[2]);
            let d_mirror = (mx * mx + my * my + mz * mz + 1e-8).sqrt();
            let (fx, fy, fz) = (ci[3] - cj[3], ci[4] - cj[4], ci[5] - cj[5]);
            let d_diff = (fx * fx + fy * fy + fz * fz + 1e-8).sqrt();
            dst[0] = d_mid;
            dst[1] = dot_mid;
            dst[2] = d_mirror;
            dst[3] = d_diff;
        }
    }
}

/// Single-pass `f64 (sum, sumsq)` GroupNorm + SiLU from valid rows of `x [C, T + 4, D]` into `y [C, T + 4, D]`,
/// zeroing all separator rows of `y` in a single `par_for(c)` so `xr` stays hot in L2!
#[allow(clippy::too_many_arguments)]
fn group_norm_silu_padded(x: &[f32], y: &mut [f32], c: usize, t: usize, d: usize, groups: usize, w: &[f32],
                          b: &[f32], eps: f32) {
    let stride = t + PAD_SEP;
    let cg = d / groups;
    let cnt = (t * cg) as f64;
    let yp = SyncPtr::new(y);
    par::par_for(c, &|ci| {
        let valid_off = (PAD_SEP + ci * stride) * d;
        let sep_off = ci * stride * d;
        let xr = &x[valid_off..valid_off + t * d];
        let yr = unsafe { yp.slice(valid_off, valid_off + t * d) };
        unsafe { yp.slice(sep_off, valid_off).fill(0.0) };

        let mut sums = [0f64; 8];
        let mut sumsq = [0f64; 8];
        debug_assert!(groups <= 8);
        for ti in 0..t {
            let row = &xr[ti * d..(ti + 1) * d];
            for gi in 0..groups {
                let (mut s, mut q2) = (0f32, 0f32);
                let base = gi * cg;
                for k in 0..cg {
                    let v = row[base + k];
                    s += v;
                    q2 += v * v;
                }
                sums[gi] += s as f64;
                sumsq[gi] += q2 as f64;
            }
        }
        let mut alpha = [0f32; 2048];
        let mut beta = [0f32; 2048];
        debug_assert!(d <= 2048);
        for gi in 0..groups {
            let mu = sums[gi] / cnt;
            let var = (sumsq[gi] / cnt - mu * mu).max(0.0);
            let inv = (1.0 / (var + eps as f64).sqrt()) as f32;
            let mu32 = mu as f32;
            let base = gi * cg;
            for k in 0..cg {
                let idx = base + k;
                let a = inv * w[idx];
                alpha[idx] = a;
                beta[idx] = b[idx] - mu32 * a;
            }
        }
        for ti in 0..t {
            let srow = &xr[ti * d..(ti + 1) * d];
            let drow = &mut yr[ti * d..(ti + 1) * d];
            for k in 0..d {
                drow[k] = srow[k] * alpha[k] + beta[k];
            }
            kernels::silu_slice(drow);
        }
    });
    let tail = (PAD_SEP + c * stride - PAD_SEP) * d;
    y[tail..tail + PAD_SEP * d].fill(0.0);
}

fn zero_separators(buf: &mut [f32], c: usize, t: usize, d: usize) {
    let stride = t + PAD_SEP;
    for ci in 0..=c {
        let off = ci * stride * d;
        buf[off..off + PAD_SEP * d].fill(0.0);
    }
}

/// Pool valid `[C, T_stage, D]` in padded buffer `h` down to `[C, T_b, D]` and scatter into `ms_buf` at dim offset.
fn pool_stage_into_ms(h: &[f32], c: usize, t_stage: usize, d_stage: usize, tb: usize, ms_buf: &mut [f32],
                      ms_dim: usize, d_off: usize) {
    let stride = t_stage + PAD_SEP;
    for ci in 0..c {
        let h_base = (PAD_SEP + ci * stride) * d_stage;
        for b in 0..tb {
            let lo = b * t_stage / tb;
            let hi = ((b + 1) * t_stage).div_ceil(tb);
            let inv = 1.0 / (hi - lo) as f32;
            let dst = &mut ms_buf[(ci * tb + b) * ms_dim + d_off..(ci * tb + b) * ms_dim + d_off + d_stage];
            dst.fill(0.0);
            for q in lo..hi {
                let row = &h[h_base + q * d_stage..h_base + (q + 1) * d_stage];
                for k in 0..d_stage {
                    dst[k] += row[k];
                }
            }
            for v in dst.iter_mut() {
                *v *= inv;
            }
        }
    }
}

fn copy_valid(h: &[f32], c: usize, t: usize, d: usize, dst: &mut Vec<f32>) {
    dst.clear();
    dst.resize(c * t * d, 0.0);
    let stride = t + PAD_SEP;
    for ci in 0..c {
        let src = &h[(PAD_SEP + ci * stride) * d..(PAD_SEP + ci * stride + t) * d];
        dst[ci * t * d..(ci + 1) * t * d].copy_from_slice(src);
    }
}

impl EncoderFlow {
    pub fn from_store(l: &Store, meta_json: &str) -> Result<EncoderFlow, Error> {
        let meta = MetaFlow::parse(meta_json)?;
        let m = &meta;
        let [d0, d1, d2, d3] = m.stage_dims;
        let (d, hm, hd) = (m.d_main, m.mlp_hidden, m.head_dim);
        if d3 != d || m.n_heads * hd != d || hd % 2 != 0 {
            return Err(Error::Format("meta: inconsistent peeg_flow dimensions".into()));
        }
        let v = m.vocab.len();

        let enc0 = GeoBlock::load(l, "enc0", d0, m.gn_groups[0], None, v)?;
        let down0 = Conv1dTaps::load(l, "down0", d1, d0, 4, 16)?;
        let enc1 = GeoBlock::load(
            l, "enc1", d1, m.gn_groups[1],
            Some(("enc1.spatial.pe_table", m.spatial_heads[0], m.pe_freqs, m.pe_hidden_spatial[0], m.pair_hidden[0])),
            v,
        )?;
        let down1 = Conv1dTaps::load(l, "down1", d2, d1, 4, 16)?;
        let enc2 = GeoBlock::load(
            l, "enc2", d2, m.gn_groups[2],
            Some(("enc2.spatial.pe_table", m.spatial_heads[1], m.pe_freqs, m.pe_hidden_spatial[1], m.pair_hidden[1])),
            v,
        )?;
        let down2 = Conv1dTaps::load(l, "down2", d3, d2, 4, 16)?;
        let enc3 = GeoBlock::load(
            l, "enc3", d3, m.gn_groups[3],
            Some(("enc3.spatial.pe_table", m.spatial_heads[2], m.pe_freqs, m.pe_hidden_spatial[2], m.pair_hidden[2])),
            v,
        )?;

        let mut blocks = Vec::with_capacity(m.main_depth);
        for i in 0..m.main_depth {
            let p = format!("main.blocks.{i}");
            blocks.push(MainBlock {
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
        let ms_proj = if m.has_ms_skip {
            Some(l.lin("ms_proj", false, d, d0 + d1 + d2)?)
        } else {
            None
        };

        Ok(EncoderFlow {
            in_conv_w: l.vec("in_conv.weight", &[d0, 7])?,
            in_conv_b: l.vec("in_conv.bias", &[d0])?,
            enc0,
            down0,
            enc1,
            down1,
            enc2,
            down2,
            enc3,
            main_scale: l.vec("main_scale", &[d])?,
            main_bias: l.vec("main_bias", &[d])?,
            ch_pe: ElectrodePe::load(l, "ch_pe", "pe_table", v, d, m.pe_freqs, m.pe_hidden_main)?,
            coord_table: l.vec("coord_table", &[v, 6])?,
            rope_inv: l.vec("rope_inv", &[hd / 2])?,
            blocks,
            norm: l.vec("main.norm.weight", &[d])?,
            ms_proj,
            meta,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        let mut b = 4 * (self.in_conv_w.len() + self.in_conv_b.len() + self.main_scale.len() + self.main_bias.len()
            + self.coord_table.len() + self.rope_inv.len() + self.norm.len());
        b += self.enc0.bytes() + self.down0.bytes() + self.enc1.bytes() + self.down1.bytes()
            + self.enc2.bytes() + self.down2.bytes() + self.enc3.bytes() + self.ch_pe.bytes();
        if let Some(mp) = &self.ms_proj {
            b += mp.bytes();
        }
        for k in &self.blocks {
            b += 4 * (k.n1.len() + k.n2.len() + k.qn.len() + k.kn.len())
                + k.qkv.bytes() + k.proj.bytes() + k.up.bytes() + k.down.bytes();
        }
        b
    }

    pub fn flops(&self, c: usize, t_orig: usize) -> f64 {
        let m = &self.meta;
        let t0 = m.t_pad(t_orig) as f64;
        let cf = c as f64;
        let [d0, d1, d2, d3] = m.stage_dims.map(|v| v as f64);
        let ts = [t0, t0 / 2.0, t0 / 4.0, t0 / 8.0];
        let ds = [d0, d1, d2, d3];

        let mut macs = cf * t0 * 7.0 * d0; // in_conv
        for s in 0..4 {
            // 2 x Conv1d(d, d, k=7)
            macs += 2.0 * cf * ts[s] * 7.0 * ds[s] * ds[s];
            // CoordSpatialAttn (stages 1, 2, 3)
            if s > 0 {
                macs += cf * ts[s] * 4.0 * ds[s] * ds[s] + 2.0 * ts[s] * cf * cf * ds[s];
            }
            // downsampler (stages 0, 1, 2)
            if s < 3 {
                macs += cf * ts[s + 1] * 4.0 * ds[s] * ds[s + 1];
            }
        }
        let tb = ts[3];
        let n = cf * tb;
        let (d, hm) = (m.d_main as f64, m.mlp_hidden as f64);
        for i in 0..m.main_depth {
            let keys = if m.alt_full && i % 2 == 0 { tb } else { n };
            macs += n * (4.0 * d * d + 3.0 * d * hm) + 2.0 * n * keys * d;
        }
        2.0 * macs
    }

    /// Embeddings of one window from channel ids: x [C * T] (200 Hz, 100 uV units), ch [C] ->
    /// out [(C + 1) * D]: per-channel rows, then pooled row.
    pub fn embed(&self, x: &[f32], ch: &[u32], t: usize, work: &mut WorkFlow, out: &mut [f32]) -> Result<(), Error> {
        self.embed_trace(x, ch, None, t, work, out, None)
    }

    /// Explicit 6D electrode coordinates [C * 6] instead of vocabulary ids.
    pub fn embed_coords(&self, x: &[f32], coords: &[f32], t: usize, work: &mut WorkFlow, out: &mut [f32])
                        -> Result<(), Error> {
        let c = coords.len() / 6;
        let ch = vec![0u32; c];
        self.embed_trace(x, &ch, Some(coords), t, work, out, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_trace(&self, x: &[f32], ch: &[u32], coords: Option<&[f32]>, t_orig: usize, work: &mut WorkFlow,
                       out: &mut [f32], mut trace: Option<&mut TraceFlow>) -> Result<(), Error> {
        let m = &self.meta;
        let c = ch.len();
        let (dm, hm, hd) = (m.d_main, m.mlp_hidden, m.head_dim);
        if c == 0 || x.len() != c * t_orig {
            return Err(Error::Input(format!("x has {} values, expected C * T = {c} * {t_orig}", x.len())));
        }
        if t_orig == 0 {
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
        work.ensure(m, c, t_orig);
        let w = work;
        let t0 = m.t_pad(t_orig);
        let pad = t0 - t_orig;
        let [d0, d1, d2, d3] = m.stage_dims;
        let (t1, t2, tb) = (t0 / 2, t0 / 4, t0 / 8);
        let n = c * tb;
        let eps = m.norm_eps;
        let mut clk = Clock::new();

        // 1. encode_waveform + reflect/zero pad to multiple of 8
        let inv_scale = if m.flow_knee > 0.0 {
            1.0 / (m.flow_scale * m.flow_knee)
        } else {
            1.0 / m.flow_scale
        };
        for ci in 0..c {
            let src = &x[ci * t_orig..(ci + 1) * t_orig];
            let dst = &mut w.y_in[ci * t0..(ci + 1) * t0];
            for i in 0..t_orig {
                let xc = src[i].clamp(-m.input_clip, m.input_clip);
                dst[i] = if m.flow_knee > 0.0 {
                    m.flow_knee * ((xc * inv_scale) as f64).asinh() as f32
                } else {
                    xc * inv_scale
                };
            }
            if pad > 0 {
                if t_orig > pad {
                    for i in 0..pad {
                        dst[t_orig + i] = dst[t_orig - 2 - i];
                    }
                } else {
                    dst[t_orig..t0].fill(0.0);
                }
            }
        }

        // 2. Resolve coordinates & pairwise electrode features once per window
        match coords {
            Some(co) => w.coords[..6 * c].copy_from_slice(co),
            None => {
                for ci in 0..c {
                    let id = ch[ci] as usize;
                    w.coords[ci * 6..(ci + 1) * 6].copy_from_slice(&self.coord_table[id * 6..(id + 1) * 6]);
                }
            }
        }
        pairwise_electrode_features(&w.coords[..6 * c], c, &mut w.pair_geo[..c * c * 4]);

        // 3. in_conv: Conv1d(1 -> d0, k=7, p=3) directly into padded w.h [C, t0 + 4, d0]
        {
            let stride0 = t0 + PAD_SEP;
            let hp = SyncPtr::new(&mut w.h[..(PAD_SEP + c * stride0) * d0]);
            let y_in = &w.y_in;
            let icw = &self.in_conv_w;
            let icb = &self.in_conv_b;
            par::par_for(c, &|ci| {
                let yc = &y_in[ci * t0..(ci + 1) * t0];
                let valid_off = (PAD_SEP + ci * stride0) * d0;
                let sep_off = ci * stride0 * d0;
                // SAFETY: each channel owns its disjoint region
                unsafe { hp.slice(sep_off, valid_off).fill(0.0) };
                let hc = unsafe { hp.slice(valid_off, valid_off + t0 * d0) };
                for ti in 0..t0 {
                    let mut win = [0f32; 7];
                    for k in 0..7 {
                        let p = ti as isize + k as isize - 3;
                        if p >= 0 && (p as usize) < t0 {
                            win[k] = yc[p as usize];
                        }
                    }
                    let row = &mut hc[ti * d0..(ti + 1) * d0];
                    for o in 0..d0 {
                        let wr = &icw[o * 7..o * 7 + 7];
                        row[o] = icb[o] + win[0] * wr[0] + win[1] * wr[1] + win[2] * wr[2] + win[3] * wr[3]
                            + win[4] * wr[4] + win[5] * wr[5] + win[6] * wr[6];
                    }
                }
            });
            let tail = (PAD_SEP + c * stride0 - PAD_SEP) * d0;
            w.h[tail..tail + PAD_SEP * d0].fill(0.0);
        }
        clk.lap("in_conv + coords");

        // Helper closure-style stages: enc0 -> down0 -> enc1 -> down1 -> enc2 -> down2 -> enc3
        let ms_dim = d0 + d1 + d2;
        // --- Stage 0 (200 Hz, d0) ---
        self.run_geoblock(&self.enc0, w, c, t0, ch, coords, eps, &mut clk, "enc0");
        if let Some(tr) = trace.as_deref_mut() {
            copy_valid(&w.h, c, t0, d0, &mut tr.h0);
        }
        if m.has_ms_skip {
            pool_stage_into_ms(&w.h, c, t0, d0, tb, &mut w.ms_buf, ms_dim, 0);
        }
        zero_separators(&mut w.h, c, t0, d0);
        self.down0.forward_down_k4(&w.h, &mut w.v, &mut w.u, c, t0, d0, d1, &mut w.tmp);
        std::mem::swap(&mut w.h, &mut w.u);
        clk.lap("down0");

        // --- Stage 1 (100 Hz, d1) ---
        self.run_geoblock(&self.enc1, w, c, t1, ch, coords, eps, &mut clk, "enc1");
        if let Some(tr) = trace.as_deref_mut() {
            copy_valid(&w.h, c, t1, d1, &mut tr.h1);
        }
        if m.has_ms_skip {
            pool_stage_into_ms(&w.h, c, t1, d1, tb, &mut w.ms_buf, ms_dim, d0);
        }
        zero_separators(&mut w.h, c, t1, d1);
        self.down1.forward_down_k4(&w.h, &mut w.v, &mut w.u, c, t1, d1, d2, &mut w.tmp);
        std::mem::swap(&mut w.h, &mut w.u);
        clk.lap("down1");

        // --- Stage 2 (50 Hz, d2) ---
        self.run_geoblock(&self.enc2, w, c, t2, ch, coords, eps, &mut clk, "enc2");
        if let Some(tr) = trace.as_deref_mut() {
            copy_valid(&w.h, c, t2, d2, &mut tr.h2);
        }
        if m.has_ms_skip {
            pool_stage_into_ms(&w.h, c, t2, d2, tb, &mut w.ms_buf, ms_dim, d0 + d1);
        }
        zero_separators(&mut w.h, c, t2, d2);
        self.down2.forward_down_k4(&w.h, &mut w.v, &mut w.u, c, t2, d2, d3, &mut w.tmp);
        std::mem::swap(&mut w.h, &mut w.u);
        clk.lap("down2");

        // --- Stage 3 (25 Hz, d3 = dm) ---
        self.run_geoblock(&self.enc3, w, c, tb, ch, coords, eps, &mut clk, "enc3");
        if let Some(tr) = trace.as_deref_mut() {
            copy_valid(&w.h, c, tb, d3, &mut tr.h3);
        }

        // 4. Prepare bottleneck tokens z [C * T_b, D]: h3 * main_scale + main_bias + ch_pe
        self.ch_pe.fill(ch, coords, &mut w.pe[..c * dm]);
        {
            let stride_b = tb + PAD_SEP;
            let zp = SyncPtr::new(&mut w.z[..n * dm]);
            let h = &w.h;
            let pe = &w.pe;
            let ms = &self.main_scale;
            let mb = &self.main_bias;
            par::par_for(c, &|ci| {
                let pr = &pe[ci * dm..(ci + 1) * dm];
                let h_base = (PAD_SEP + ci * stride_b) * dm;
                let zc = unsafe { zp.slice(ci * tb * dm, (ci + 1) * tb * dm) };
                for ti in 0..tb {
                    let src = &h[h_base + ti * dm..h_base + (ti + 1) * dm];
                    let dst = &mut zc[ti * dm..(ti + 1) * dm];
                    for k in 0..dm {
                        dst[k] = src[k] * ms[k] + mb[k] + pr[k];
                    }
                }
            });
        }

        // RoPE tables: (t + 0.5) * 0.8
        let half = hd / 2;
        for ti in 0..tb {
            let pos = (ti as f32 + m.t_offset) * m.t_scale;
            for i in 0..half {
                let ang = pos * self.rope_inv[i];
                w.cos[ti * half + i] = (ang as f64).cos() as f32;
                w.sin[ti * half + i] = (ang as f64).sin() as f32;
            }
        }
        let qscale = 1.0 / (hd as f32).sqrt();
        let step = row_step(n);
        clk.lap("main prep");

        // 5. Global spatiotemporal Transformer bottleneck (`self.main`)
        for (bi, blk) in self.blocks.iter().enumerate() {
            #[cfg(not(target_arch = "wasm32"))]
            let fused_qkv = crate::qgemm_opt::forward_rms_q7(
                &blk.qkv, &w.z[..n * dm], n, &blk.n1, eps, &mut w.qkv[..n * 3 * dm], 3 * dm, false,
            );
            #[cfg(target_arch = "wasm32")]
            let fused_qkv = false;
            if !fused_qkv {
                rms_rows(&w.z[..n * dm], &mut w.hn[..n * dm], dm, &blk.n1, eps, step);
                clk.lap("main norms+rope+gate");
                blk.qkv.forward_par(&w.hn[..n * dm], dm, n, &mut w.qkv[..n * 3 * dm], 3 * dm, false, &mut w.tmp);
            }
            clk.lap("main qkv");
            {
                let mut qn_scaled = [0f32; 256];
                debug_assert!(hd <= 256);
                for j in 0..hd {
                    qn_scaled[j] = blk.qn[j] * qscale;
                }
                let qns = &qn_scaled[..hd];
                let qp = SyncPtr::new(&mut w.qkv[..n * 3 * dm]);
                let (cos, sin) = (&w.cos, &w.sin);
                par_ranges(n, step, &|a, b| {
                    for tok in a..b {
                        let ti = tok % tb;
                        let (cs, sn) = (&cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half]);
                        let row = unsafe { qp.slice(tok * 3 * dm, (tok + 1) * 3 * dm) };
                        for hh in 0..m.n_heads {
                            let q = &mut row[hh * hd..(hh + 1) * hd];
                            kernels::rms_norm_rope_inplace(q, qns, cs, sn, eps);
                            let k = &mut row[dm + hh * hd..dm + (hh + 1) * hd];
                            kernels::rms_norm_rope_inplace(k, &blk.kn, cs, sn, eps);
                        }
                    }
                });
            }
            clk.lap("main norms+rope+gate");
            let within = m.alt_full && bi % 2 == 0;
            kernels::attention_grouped_par(
                &w.qkv[..n * 3 * dm], n, if within { tb } else { n }, dm, m.n_heads, &mut w.att[..n * dm],
            );
            clk.lap(if within { "main attn (channel)" } else { "main attn (full)" });
            blk.proj.forward_par(&w.att[..n * dm], dm, n, &mut w.z[..n * dm], dm, true, &mut w.tmp);
            clk.lap("main proj");
            #[cfg(not(target_arch = "wasm32"))]
            let use_fused_mlp = crate::qgemm::dot7()
                && dm <= 2048
                && hm <= 4096
                && matches!(blk.up.w, kernels::Weights::I8 { .. })
                && matches!(blk.down.w, kernels::Weights::I8 { .. });
            #[cfg(target_arch = "wasm32")]
            let use_fused_mlp = false;
            if !use_fused_mlp {
                rms_rows(&w.z[..n * dm], &mut w.hn[..n * dm], dm, &blk.n2, eps, step);
                clk.lap("main norms+rope+gate");
            }
            let mut i0 = 0;
            while i0 < n {
                let mr = MLP_ROWS.min(n - i0);
                #[cfg(not(target_arch = "wasm32"))]
                if use_fused_mlp {
                    let ok_up = crate::qgemm_opt::forward_rms_q7(
                        &blk.up, &w.z[i0 * dm..(i0 + mr) * dm], mr, &blk.n2, eps,
                        &mut w.mlp[..mr * 2 * hm], 2 * hm, false,
                    );
                    debug_assert!(ok_up);
                    clk.lap("main mlp up");
                    let ok_dn = crate::qgemm_opt::forward_silu_gate_q7(
                        &blk.down, &w.mlp[..mr * 2 * hm], mr, &mut w.z[i0 * dm..], dm, true,
                    );
                    debug_assert!(ok_dn);
                    clk.lap("main mlp down");
                    i0 += mr;
                    continue;
                }
                blk.up.forward_par(&w.hn[i0 * dm..], dm, mr, &mut w.mlp[..mr * 2 * hm], 2 * hm, false, &mut w.tmp);
                clk.lap("main mlp up");
                {
                    let gp = SyncPtr::new(&mut w.gated[..mr * hm]);
                    let mlp = &w.mlp;
                    par_ranges(mr, row_step(mr), &|a, b| {
                        let g = unsafe { gp.slice(a * hm, b * hm) };
                        kernels::silu_gate(&mlp[a * 2 * hm..b * 2 * hm], hm, g);
                    });
                }
                clk.lap("main norms+rope+gate");
                blk.down.forward_par(&w.gated[..mr * hm], hm, mr, &mut w.z[i0 * dm..], dm, true, &mut w.tmp);
                clk.lap("main mlp down");
                i0 += mr;
            }
        }

        // 6. Final RMSNorm
        {
            let zp = SyncPtr::new(&mut w.z[..n * dm]);
            let norm = &self.norm;
            par_ranges(n, step, &|a, b| {
                let rows = unsafe { zp.slice(a * dm, b * dm) };
                for row in rows.chunks_exact_mut(dm) {
                    kernels::rms_norm_inplace(row, norm, eps);
                }
            });
        }
        if let Some(tr) = trace.as_deref_mut() {
            tr.z_main.clear();
            tr.z_main.extend_from_slice(&w.z[..n * dm]);
        }

        // Optional multi-scale skip fusion (only when ms_gate != 0)
        if let Some(mp) = &self.ms_proj {
            mp.forward_par(&w.ms_buf[..n * ms_dim], ms_dim, n, &mut w.z[..n * dm], dm, true, &mut w.tmp);
        }

        // 7. Exact `_pool_to_tokens(feat, T_orig)` (adaptive_avg_pool1d to S) -> per-channel mean -> pooled mean
        let s = m.token_count(t_orig);
        let (per, pooled) = out.split_at_mut(c * dm);
        for ci in 0..c {
            let o = &mut per[ci * dm..(ci + 1) * dm];
            o.fill(0.0);
            if tb == s {
                for ti in 0..tb {
                    let row = &w.z[(ci * tb + ti) * dm..(ci * tb + ti + 1) * dm];
                    for k in 0..dm {
                        o[k] += row[k];
                    }
                }
                for v in o.iter_mut() {
                    *v /= tb as f32;
                }
            } else {
                // Exact PyTorch adaptive_avg_pool1d bin averages, then mean over S tokens
                for bi in 0..s {
                    let lo = bi * tb / s;
                    let hi = ((bi + 1) * tb).div_ceil(s);
                    let w_bin = 1.0 / ((hi - lo) * s) as f32;
                    for q in lo..hi {
                        let row = &w.z[(ci * tb + q) * dm..(ci * tb + q + 1) * dm];
                        for k in 0..dm {
                            o[k] += row[k] * w_bin;
                        }
                    }
                }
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
        clk.lap("final pool");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_geoblock(&self, blk: &GeoBlock, w: &mut WorkFlow, c: usize, t: usize, ch: &[u32],
                    coords: Option<&[f32]>, eps: f32, clk: &mut Clock, tag: &'static str) {
        let d = blk.dim;
        let len = (PAD_SEP + c * (t + PAD_SEP)) * d;
        #[cfg(not(target_arch = "wasm32"))]
        let fused1 = crate::qgemm_opt::forward_gn_silu_conv_k7_q7(
            &w.h[..len], c, t, d, PAD_SEP, blk.gn_groups, &blk.gn1_w, &blk.gn1_b, self.meta.gn_eps,
            &blk.conv1.taps, &mut w.v[..len], false,
        );
        #[cfg(target_arch = "wasm32")]
        let fused1 = false;
        if !fused1 {
            group_norm_silu_padded(&w.h[..len], &mut w.u[..len], c, t, d, blk.gn_groups, &blk.gn1_w, &blk.gn1_b,
                                   self.meta.gn_eps);
            clk.lap("unet gn+silu");
            blk.conv1.forward_k7_padded(&w.u[..len], &mut w.v[..len], c, t, d, false, &mut w.tmp);
        }
        clk.lap(tag);
        #[cfg(not(target_arch = "wasm32"))]
        let fused2 = crate::qgemm_opt::forward_gn_silu_conv_k7_q7(
            &w.v[..len], c, t, d, PAD_SEP, blk.gn_groups, &blk.gn2_w, &blk.gn2_b, self.meta.gn_eps,
            &blk.conv2.taps, &mut w.h[..len], true,
        );
        #[cfg(target_arch = "wasm32")]
        let fused2 = false;
        if !fused2 {
            group_norm_silu_padded(&w.v[..len], &mut w.u[..len], c, t, d, blk.gn_groups, &blk.gn2_w, &blk.gn2_b,
                                   self.meta.gn_eps);
            clk.lap("unet gn+silu");
            blk.conv2.forward_k7_padded(&w.u[..len], &mut w.h[..len], c, t, d, true, &mut w.tmp);
        }
        clk.lap(tag);
        if let Some(sp) = &blk.spatial {
            sp.forward(
                &mut w.h[..len], c, t, ch, coords, &w.pair_geo[..c * c * 4], eps,
                &mut w.pe, &mut w.u, &mut w.qkv, &mut w.att, &mut w.pair_bias, &mut w.tmp,
            );
            clk.lap("unet spatial");
        }
    }
}

fn par_ranges(total: usize, step: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    let pieces = total.div_ceil(step.max(1));
    par::par_for(pieces, &|i| f(i * step, ((i + 1) * step).min(total)));
}

fn row_step(rows: usize) -> usize {
    rows.div_ceil(4 * par::threads()).max(16)
}

fn rms_rows(x: &[f32], y: &mut [f32], d: usize, wt: &[f32], eps: f32, step: usize) {
    let rows = x.len() / d;
    let yp = SyncPtr::new(y);
    par_ranges(rows, step, &|a, b| {
        let yr = unsafe { yp.slice(a * d, b * d) };
        kernels::rms_norm(&x[a * d..b * d], yr, d, wt, eps);
    });
}

fn role(mut l: Linear, r: u8) -> Linear {
    l.role = r;
    l
}
