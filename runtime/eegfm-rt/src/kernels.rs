//! Hot loops: a packed matrix multiply (NEON with fused multiply-add on aarch64, SIMD128 mul + add on wasm32 built
//! with `+simd128`, plain loops elsewhere), RMSNorm, SiLU gating, softmax, blocked attention.
//!
//! Weights are packed once at load time into panels of `NR` = 16 output columns: `panel[jp][k][c] = W[jp*16 + c][k]`
//! (`W` is torch's [out, in]), zero-padded to a multiple of 16 columns. float16 and int8 weights keep that layout in
//! their own type; the multiply converts one panel slice (at most `KC` x 16 values) to f32 into a small buffer
//! right before using it for a block of up to `MC` rows, so they stay 2 and 1 bytes per weight in memory and the
//! conversion is amortised over the rows. int8 rows carry a float32 scale per output column (per torch row),
//! folded in by that conversion. The multiply walks `MC` rows x `KC` deep blocks; within a block each panel slice
//! (KC x 16 floats, L1-resident) is used for `MR` input rows at a time, keeping MR x 16 sums in registers.
//! (Kernel adapted from an earlier ECG runtime by the same authors.)

pub const NR: usize = 16;
/// rows per outer block (the input block stays in L2 while every panel passes over it)
pub const MC: usize = 384;
/// depth per block (a panel slice of KC x 16 f32 = 32 kB stays in L1)
pub const KC: usize = 512;

/// Packed weights in one of the bundle formats.
#[derive(Clone, Debug)]
pub enum Weights {
    F32(Vec<f32>),
    F16(Vec<u16>),
    I8 { q: Vec<i8>, scale: Vec<f32> },
}

impl Weights {
    pub fn bytes(&self) -> usize {
        match self {
            Weights::F32(v) => v.len() * 4,
            Weights::F16(v) => v.len() * 2,
            Weights::I8 { q, scale } => q.len() + scale.len() * 4,
        }
    }
}

/// `nn.Linear` with packed weights.
#[derive(Clone, Debug)]
pub struct Linear {
    pub k: usize,
    pub n: usize,
    pub w: Weights,
    /// bias padded to a multiple of 16, or empty for none
    pub b: Vec<f32>,
    /// role bit for the 7-bit integer path (qgemm::set_dot7_roles): 1 qkv, 2 proj, 4 mlp up, 8 mlp down, 16 other
    pub role: u8,
    /// torch layout [n, k] (Accelerate builds, float32 weights only; the panels are then empty)
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    pub wt: Vec<f32>,
}

#[cfg(all(feature = "accelerate", target_os = "macos"))]
mod accel {
    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        pub fn cblas_sgemm(order: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f32, a: *const f32, lda: i32,
                           b: *const f32, ldb: i32, beta: f32, c: *mut f32, ldc: i32);
    }
}

/// Pack torch-layout [n, k] values (`get(row, col)`) into 16-column panels, zero padded.
pub fn pack_panels<T: Copy + Default>(n: usize, k: usize, get: impl Fn(usize, usize) -> T) -> Vec<T> {
    let np = n.div_ceil(NR);
    let mut w = vec![T::default(); np * k * NR];
    for j in 0..n {
        let (jp, c) = (j / NR, j % NR);
        for kk in 0..k {
            w[(jp * k + kk) * NR + c] = get(j, kk);
        }
    }
    w
}

fn pad_bias(bias: Option<&[f32]>, n: usize) -> Vec<f32> {
    match bias {
        Some(b) => {
            assert_eq!(b.len(), n, "bias shape");
            let mut v = vec![0f32; n.div_ceil(NR) * NR];
            v[..n].copy_from_slice(b);
            v
        }
        None => Vec::new(),
    }
}

impl Linear {
    /// From torch-layout float32 weights [n, k] (row-major) and an optional bias [n].
    pub fn from_f32(weight: &[f32], bias: Option<&[f32]>, n: usize, k: usize) -> Linear {
        assert_eq!(weight.len(), n * k, "weight shape");
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        {
            return Linear { k, n, w: Weights::F32(Vec::new()), b: pad_bias(bias, n),
            role: 16, wt: weight.to_vec() };
        }
        #[allow(unreachable_code)]
        Linear {
            k,
            n,
            w: Weights::F32(pack_panels(n, k, |j, kk| weight[j * k + kk])),
            b: pad_bias(bias, n),
            role: 16,
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            wt: Vec::new(),
        }
    }
    /// From torch-layout float16 bits [n, k], kept as float16.
    pub fn from_f16(bits: &[u16], bias: Option<&[f32]>, n: usize, k: usize) -> Linear {
        assert_eq!(bits.len(), n * k, "weight shape");
        Linear {
            k,
            n,
            w: Weights::F16(pack_panels(n, k, |j, kk| bits[j * k + kk])),
            b: pad_bias(bias, n),
            role: 16,
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            wt: Vec::new(),
        }
    }
    /// From torch-layout int8 [n, k] with one scale per row (w = q * scale), kept as int8.
    pub fn from_i8(q: &[i8], scale: &[f32], bias: Option<&[f32]>, n: usize, k: usize) -> Linear {
        assert_eq!(q.len(), n * k, "weight shape");
        assert_eq!(scale.len(), n, "scale shape");
        let mut s = vec![0f32; n.div_ceil(NR) * NR];
        s[..n].copy_from_slice(scale);
        Linear {
            k,
            n,
            w: Weights::I8 { q: pack_panels(n, k, |j, kk| q[j * k + kk]), scale: s },
            b: pad_bias(bias, n),
            role: 16,
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            wt: Vec::new(),
        }
    }

    /// From weights already packed by `pack_panels` (int8: `scale` [n] fills in the per-row scales).
    pub fn from_packed(w: Weights, scale: Option<&[f32]>, bias: Option<&[f32]>, n: usize, k: usize) -> Linear {
        let w = match w {
            Weights::I8 { q, .. } => {
                let sc = scale.expect("int8 matrix without scale");
                assert_eq!(sc.len(), n, "scale shape");
                let mut s = vec![0f32; n.div_ceil(NR) * NR];
                s[..n].copy_from_slice(sc);
                Weights::I8 { q, scale: s }
            }
            other => other,
        };
        assert_eq!(match &w { Weights::F32(v) => v.len(), Weights::F16(v) => v.len(), Weights::I8 { q, .. } => q.len() },
                   n.div_ceil(NR) * NR * k, "packed weight shape");
        Linear {
            k,
            n,
            w,
            b: pad_bias(bias, n),
            role: 16,
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            wt: Vec::new(),
        }
    }

    pub fn bytes(&self) -> usize {
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        let extra = self.wt.len() * 4;
        #[cfg(not(all(feature = "accelerate", target_os = "macos")))]
        let extra = 0;
        self.w.bytes() + self.b.len() * 4 + extra
    }

    /// `forward` with the output panels split over the thread pool (`crate::par`); bit-identical to `forward`.
    pub fn forward_par(&self, x: &[f32], xs: usize, m: usize, y: &mut [f32], ys: usize, acc: bool, tmp: &mut Vec<f32>) {
        if let Weights::I8 { q, scale } = &self.w {
            if crate::qgemm::enabled() {
                return crate::qgemm::forward(x, xs, m, self.k, self.n, q, scale, &self.b, y, ys, acc, true, self.role);
            }
        }
        let np = self.n.div_ceil(NR);
        let t = crate::par::threads();
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        let t = if self.wt.is_empty() { t } else { 1 };
        if t <= 1 || np < 2 || m == 0 {
            return self.forward(x, xs, m, y, ys, acc, tmp);
        }
        // tasks of whole panels: about 3 per thread (balance) but at least 2 panels each
        let tasks = (3 * t).min(np / 2).max(2).min(np);
        let yp = crate::par::SyncPtr::new(y);
        crate::par::par_for(tasks, &|i| {
            let (jp0, jp1) = (i * np / tasks, (i + 1) * np / tasks);
            crate::scratch::with(|sc| unsafe {
                gemm_range(x, xs, m, self.k, self.n, &self.w, &self.b, yp.ptr(), yp.len(), ys, acc, jp0, jp1, &mut sc.tmp)
            });
        });
    }

    /// y[m x n] (row stride ys) (+)= x[m x k] (row stride xs) W^T + b. `tmp`: conversion buffer for f16 / i8 panels.
    #[inline]
    pub fn forward(&self, x: &[f32], xs: usize, m: usize, y: &mut [f32], ys: usize, acc: bool, tmp: &mut Vec<f32>) {
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        if !self.wt.is_empty() {
            assert!(m == 0 || (x.len() >= (m - 1) * xs + self.k && y.len() >= (m - 1) * ys + self.n));
            for r in 0..m {
                let row = &mut y[r * ys..r * ys + self.n];
                if self.b.is_empty() {
                    if !acc {
                        row.fill(0.0);
                    }
                } else if acc {
                    for c in 0..self.n {
                        row[c] += self.b[c];
                    }
                } else {
                    row.copy_from_slice(&self.b[..self.n]);
                }
            }
            // SAFETY: shapes checked above; RowMajor = 101, NoTrans = 111, Trans = 112
            unsafe {
                accel::cblas_sgemm(101, 111, 112, m as i32, self.n as i32, self.k as i32, 1.0, x.as_ptr(), xs as i32,
                                   self.wt.as_ptr(), self.k as i32, 1.0, y.as_mut_ptr(), ys as i32);
            }
            return;
        }
        if let Weights::I8 { q, scale } = &self.w {
            if crate::qgemm::enabled() {
                return crate::qgemm::forward(x, xs, m, self.k, self.n, q, scale, &self.b, y, ys, acc, false, self.role);
            }
        }
        gemm(x, xs, m, self.k, self.n, &self.w, &self.b, y, ys, acc, tmp);
    }
}

/// Pack a row-major B [k x n] (row stride bs), times `scale`, into 16-column panels (dst: ceil(n/16)*16*k floats).
pub fn pack_b(b: &[f32], bs: usize, k: usize, n: usize, scale: f32, dst: &mut [f32]) {
    let np = n.div_ceil(NR);
    for jp in 0..np {
        let nc = (n - jp * NR).min(NR);
        for kk in 0..k {
            let d = &mut dst[(jp * k + kk) * NR..(jp * k + kk + 1) * NR];
            let src = &b[kk * bs + jp * NR..kk * bs + jp * NR + nc];
            for c in 0..nc {
                d[c] = src[c] * scale;
            }
            d[nc..].fill(0.0);
        }
    }
}

/// Pack B = A^T for a row-major A [n x k] (row stride as): panel[jp][kk][c] = A[jp*16 + c][kk].
pub fn pack_bt(a: &[f32], as_: usize, k: usize, n: usize, dst: &mut [f32]) {
    let np = n.div_ceil(NR);
    for jp in 0..np {
        let nc = (n - jp * NR).min(NR);
        let base = jp * k * NR;
        for c in 0..NR {
            if c < nc {
                let row = &a[(jp * NR + c) * as_..(jp * NR + c) * as_ + k];
                for kk in 0..k {
                    dst[base + kk * NR + c] = row[kk];
                }
            } else {
                for kk in 0..k {
                    dst[base + kk * NR + c] = 0.0;
                }
            }
        }
    }
}

const ZERO_BIAS: [f32; NR] = [0.0; NR];

static MR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Rows per register tile of the f32 multiply (2 to 6; 0 = the default for the target). Fewer rows suit CPUs with
/// 16 vector registers (x86) under WebAssembly, where the engine cannot be told the target.
pub fn set_tile_rows(r: usize) {
    MR.store(if (2..=6).contains(&r) { r } else { 0 }, std::sync::atomic::Ordering::Relaxed);
}

#[inline(always)]
fn mr_for(_m: usize) -> usize {
    match MR.load(std::sync::atomic::Ordering::Relaxed) {
        0 => DEFAULT_MR,
        r => r,
    }
}

/// Rows per register block: 5 on aarch64 (20 accumulators + 5 x vectors + the weight vectors fit the 32 NEON
/// registers; 6 rows spill and ran at half the speed on an M1), 4 elsewhere (5 gave no gain in V8 on arm64, and
/// x86 has only 16 vector registers).
const DEFAULT_MR: usize = if cfg!(target_arch = "aarch64") { 5 } else if cfg!(target_arch = "x86_64") { 6 } else { 4 };

/// The f32 panel slice for panel jp, depths [k0, k0 + kc) (converted into `tmp` for f16 / i8).
#[inline]
fn panel_slice<'a>(w: &'a Weights, k: usize, jp: usize, k0: usize, kc: usize, tmp: &'a mut Vec<f32>) -> &'a [f32] {
    let lo = (jp * k + k0) * NR;
    let hi = lo + kc * NR;
    match w {
        Weights::F32(v) => &v[lo..hi],
        Weights::F16(v) => {
            tmp.resize(kc * NR, 0.0);
            for (d, &h) in tmp.iter_mut().zip(&v[lo..hi]) {
                *d = crate::f16::f16_to_f32(h);
            }
            &tmp[..kc * NR]
        }
        Weights::I8 { q, scale } => {
            tmp.resize(kc * NR, 0.0);
            let s: &[f32; NR] = scale[jp * NR..jp * NR + NR].try_into().unwrap();
            for (d, qr) in tmp.chunks_exact_mut(NR).zip(q[lo..hi].chunks_exact(NR)) {
                for c in 0..NR {
                    d[c] = qr[c] as f32 * s[c];
                }
            }
            &tmp[..kc * NR]
        }
    }
}

/// y[m x n] (+)= x[m x k] W + bias, W packed in 16-column panels (any format); bias padded to the panels or empty.
#[allow(clippy::too_many_arguments)]
pub fn gemm(x: &[f32], xs: usize, m: usize, k: usize, n: usize, w: &Weights, bias: &[f32], y: &mut [f32], ys: usize,
            acc: bool, tmp: &mut Vec<f32>) {
    // SAFETY: y is exclusively borrowed for the call
    unsafe { gemm_range(x, xs, m, k, n, w, bias, y.as_mut_ptr(), y.len(), ys, acc, 0, n.div_ceil(NR), tmp) }
}

/// gemm restricted to panels [jp0, jp1) (output columns [16 jp0, 16 jp1)), writing through a raw pointer to y
/// (length ylen). Every output element is computed exactly as by `gemm`, so splitting the panels over threads
/// gives the same bits. Safety: no other thread may touch these columns of y during the call.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_range(x: &[f32], xs: usize, m: usize, k: usize, n: usize, w: &Weights, bias: &[f32], y: *mut f32,
                         ylen: usize, ys: usize, acc: bool, jp0: usize, jp1: usize, tmp: &mut Vec<f32>) {
    let np = n.div_ceil(NR);
    assert!(jp1 <= np);
    if let Weights::F32(v) = w {
        assert!(v.len() >= np * k * NR);
    }
    let mr = mr_for(m);
    let mut i0 = 0;
    while i0 < m {
        let mi = MC.min(m - i0);
        let mut k0 = 0;
        while k0 < k {
            let kc = KC.min(k - k0);
            let first = k0 == 0;
            for jp in jp0..jp1 {
                let panel = panel_slice(w, k, jp, k0, kc, tmp);
                let b = if first && !bias.is_empty() { &bias[jp * NR..(jp + 1) * NR] } else { &ZERO_BIAS[..] };
                rows(x, xs, i0, mi, k0, kc, panel, b, y, ylen, ys, jp * NR, (n - jp * NR).min(NR), acc || !first, mr);
            }
            k0 += kc;
        }
        i0 += mi;
    }
}

/// gemm with f32 panels given as a slice (attention: packed K^T or V).
#[allow(clippy::too_many_arguments)]
pub fn gemm_panels(x: &[f32], xs: usize, m: usize, k: usize, n: usize, w: &[f32], y: &mut [f32], ys: usize) {
    // SAFETY: y is exclusively borrowed for the call
    unsafe { gemm_panels_ptr(x, xs, m, k, n, w, y.as_mut_ptr(), y.len(), ys) }
}

/// gemm_panels through a raw output pointer (y of length ylen). Safety: no other thread may touch the written
/// elements (rows of y, columns [0, n)) during the call.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_panels_ptr(x: &[f32], xs: usize, m: usize, k: usize, n: usize, w: &[f32], y: *mut f32, ylen: usize,
                              ys: usize) {
    let np = n.div_ceil(NR);
    assert!(w.len() >= np * k * NR);
    let mr = mr_for(m);
    let mut k0 = 0;
    while k0 < k {
        let kc = KC.min(k - k0);
        for jp in 0..np {
            let lo = (jp * k + k0) * NR;
            rows(x, xs, 0, m, k0, kc, &w[lo..lo + kc * NR], &ZERO_BIAS, y, ylen, ys, jp * NR, (n - jp * NR).min(NR), k0 > 0,
                 mr);
        }
        k0 += kc;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn rows(x: &[f32], xs: usize, i0: usize, mi: usize, k0: usize, kc: usize, panel: &[f32], b: &[f32], y: *mut f32,
               ylen: usize, ys: usize, j0: usize, nc: usize, acc: bool, mr: usize) {
    let mut i = i0;
    let end = i0 + mi;
    while i + mr <= end {
        match mr {
            6 => block::<6>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc),
            5 => block::<5>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc),
            3 => block::<3>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc),
            2 => block::<2>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc),
            _ => block::<4>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc),
        }
        i += mr;
    }
    match end - i {
        0 => {}
        1 => block::<1>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc),
        2 => block::<2>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc),
        3 => block::<3>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc),
        4 => block::<4>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc),
        5 => block::<5>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc),
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn block<const R: usize>(x: &[f32], xs: usize, i0: usize, k0: usize, kc: usize, panel: &[f32], bias: &[f32],
                                y: *mut f32, ylen: usize, ys: usize, j0: usize, nc: usize, acc: bool) {
    let mut out = [[0f32; NR]; R];
    // the row pointers must stay in bounds: checked once here, then the kernels index unchecked
    assert!(x.len() >= (i0 + R - 1) * xs + k0 + kc && panel.len() >= kc * NR && bias.len() >= NR);
    assert!((i0 + R - 1) * ys + j0 + nc <= ylen);
    kernel::<R>(&x[i0 * xs + k0..], xs, kc, panel, bias, &mut out);
    for r in 0..R {
        let row = std::slice::from_raw_parts_mut(y.add((i0 + r) * ys + j0), nc);
        if acc {
            for c in 0..nc {
                row[c] += out[r][c];
            }
        } else {
            row.copy_from_slice(&out[r][..nc]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn kernel<const R: usize>(x: &[f32], xs: usize, k: usize, panel: &[f32], bias: &[f32], out: &mut [[f32; NR]; R]) {
    use std::arch::aarch64::*;
    // SAFETY: bounds were checked in `block` (x holds R rows of k, panel holds k x 16, bias 16); NEON is baseline
    // on aarch64.
    unsafe {
        let bp = bias.as_ptr();
        let b = [vld1q_f32(bp), vld1q_f32(bp.add(4)), vld1q_f32(bp.add(8)), vld1q_f32(bp.add(12))];
        let mut a = [b; R];
        let xp = x.as_ptr();
        let mut wp = panel.as_ptr();
        let mut kk = 0;
        while kk + 4 <= k {
            // four k steps: x values loaded 4 at a time and used by lane
            let mut xv = [vdupq_n_f32(0.0); R];
            for r in 0..R {
                xv[r] = vld1q_f32(xp.add(r * xs + kk));
            }
            macro_rules! step {
                ($l:literal) => {{
                    let w0 = vld1q_f32(wp);
                    let w1 = vld1q_f32(wp.add(4));
                    let w2 = vld1q_f32(wp.add(8));
                    let w3 = vld1q_f32(wp.add(12));
                    for r in 0..R {
                        a[r][0] = vfmaq_laneq_f32::<$l>(a[r][0], w0, xv[r]);
                        a[r][1] = vfmaq_laneq_f32::<$l>(a[r][1], w1, xv[r]);
                        a[r][2] = vfmaq_laneq_f32::<$l>(a[r][2], w2, xv[r]);
                        a[r][3] = vfmaq_laneq_f32::<$l>(a[r][3], w3, xv[r]);
                    }
                    wp = wp.add(NR);
                }};
            }
            step!(0);
            step!(1);
            step!(2);
            step!(3);
            kk += 4;
        }
        while kk < k {
            let w0 = vld1q_f32(wp);
            let w1 = vld1q_f32(wp.add(4));
            let w2 = vld1q_f32(wp.add(8));
            let w3 = vld1q_f32(wp.add(12));
            for r in 0..R {
                let s = vdupq_n_f32(*xp.add(r * xs + kk));
                a[r][0] = vfmaq_f32(a[r][0], w0, s);
                a[r][1] = vfmaq_f32(a[r][1], w1, s);
                a[r][2] = vfmaq_f32(a[r][2], w2, s);
                a[r][3] = vfmaq_f32(a[r][3], w3, s);
            }
            wp = wp.add(NR);
            kk += 1;
        }
        for r in 0..R {
            let o = out[r].as_mut_ptr();
            vst1q_f32(o, a[r][0]);
            vst1q_f32(o.add(4), a[r][1]);
            vst1q_f32(o.add(8), a[r][2]);
            vst1q_f32(o.add(12), a[r][3]);
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn kernel<const R: usize>(x: &[f32], xs: usize, k: usize, panel: &[f32], bias: &[f32], out: &mut [[f32; NR]; R]) {
    use std::arch::wasm32::*;
    // SAFETY: bounds were checked in `block`; v128 loads/stores are unaligned-safe.
    unsafe {
        let bp = bias.as_ptr() as *const v128;
        let b = [v128_load(bp), v128_load(bp.add(1)), v128_load(bp.add(2)), v128_load(bp.add(3))];
        let mut a = [b; R];
        let xp = x.as_ptr();
        let mut wp = panel.as_ptr() as *const v128;
        // one depth step: 4 weight vectors (16 columns) times R splat inputs
        macro_rules! step {
            ($kk:expr) => {{
                let w0 = v128_load(wp);
                let w1 = v128_load(wp.add(1));
                let w2 = v128_load(wp.add(2));
                let w3 = v128_load(wp.add(3));
                for r in 0..R {
                    let s = f32x4_splat(*xp.add(r * xs + $kk));
                    // relaxed-SIMD builds: fused multiply-add where the CPU has one (last-bit rounding may differ)
                    #[cfg(target_feature = "relaxed-simd")]
                    {
                        a[r][0] = f32x4_relaxed_madd(w0, s, a[r][0]);
                        a[r][1] = f32x4_relaxed_madd(w1, s, a[r][1]);
                        a[r][2] = f32x4_relaxed_madd(w2, s, a[r][2]);
                        a[r][3] = f32x4_relaxed_madd(w3, s, a[r][3]);
                    }
                    #[cfg(not(target_feature = "relaxed-simd"))]
                    {
                        a[r][0] = f32x4_add(a[r][0], f32x4_mul(w0, s));
                        a[r][1] = f32x4_add(a[r][1], f32x4_mul(w1, s));
                        a[r][2] = f32x4_add(a[r][2], f32x4_mul(w2, s));
                        a[r][3] = f32x4_add(a[r][3], f32x4_mul(w3, s));
                    }
                }
                wp = wp.add(4);
            }};
        }
        // (unrolling this loop by 2 ran 25 % slower in V8 on an M1)
        for kk in 0..k {
            step!(kk);
        }
        for r in 0..R {
            let o = out[r].as_mut_ptr() as *mut v128;
            v128_store(o, a[r][0]);
            v128_store(o.add(1), a[r][1]);
            v128_store(o.add(2), a[r][2]);
            v128_store(o.add(3), a[r][3]);
        }
    }
}

/// x86-64 built with AVX2 and FMA (e.g. RUSTFLAGS="-C target-cpu=native"): 16 columns as two 8-lane vectors.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
fn kernel<const R: usize>(x: &[f32], xs: usize, k: usize, panel: &[f32], bias: &[f32], out: &mut [[f32; NR]; R]) {
    use std::arch::x86_64::*;
    // SAFETY: bounds were checked in `block`; the target features are enabled at compile time.
    unsafe {
        let bp = bias.as_ptr();
        let b = [_mm256_loadu_ps(bp), _mm256_loadu_ps(bp.add(8))];
        let mut a = [b; R];
        let xp = x.as_ptr();
        let mut wp = panel.as_ptr();
        for kk in 0..k {
            let w0 = _mm256_loadu_ps(wp);
            let w1 = _mm256_loadu_ps(wp.add(8));
            for r in 0..R {
                let s = _mm256_broadcast_ss(&*xp.add(r * xs + kk));
                a[r][0] = _mm256_fmadd_ps(w0, s, a[r][0]);
                a[r][1] = _mm256_fmadd_ps(w1, s, a[r][1]);
            }
            wp = wp.add(NR);
        }
        for r in 0..R {
            let o = out[r].as_mut_ptr();
            _mm256_storeu_ps(o, a[r][0]);
            _mm256_storeu_ps(o.add(8), a[r][1]);
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"),
              all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))))]
#[inline(always)]
fn kernel<const R: usize>(x: &[f32], xs: usize, k: usize, panel: &[f32], bias: &[f32], out: &mut [[f32; NR]; R]) {
    for r in 0..R {
        out[r].copy_from_slice(&bias[..NR]);
    }
    for kk in 0..k {
        let w: &[f32; NR] = panel[kk * NR..kk * NR + NR].try_into().unwrap();
        for r in 0..R {
            let s = x[r * xs + kk];
            for c in 0..NR {
                out[r][c] += w[c] * s;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ elementwise

/// exp for f32, Cephes-style range reduction and degree-6 polynomial (within 2 ulp), branch-free.
#[inline(always)]
pub fn exp_f32(x: f32) -> f32 {
    let x = x.max(-87.3).min(88.3);
    let fx = (x * std::f32::consts::LOG2_E + 0.5).floor();
    let r = x - fx * 0.693_359_4 - fx * -2.121_944_4e-4;
    let mut y = 1.987_569_1e-4f32;
    y = y * r + 1.398_199_9e-3;
    y = y * r + 8.333_452e-3;
    y = y * r + 4.166_579_6e-2;
    y = y * r + 1.666_666_5e-1;
    y = y * r + 5.000_000_1e-1;
    y = y * r * r + r + 1.0;
    y * f32::from_bits(((fx as i32 + 127) as u32) << 23)
}

/// exp over a slice (vectorised where SIMD is available).
pub fn exp_slice(x: &mut [f32]) {
    let mut ch = x.chunks_exact_mut(4);
    for c in &mut ch {
        let c: &mut [f32; 4] = c.try_into().unwrap();
        simd::exp4(c);
    }
    for v in ch.into_remainder() {
        *v = exp_f32(*v);
    }
}

/// The same arithmetic as exp_f32, four lanes at a time.
mod simd {
    #[allow(dead_code)]
    const C1: f32 = 0.693_359_4;
    #[allow(dead_code)]
    const C2: f32 = -2.121_944_4e-4;
    #[allow(dead_code)]
    const P: [f32; 6] = [1.987_569_1e-4, 1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 5.000_000_1e-1];

    #[cfg(target_arch = "aarch64")]
    mod imp {
        use super::*;
        use std::arch::aarch64::*;
        #[inline(always)]
        pub fn exp4(v: &mut [f32; 4]) {
            // SAFETY: NEON is baseline on aarch64; v holds 4 floats
            unsafe {
                let x = vld1q_f32(v.as_ptr());
                let x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3)), vdupq_n_f32(88.3));
                let fx = vrndmq_f32(vfmaq_n_f32(vdupq_n_f32(0.5), x, std::f32::consts::LOG2_E));
                let r = vfmsq_n_f32(vfmsq_n_f32(x, fx, C1), fx, C2);
                let mut y = vdupq_n_f32(P[0]);
                for &c in &P[1..] {
                    y = vfmaq_f32(vdupq_n_f32(c), y, r);
                }
                y = vaddq_f32(vfmaq_f32(r, vmulq_f32(y, r), r), vdupq_n_f32(1.0));
                let e = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)));
                vst1q_f32(v.as_mut_ptr(), vmulq_f32(y, vreinterpretq_f32_s32(e)));
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    mod imp {
        use super::*;
        use std::arch::wasm32::*;
        #[inline(always)]
        pub fn exp4(v: &mut [f32; 4]) {
            // SAFETY: v holds 4 floats; v128 loads are unaligned-safe
            unsafe {
                let p = v.as_mut_ptr() as *mut v128;
                let x = v128_load(p);
                let x = f32x4_min(f32x4_max(x, f32x4_splat(-87.3)), f32x4_splat(88.3));
                let fx = f32x4_floor(f32x4_add(f32x4_mul(x, f32x4_splat(std::f32::consts::LOG2_E)), f32x4_splat(0.5)));
                let r = f32x4_sub(f32x4_sub(x, f32x4_mul(fx, f32x4_splat(C1))), f32x4_mul(fx, f32x4_splat(C2)));
                let mut y = f32x4_splat(P[0]);
                for &c in &P[1..] {
                    y = f32x4_add(f32x4_mul(y, r), f32x4_splat(c));
                }
                y = f32x4_add(f32x4_add(f32x4_mul(f32x4_mul(y, r), r), r), f32x4_splat(1.0));
                let e = i32x4_shl(i32x4_add(i32x4_trunc_sat_f32x4(fx), i32x4_splat(127)), 23);
                v128_store(p, f32x4_mul(y, e));
            }
        }
    }

    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))]
    mod imp {
        #[inline(always)]
        pub fn exp4(v: &mut [f32; 4]) {
            for x in v.iter_mut() {
                *x = super::super::exp_f32(*x);
            }
        }
    }

    pub use imp::exp4;
}

#[inline(always)]
pub fn sum16(x: &[f32]) -> f32 {
    let mut a = [0f32; 16];
    let mut ch = x.chunks_exact(16);
    for c in &mut ch {
        for i in 0..16 {
            a[i] += c[i];
        }
    }
    let mut s = 0f32;
    for v in ch.remainder() {
        s += v;
    }
    for i in 0..8 {
        a[i] += a[i + 8];
    }
    for i in 0..4 {
        a[i] += a[i + 4];
    }
    s + (a[0] + a[2]) + (a[1] + a[3])
}

#[inline(always)]
fn sumsq16(x: &[f32]) -> f32 {
    let mut a = [0f32; 16];
    let mut ch = x.chunks_exact(16);
    for c in &mut ch {
        for i in 0..16 {
            a[i] += c[i] * c[i];
        }
    }
    let mut s = 0f32;
    for v in ch.remainder() {
        s += v * v;
    }
    s + sum16(&a)
}

/// RMSNorm of one row: y = x / sqrt(mean(x^2) + eps) * w (torch.nn.RMSNorm, float32).
#[inline]
pub fn rms_norm_row(x: &[f32], y: &mut [f32], w: &[f32], eps: f32) {
    let d = x.len();
    let r = 1.0 / (sumsq16(x) / d as f32 + eps).sqrt();
    for c in 0..d {
        y[c] = x[c] * r * w[c];
    }
}

/// RMSNorm in place.
#[inline]
pub fn rms_norm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let d = x.len();
    let r = 1.0 / (sumsq16(x) / d as f32 + eps).sqrt();
    for c in 0..d {
        x[c] = x[c] * r * w[c];
    }
}

/// RMSNorm of every row of width d.
pub fn rms_norm(x: &[f32], y: &mut [f32], d: usize, w: &[f32], eps: f32) {
    for (xr, yr) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
        rms_norm_row(xr, yr, &w[..d], eps);
    }
}

/// Gated MLP activation for rows of [a | g] (width 2h): out[r] = silu(g) * a, silu(g) = g / (1 + exp(-g)).
pub fn silu_gate(ag: &[f32], h: usize, out: &mut [f32]) {
    for (src, o) in ag.chunks_exact(2 * h).zip(out.chunks_exact_mut(h)) {
        let (a, g) = src.split_at(h);
        for c in 0..h {
            o[c] = -g[c];
        }
        exp_slice(o);
        for c in 0..h {
            o[c] = (g[c] / (1.0 + o[c])) * a[c];
        }
    }
}

/// In place softmax of one row.
#[inline]
pub fn softmax_row(s: &mut [f32]) {
    let mut m8 = [f32::NEG_INFINITY; 8];
    let mut ch = s.chunks_exact(8);
    for c in &mut ch {
        for i in 0..8 {
            m8[i] = m8[i].max(c[i]);
        }
    }
    let mut mx = f32::NEG_INFINITY;
    for &v in ch.remainder().iter().chain(m8.iter()) {
        mx = mx.max(v);
    }
    for v in s.iter_mut() {
        *v -= mx;
    }
    exp_slice(s);
    let inv = 1.0 / sum16(s);
    for v in s.iter_mut() {
        *v *= inv;
    }
}

/// erfc(z), Numerical Recipes' Chebyshev fit (fractional error < 1.2e-7 everywhere), in f64.
#[inline]
pub fn erfc64(z: f64) -> f64 {
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.5 * a);
    let r = t * (-a * a - 1.26551223
        + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807
        + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))).exp();
    if z >= 0.0 { r } else { 2.0 - r }
}

/// Exact (erf) GELU as torch.nn.functional.gelu: 0.5 x (1 + erf(x / sqrt 2)) = 0.5 x erfc(-x / sqrt 2).
#[inline]
pub fn gelu(x: f32) -> f32 {
    let v = x as f64;
    (0.5 * v * erfc64(-v * std::f64::consts::FRAC_1_SQRT_2)) as f32
}

pub fn gelu_slice(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = gelu(*v);
    }
}

/// Query rows per attention block (scores of QB x n are held at a time).
pub const QB: usize = 120;

/// Full (unmasked) multi-head attention of qkv [n x 3d] (torch layout q | k | v, heads contiguous within each; q
/// already scaled by 1/sqrt(head_dim)) into out [n x d], per head as blocked matrix multiplies: S = Q_blk K^T,
/// softmax, O_blk = P V. Scratch: kp, vp (n.div_ceil(16) * 16 * dh each), s (min(n, QB) * n).
#[allow(clippy::too_many_arguments)]
pub fn attention(qkv: &[f32], n: usize, d: usize, heads: usize, out: &mut [f32], kp: &mut [f32], vp: &mut [f32],
                 s: &mut [f32]) {
    let dh = d / heads;
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    {
        let w3 = 3 * d;
        let _ = (kp, vp);
        assert!(qkv.len() >= n * w3 && out.len() >= n * d && s.len() >= n.min(QB) * n);
        for h in 0..heads {
            let (qo, ko, vo) = (h * dh, d + h * dh, 2 * d + h * dh);
            let mut i0 = 0;
            while i0 < n {
                let qb = QB.min(n - i0);
                // SAFETY: shapes checked above; RowMajor = 101, NoTrans = 111, Trans = 112
                unsafe {
                    accel::cblas_sgemm(101, 111, 112, qb as i32, n as i32, dh as i32, 1.0, qkv[i0 * w3 + qo..].as_ptr(),
                                       w3 as i32, qkv[ko..].as_ptr(), w3 as i32, 0.0, s.as_mut_ptr(), n as i32);
                }
                for row in s[..qb * n].chunks_exact_mut(n) {
                    softmax_row(row);
                }
                unsafe {
                    accel::cblas_sgemm(101, 111, 111, qb as i32, dh as i32, n as i32, 1.0, s.as_ptr(), n as i32,
                                       qkv[vo..].as_ptr(), w3 as i32, 0.0, out[i0 * d + qo..].as_mut_ptr(), d as i32);
                }
                i0 += qb;
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for h in 0..heads {
        // SAFETY: out is exclusively borrowed
        unsafe { attention_head(qkv, n, d, dh, h, out.as_mut_ptr(), out.len(), kp, vp, s) };
    }
}

/// One head of `attention`: writes columns [h dh, (h + 1) dh) of out (raw pointer, length olen). Safety: no other
/// thread may touch those columns during the call (heads can run in parallel, each with its own kp, vp, s).
#[allow(clippy::too_many_arguments)]
pub unsafe fn attention_head(qkv: &[f32], n: usize, d: usize, dh: usize, h: usize, out: *mut f32, olen: usize,
                             kp: &mut [f32], vp: &mut [f32], s: &mut [f32]) {
    let w3 = 3 * d;
    let (qo, ko, vo) = (h * dh, d + h * dh, 2 * d + h * dh);
    pack_bt(&qkv[ko..], w3, dh, n, kp);
    pack_b(&qkv[vo..], w3, n, dh, 1.0, vp);
    let mut i0 = 0;
    while i0 < n {
        let qb = QB.min(n - i0);
        gemm_panels(&qkv[i0 * w3 + qo..], w3, qb, dh, n, kp, &mut s[..qb * n], n);
        for row in s[..qb * n].chunks_exact_mut(n) {
            softmax_row(row);
        }
        gemm_panels_ptr(&s[..qb * n], n, qb, n, dh, vp, out.add(i0 * d + qo), olen - (i0 * d + qo), d);
        i0 += qb;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn naive(x: &[f32], w: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
        let mut y = vec![0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = b[j] as f64;
                for kk in 0..k {
                    s += x[i * k + kk] as f64 * w[j * k + kk] as f64;
                }
                y[i * n + j] = s;
            }
        }
        y
    }
    #[test]
    fn gemm_matches_naive() {
        for &(m, k, n) in &[(1, 7, 6), (50, 50, 128), (13, 129, 37), (7, 512, 128), (100, 1100, 70), (400, 64, 33)] {
            let w: Vec<f32> = (0..n * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
            let b: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
            let x: Vec<f32> = (0..m * k).map(|i| ((i * 13 % 29) as f32 - 14.0) / 7.0).collect();
            let want = naive(&x, &w, &b, m, k, n);
            let mut tmp = Vec::new();
            // f32
            let lin = Linear::from_f32(&w, Some(&b), n, k);
            let mut y = vec![0f32; m * n];
            lin.forward(&x, k, m, &mut y, n, false, &mut tmp);
            for i in 0..m * n {
                assert!((want[i] as f32 - y[i]).abs() < 1e-3 * (1.0 + want[i].abs() as f32), "f32 {m} {k} {n}");
            }
            // int8: weights i/127 for i in -50..50 scaled per row: exact in int8 with scale 1/50 * amax
            let q: Vec<i8> = (0..n * k).map(|i| ((i * 37 % 101) as i32 - 50) as i8).collect();
            let sc: Vec<f32> = vec![1.0 / 50.0; n];
            let lin = Linear::from_i8(&q, &sc, Some(&b), n, k);
            lin.forward(&x, k, m, &mut y, n, false, &mut tmp);
            for i in 0..m * n {
                assert!((want[i] as f32 - y[i]).abs() < 1e-3 * (1.0 + want[i].abs() as f32), "i8 {m} {k} {n}");
            }
            // f16: weights j/64 are exact in float16
            let w16: Vec<f32> = (0..n * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0).collect();
            let bits: Vec<u16> = w16.iter().map(|&v| to_f16_exact(v)).collect();
            let want16 = naive(&x, &w16, &b, m, k, n);
            let lin = Linear::from_f16(&bits, Some(&b), n, k);
            lin.forward(&x, k, m, &mut y, n, false, &mut tmp);
            for i in 0..m * n {
                assert!((want16[i] as f32 - y[i]).abs() < 1e-3 * (1.0 + want16[i].abs() as f32), "f16 {m} {k} {n}");
            }
        }
    }
    /// bits of a float16-representable normal value (or zero)
    fn to_f16_exact(v: f32) -> u16 {
        if v == 0.0 {
            return 0;
        }
        let s = if v < 0.0 { 0x8000u16 } else { 0 };
        let a = v.abs();
        let e = a.log2().floor() as i32;
        let m = ((a / 2f32.powi(e) - 1.0) * 1024.0).round() as u16;
        let h = s | (((e + 15) as u16) << 10) | m;
        assert_eq!(crate::f16::f16_to_f32(h), v);
        h
    }
    #[test]
    fn exp_accuracy() {
        for i in -400..400 {
            let x = i as f32 * 0.05;
            let mut v = [x, x, x, x];
            exp_slice(&mut v);
            assert!(((v[0] as f64 - (x as f64).exp()) / (x as f64).exp()).abs() < 1e-6, "{x}");
        }
    }
}
