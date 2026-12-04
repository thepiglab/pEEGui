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
    /// lazy prepacked quads + column sums for the 7-bit integer path (zero memory unless dot7 is enabled)
    pub q7: crate::qgemm::Q7Cache,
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
            role: 16, q7: Default::default(), wt: weight.to_vec() };
        }
        #[allow(unreachable_code)]
        Linear {
            k,
            n,
            w: Weights::F32(pack_panels(n, k, |j, kk| weight[j * k + kk])),
            b: pad_bias(bias, n),
            role: 16,
            q7: Default::default(),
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
            q7: Default::default(),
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
            q7: Default::default(),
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
            q7: Default::default(),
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

    /// `forward` with 2D (row_block, panel_block) parallelism over the thread pool (`crate::par`); bit-identical to `forward`.
    pub fn forward_par(&self, x: &[f32], xs: usize, m: usize, y: &mut [f32], ys: usize, acc: bool, tmp: &mut Vec<f32>) {
        if let Weights::I8 { q, scale } = &self.w {
            if crate::qgemm::enabled() {
                return crate::qgemm::forward_cached(
                    x, xs, m, self.k, self.n, q, scale, &self.b, y, ys, acc, true, self.role, Some(&self.q7),
                );
            }
        }
        let np = self.n.div_ceil(NR);
        let t = crate::par::threads();
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        let t = if self.wt.is_empty() { t } else { 1 };
        if t <= 1 || m == 0 || (np < 2 && m < 64) {
            return self.forward(x, xs, m, y, ys, acc, tmp);
        }
        let yp = crate::par::SyncPtr::new(y);
        if np >= 2 * t {
            let tasks = (3 * t).min(np / 2).max(2).min(np);
            crate::par::par_for(tasks, &|i| {
                let (jp0, jp1) = (i * np / tasks, (i + 1) * np / tasks);
                crate::scratch::with(|sc| unsafe {
                    gemm_range(x, xs, m, self.k, self.n, &self.w, &self.b, yp.ptr(), yp.len(), ys, acc, jp0, jp1, &mut sc.tmp)
                });
            });
        } else {
            // 2D (row_tile, panel_tile) tiling: keeps 32-96 cores saturated even when np is small (e.g. d0=160 -> np=10).
            let p_blks = np.min(t).max(1);
            let target_r = (3 * t).div_ceil(p_blks);
            let r_blks = target_r.min(m.div_ceil(48)).max(1);
            let total = r_blks * p_blks;
            crate::par::par_for(total, &|idx| {
                let ri = idx / p_blks;
                let pi = idx % p_blks;
                let (r0, r1) = (ri * m / r_blks, (ri + 1) * m / r_blks);
                let (jp0, jp1) = (pi * np / p_blks, (pi + 1) * np / p_blks);
                if r0 < r1 && jp0 < jp1 {
                    crate::scratch::with(|sc| unsafe {
                        gemm_range(
                            &x[r0 * xs..], xs, r1 - r0, self.k, self.n, &self.w, &self.b,
                            yp.ptr().add(r0 * ys), yp.len() - r0 * ys, ys, acc, jp0, jp1, &mut sc.tmp,
                        )
                    });
                }
            });
        }
    }

    /// y[m x n] (row stride ys) (+)= x[m x k] (row stride xs) W^T + b. `tmp`: conversion buffer for f16 / i8 panels.
    #[inline]
    pub fn forward(&self, x: &[f32], xs: usize, m: usize, y: &mut [f32], ys: usize, acc: bool, tmp: &mut Vec<f32>) {
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        if !self.wt.is_empty() {
            if m == 0 {
                return;
            }
            assert!(x.len() >= (m - 1) * xs + self.k && y.len() >= (m - 1) * ys + self.n);
            let beta = if self.b.is_empty() {
                if acc { 1.0 } else { 0.0 }
            } else {
                for r in 0..m {
                    let row = &mut y[r * ys..r * ys + self.n];
                    if acc {
                        for c in 0..self.n {
                            row[c] += self.b[c];
                        }
                    } else {
                        row.copy_from_slice(&self.b[..self.n]);
                    }
                }
                1.0
            };
            // SAFETY: shapes checked above; RowMajor = 101, NoTrans = 111, Trans = 112
            unsafe {
                accel::cblas_sgemm(101, 111, 112, m as i32, self.n as i32, self.k as i32, 1.0, x.as_ptr(), xs as i32,
                                   self.wt.as_ptr(), self.k as i32, beta, y.as_mut_ptr(), ys as i32);
            }
            return;
        }
        if let Weights::I8 { q, scale } = &self.w {
            if crate::qgemm::enabled() {
                return crate::qgemm::forward_cached(
                    x, xs, m, self.k, self.n, q, scale, &self.b, y, ys, acc, false, self.role, Some(&self.q7),
                );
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

/// Rows per register block: 12 on AVX-512 (12 ZMM accumulators, 1 ZMM weight, embedded broadcast), 6 on AVX2,
/// 5 on aarch64 (20 NEON accumulators), 4 elsewhere.
const DEFAULT_MR: usize = if cfg!(all(target_arch = "x86_64", any(target_feature = "avx512f", feature = "avx512"))) {
    12
} else if cfg!(target_arch = "aarch64") {
    5
} else if cfg!(target_arch = "x86_64") {
    6
} else {
    4
};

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
            12 => block::<12>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc),
            6 => block::<6>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc),
            5 => block::<5>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc),
            3 => block::<3>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc),
            2 => block::<2>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc),
            _ => block::<4>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc),
        }
        i += mr;
    }
    if end - i >= 6 {
        block::<6>(x, xs, i, k0, kc, panel, b, y, ylen, ys, j0, nc, acc);
        i += 6;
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

/// x86-64 AVX-512F FP32 microkernel (e.g. AMD EPYC Zen 5, with `--features avx512`):
/// 16 columns in one ZMM register with memory-embedded broadcast `{1to16}` (32 FLOPs/inst).
#[cfg(all(target_arch = "x86_64", any(target_feature = "avx512f", feature = "avx512")))]
#[inline(always)]
unsafe fn kernel_avx512_r12(x: *const f32, xs: usize, k: usize, panel: *const f32, bias: *const f32,
                            out: *mut [f32; NR]) {
    if k == 0 {
        for r in 0..12 {
            std::ptr::copy_nonoverlapping(bias, out.add(r) as *mut f32, NR);
        }
        return;
    }
    // Copy bias into out[0] so we only need `op` (10 GP regs total, safe on all x86_64 ABIs)
    std::ptr::copy_nonoverlapping(bias, out as *mut f32, NR);
    let x0 = x;
    let x1 = x.add(xs);
    let x2 = x.add(2 * xs);
    let x3 = x.add(3 * xs);
    let x4 = x.add(4 * xs);
    let x5 = x.add(5 * xs);
    let xs6_bytes = 6 * xs * 4;
    let wp = panel;
    let cnt = k;
    core::arch::asm!(
        "vmovups zmm0, [{op}]",
        "vmovaps zmm1, zmm0",
        "vmovaps zmm2, zmm0",
        "vmovaps zmm3, zmm0",
        "vmovaps zmm4, zmm0",
        "vmovaps zmm5, zmm0",
        "vmovaps zmm6, zmm0",
        "vmovaps zmm7, zmm0",
        "vmovaps zmm8, zmm0",
        "vmovaps zmm9, zmm0",
        "vmovaps zmm10, zmm0",
        "vmovaps zmm11, zmm0",
        "2:",
        "vmovups zmm16, [{wp}]",
        "vfmadd231ps zmm0, zmm16, dword ptr [{x0}]{{1to16}}",
        "vfmadd231ps zmm1, zmm16, dword ptr [{x1}]{{1to16}}",
        "vfmadd231ps zmm2, zmm16, dword ptr [{x2}]{{1to16}}",
        "vfmadd231ps zmm3, zmm16, dword ptr [{x3}]{{1to16}}",
        "vfmadd231ps zmm4, zmm16, dword ptr [{x4}]{{1to16}}",
        "vfmadd231ps zmm5, zmm16, dword ptr [{x5}]{{1to16}}",
        "vfmadd231ps zmm6, zmm16, dword ptr [{x0} + {xs6}]{{1to16}}",
        "vfmadd231ps zmm7, zmm16, dword ptr [{x1} + {xs6}]{{1to16}}",
        "vfmadd231ps zmm8, zmm16, dword ptr [{x2} + {xs6}]{{1to16}}",
        "vfmadd231ps zmm9, zmm16, dword ptr [{x3} + {xs6}]{{1to16}}",
        "vfmadd231ps zmm10, zmm16, dword ptr [{x4} + {xs6}]{{1to16}}",
        "vfmadd231ps zmm11, zmm16, dword ptr [{x5} + {xs6}]{{1to16}}",
        "add {x0}, 4",
        "add {x1}, 4",
        "add {x2}, 4",
        "add {x3}, 4",
        "add {x4}, 4",
        "add {x5}, 4",
        "add {wp}, 64",
        "dec {cnt}",
        "jnz 2b",
        "vmovups [{op}], zmm0",
        "vmovups [{op} + 64], zmm1",
        "vmovups [{op} + 128], zmm2",
        "vmovups [{op} + 192], zmm3",
        "vmovups [{op} + 256], zmm4",
        "vmovups [{op} + 320], zmm5",
        "vmovups [{op} + 384], zmm6",
        "vmovups [{op} + 448], zmm7",
        "vmovups [{op} + 512], zmm8",
        "vmovups [{op} + 576], zmm9",
        "vmovups [{op} + 640], zmm10",
        "vmovups [{op} + 704], zmm11",
        x0 = inout(reg) x0 => _,
        x1 = inout(reg) x1 => _,
        x2 = inout(reg) x2 => _,
        x3 = inout(reg) x3 => _,
        x4 = inout(reg) x4 => _,
        x5 = inout(reg) x5 => _,
        xs6 = in(reg) xs6_bytes,
        wp = inout(reg) wp => _,
        cnt = inout(reg) cnt => _,
        op = in(reg) out,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
        out("zmm16") _,
        options(nostack),
    );
}

/// x86-64 built with AVX2 and FMA (and runtime-checked AVX-512F dispatch for R == 12 when `--features avx512`).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
fn kernel<const R: usize>(x: &[f32], xs: usize, k: usize, panel: &[f32], bias: &[f32], out: &mut [[f32; NR]; R]) {
    #[cfg(any(target_feature = "avx512f", feature = "avx512"))]
    if R == 12 && std::arch::is_x86_feature_detected!("avx512f") {
        unsafe { kernel_avx512_r12(x.as_ptr(), xs, k, panel.as_ptr(), bias.as_ptr(), out.as_mut_ptr()) };
        return;
    }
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

/// exp over a slice (vectorised: AVX-512 16-wide / AVX2 8-wide on x86_64, 4x-unrolled NEON 16-wide on aarch64, SIMD128 on wasm32).
pub fn exp_slice(x: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon_elem::exp_slice_neon(x) };
        return;
    }
    #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512f", feature = "avx512")))]
    if x.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
        let n16 = x.len() / 16;
        unsafe { avx512_elem::exp_slice_avx512(x.as_mut_ptr(), n16) };
        for v in &mut x[n16 * 16..] {
            *v = exp_f32(*v);
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        let mut ch = x.chunks_exact_mut(8);
        for c in &mut ch {
            let c: &mut [f32; 8] = c.try_into().unwrap();
            simd::exp8(c);
        }
        for v in ch.into_remainder() {
            *v = exp_f32(*v);
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        let mut ch = x.chunks_exact_mut(4);
        for c in &mut ch {
            let c: &mut [f32; 4] = c.try_into().unwrap();
            simd::exp4(c);
        }
        for v in ch.into_remainder() {
            *v = exp_f32(*v);
        }
    }
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx512f", feature = "avx512")))]
pub(crate) mod avx512_elem {
    #[repr(C, align(64))]
    pub(crate) struct ElemConsts {
        pub lo: f32,       // 0
        pub hi: f32,       // 4
        pub log2e: f32,    // 8
        pub half: f32,     // 12
        pub c1: f32,       // 16
        pub c2: f32,       // 20
        pub p0: f32,       // 24
        pub p1: f32,       // 28
        pub p2: f32,       // 32
        pub p3: f32,       // 36
        pub p4: f32,       // 40
        pub p5: f32,       // 44
        pub one: f32,      // 48
        pub two: f32,      // 52
        pub bias127: i32,  // 56
        pub scale127: f32, // 60
    }

    pub(crate) static CONSTS: ElemConsts = ElemConsts {
        lo: -87.3,
        hi: 88.3,
        log2e: std::f32::consts::LOG2_E,
        half: 0.5,
        c1: 0.693_359_4,
        c2: -2.121_944_4e-4,
        p0: 1.987_569_1e-4,
        p1: 1.398_199_9e-3,
        p2: 8.333_452e-3,
        p3: 4.166_579_6e-2,
        p4: 1.666_666_5e-1,
        p5: 5.000_000_1e-1,
        one: 1.0,
        two: 2.0,
        bias127: 127,
        scale127: 127.0,
    };

    #[inline(always)]
    pub unsafe fn exp_slice_avx512(x: *mut f32, n16: usize) {
        if n16 == 0 {
            return;
        }
        let cp = &CONSTS as *const ElemConsts;
        core::arch::asm!(
            "vbroadcastss zmm17, dword ptr [{c}]",
            "vbroadcastss zmm18, dword ptr [{c} + 4]",
            "vbroadcastss zmm19, dword ptr [{c} + 8]",
            "vbroadcastss zmm20, dword ptr [{c} + 12]",
            "vbroadcastss zmm21, dword ptr [{c} + 16]",
            "vbroadcastss zmm22, dword ptr [{c} + 20]",
            "vbroadcastss zmm23, dword ptr [{c} + 24]",
            "vbroadcastss zmm24, dword ptr [{c} + 28]",
            "vbroadcastss zmm25, dword ptr [{c} + 32]",
            "vbroadcastss zmm26, dword ptr [{c} + 36]",
            "vbroadcastss zmm27, dword ptr [{c} + 40]",
            "vbroadcastss zmm28, dword ptr [{c} + 44]",
            "vbroadcastss zmm29, dword ptr [{c} + 48]",
            "vpbroadcastd zmm31, dword ptr [{c} + 56]",
            "2:",
            "vmovups zmm1, [{xp}]",
            "vmaxps zmm1, zmm1, zmm17",
            "vminps zmm1, zmm1, zmm18",
            "vmovaps zmm2, zmm20",
            "vfmadd231ps zmm2, zmm1, zmm19",
            "vrndscaleps zmm2, zmm2, 9",
            "vmovaps zmm3, zmm1",
            "vfnmadd231ps zmm3, zmm2, zmm21",
            "vfnmadd231ps zmm3, zmm2, zmm22",
            "vmovaps zmm4, zmm23",
            "vfmadd213ps zmm4, zmm3, zmm24",
            "vfmadd213ps zmm4, zmm3, zmm25",
            "vfmadd213ps zmm4, zmm3, zmm26",
            "vfmadd213ps zmm4, zmm3, zmm27",
            "vfmadd213ps zmm4, zmm3, zmm28",
            "vmulps zmm4, zmm4, zmm3",
            "vfmadd213ps zmm4, zmm3, zmm3",
            "vaddps zmm4, zmm4, zmm29",
            "vcvttps2dq zmm5, zmm2",
            "vpaddd zmm5, zmm5, zmm31",
            "vpslld zmm5, zmm5, 23",
            "vmulps zmm4, zmm4, zmm5",
            "vmovups [{xp}], zmm4",
            "add {xp}, 64",
            "dec {cnt}",
            "jnz 2b",
            xp = inout(reg) x => _,
            cnt = inout(reg) n16 => _,
            c = in(reg) cp,
            out("zmm1") _, out("zmm2") _, out("zmm3") _, out("zmm4") _, out("zmm5") _,
            out("zmm17") _, out("zmm18") _, out("zmm19") _, out("zmm20") _,
            out("zmm21") _, out("zmm22") _, out("zmm23") _, out("zmm24") _,
            out("zmm25") _, out("zmm26") _, out("zmm27") _, out("zmm28") _,
            out("zmm29") _, out("zmm31") _,
            options(nostack),
        );
    }

    #[inline(always)]
    pub unsafe fn silu_slice_avx512(x: *mut f32, n16: usize) {
        if n16 == 0 {
            return;
        }
        let cp = &CONSTS as *const ElemConsts;
        core::arch::asm!(
            "vpxord zmm16, zmm16, zmm16",
            "vbroadcastss zmm17, dword ptr [{c}]",
            "vbroadcastss zmm18, dword ptr [{c} + 4]",
            "vbroadcastss zmm19, dword ptr [{c} + 8]",
            "vbroadcastss zmm20, dword ptr [{c} + 12]",
            "vbroadcastss zmm21, dword ptr [{c} + 16]",
            "vbroadcastss zmm22, dword ptr [{c} + 20]",
            "vbroadcastss zmm23, dword ptr [{c} + 24]",
            "vbroadcastss zmm24, dword ptr [{c} + 28]",
            "vbroadcastss zmm25, dword ptr [{c} + 32]",
            "vbroadcastss zmm26, dword ptr [{c} + 36]",
            "vbroadcastss zmm27, dword ptr [{c} + 40]",
            "vbroadcastss zmm28, dword ptr [{c} + 44]",
            "vbroadcastss zmm29, dword ptr [{c} + 48]",
            "vbroadcastss zmm30, dword ptr [{c} + 52]",
            "vpbroadcastd zmm31, dword ptr [{c} + 56]",
            "2:",
            "vmovups zmm0, [{xp}]",
            "vsubps zmm1, zmm16, zmm0",
            "vmaxps zmm1, zmm1, zmm17",
            "vminps zmm1, zmm1, zmm18",
            "vmovaps zmm2, zmm20",
            "vfmadd231ps zmm2, zmm1, zmm19",
            "vrndscaleps zmm2, zmm2, 9",
            "vmovaps zmm3, zmm1",
            "vfnmadd231ps zmm3, zmm2, zmm21",
            "vfnmadd231ps zmm3, zmm2, zmm22",
            "vmovaps zmm4, zmm23",
            "vfmadd213ps zmm4, zmm3, zmm24",
            "vfmadd213ps zmm4, zmm3, zmm25",
            "vfmadd213ps zmm4, zmm3, zmm26",
            "vfmadd213ps zmm4, zmm3, zmm27",
            "vfmadd213ps zmm4, zmm3, zmm28",
            "vmulps zmm4, zmm4, zmm3",
            "vfmadd213ps zmm4, zmm3, zmm3",
            "vaddps zmm4, zmm4, zmm29",
            "vcvttps2dq zmm5, zmm2",
            "vpaddd zmm5, zmm5, zmm31",
            "vpslld zmm5, zmm5, 23",
            "vmulps zmm4, zmm4, zmm5",
            "vaddps zmm4, zmm4, zmm29",
            "vrcp14ps zmm5, zmm4",
            "vmovaps zmm6, zmm30",
            "vfnmadd231ps zmm6, zmm4, zmm5",
            "vmulps zmm5, zmm5, zmm6",
            "vmulps zmm0, zmm0, zmm5",
            "vmovups [{xp}], zmm0",
            "add {xp}, 64",
            "dec {cnt}",
            "jnz 2b",
            xp = inout(reg) x => _,
            cnt = inout(reg) n16 => _,
            c = in(reg) cp,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _,
            out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _, out("zmm20") _,
            out("zmm21") _, out("zmm22") _, out("zmm23") _, out("zmm24") _,
            out("zmm25") _, out("zmm26") _, out("zmm27") _, out("zmm28") _,
            out("zmm29") _, out("zmm30") _, out("zmm31") _,
            options(nostack),
        );
    }

    #[inline(always)]
    pub unsafe fn silu_gate_row_avx512(a: *const f32, g: *const f32, o: *mut f32, n16: usize) {
        if n16 == 0 {
            return;
        }
        let cp = &CONSTS as *const ElemConsts;
        core::arch::asm!(
            "vpxord zmm16, zmm16, zmm16",
            "vbroadcastss zmm17, dword ptr [{c}]",
            "vbroadcastss zmm18, dword ptr [{c} + 4]",
            "vbroadcastss zmm19, dword ptr [{c} + 8]",
            "vbroadcastss zmm20, dword ptr [{c} + 12]",
            "vbroadcastss zmm21, dword ptr [{c} + 16]",
            "vbroadcastss zmm22, dword ptr [{c} + 20]",
            "vbroadcastss zmm23, dword ptr [{c} + 24]",
            "vbroadcastss zmm24, dword ptr [{c} + 28]",
            "vbroadcastss zmm25, dword ptr [{c} + 32]",
            "vbroadcastss zmm26, dword ptr [{c} + 36]",
            "vbroadcastss zmm27, dword ptr [{c} + 40]",
            "vbroadcastss zmm28, dword ptr [{c} + 44]",
            "vbroadcastss zmm29, dword ptr [{c} + 48]",
            "vbroadcastss zmm30, dword ptr [{c} + 52]",
            "vpbroadcastd zmm31, dword ptr [{c} + 56]",
            "2:",
            "vmovups zmm0, [{gp}]",
            "vsubps zmm1, zmm16, zmm0",
            "vmaxps zmm1, zmm1, zmm17",
            "vminps zmm1, zmm1, zmm18",
            "vmovaps zmm2, zmm20",
            "vfmadd231ps zmm2, zmm1, zmm19",
            "vrndscaleps zmm2, zmm2, 9",
            "vmovaps zmm3, zmm1",
            "vfnmadd231ps zmm3, zmm2, zmm21",
            "vfnmadd231ps zmm3, zmm2, zmm22",
            "vmovaps zmm4, zmm23",
            "vfmadd213ps zmm4, zmm3, zmm24",
            "vfmadd213ps zmm4, zmm3, zmm25",
            "vfmadd213ps zmm4, zmm3, zmm26",
            "vfmadd213ps zmm4, zmm3, zmm27",
            "vfmadd213ps zmm4, zmm3, zmm28",
            "vmulps zmm4, zmm4, zmm3",
            "vfmadd213ps zmm4, zmm3, zmm3",
            "vaddps zmm4, zmm4, zmm29",
            "vcvttps2dq zmm5, zmm2",
            "vpaddd zmm5, zmm5, zmm31",
            "vpslld zmm5, zmm5, 23",
            "vmulps zmm4, zmm4, zmm5",
            "vaddps zmm4, zmm4, zmm29",
            "vrcp14ps zmm5, zmm4",
            "vmovaps zmm6, zmm30",
            "vfnmadd231ps zmm6, zmm4, zmm5",
            "vmulps zmm5, zmm5, zmm6",
            "vmulps zmm0, zmm0, zmm5",
            "vmulps zmm0, zmm0, [{ap}]",
            "vmovups [{op}], zmm0",
            "add {ap}, 64",
            "add {gp}, 64",
            "add {op}, 64",
            "dec {cnt}",
            "jnz 2b",
            ap = inout(reg) a => _,
            gp = inout(reg) g => _,
            op = inout(reg) o => _,
            cnt = inout(reg) n16 => _,
            c = in(reg) cp,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _,
            out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _, out("zmm20") _,
            out("zmm21") _, out("zmm22") _, out("zmm23") _, out("zmm24") _,
            out("zmm25") _, out("zmm26") _, out("zmm27") _, out("zmm28") _,
            out("zmm29") _, out("zmm30") _, out("zmm31") _,
            options(nostack),
        );
    }

    /// Fused AVX-512F RMSNorm + RoPE for a single head of width 64 (`a[0..32], b[0..32]` in 4 ZMMs, 1 load + 1 store).
    #[inline(always)]
    pub unsafe fn rms_norm_rope_64_avx512(x: *mut f32, w: *const f32, cos: *const f32, sin: *const f32, eps: f32) {
        #[repr(C)]
        struct RmsC {
            inv64: f32, // 0
            eps: f32,   // 4
            one: f32,   // 8
        }
        let rc = RmsC { inv64: 1.0 / 64.0, eps, one: 1.0 };
        core::arch::asm!(
            "vmovups zmm0, [{xp}]",
            "vmovups zmm1, [{xp} + 64]",
            "vmovups zmm2, [{xp} + 128]",
            "vmovups zmm3, [{xp} + 192]",
            "vmulps zmm4, zmm0, zmm0",
            "vfmadd231ps zmm4, zmm1, zmm1",
            "vfmadd231ps zmm4, zmm2, zmm2",
            "vfmadd231ps zmm4, zmm3, zmm3",
            "vextractf64x4 ymm5, zmm4, 1",
            "vaddps ymm4, ymm4, ymm5",
            "vextractf128 xmm5, ymm4, 1",
            "vaddps xmm4, xmm4, xmm5",
            "vshufps xmm5, xmm4, xmm4, 0x4E",
            "vaddps xmm4, xmm4, xmm5",
            "vshufps xmm5, xmm4, xmm4, 0xB1",
            "vaddps xmm4, xmm4, xmm5",
            "vmulss xmm4, xmm4, dword ptr [{rc}]",
            "vaddss xmm4, xmm4, dword ptr [{rc} + 4]",
            "vsqrtss xmm4, xmm4, xmm4",
            "vmovss xmm5, dword ptr [{rc} + 8]",
            "vdivss xmm4, xmm5, xmm4",
            "vbroadcastss zmm4, xmm4",
            "vmulps zmm0, zmm0, zmm4", "vmulps zmm0, zmm0, [{wp}]",
            "vmulps zmm1, zmm1, zmm4", "vmulps zmm1, zmm1, [{wp} + 64]",
            "vmulps zmm2, zmm2, zmm4", "vmulps zmm2, zmm2, [{wp} + 128]",
            "vmulps zmm3, zmm3, zmm4", "vmulps zmm3, zmm3, [{wp} + 192]",
            "vmovups zmm5, [{cp}]",
            "vmovups zmm6, [{sp}]",
            "vmulps zmm7, zmm0, zmm5", "vfnmadd231ps zmm7, zmm2, zmm6",
            "vmulps zmm8, zmm0, zmm6", "vfmadd231ps zmm8, zmm2, zmm5",
            "vmovups [{xp}], zmm7",
            "vmovups [{xp} + 128], zmm8",
            "vmovups zmm5, [{cp} + 64]",
            "vmovups zmm6, [{sp} + 64]",
            "vmulps zmm7, zmm1, zmm5", "vfnmadd231ps zmm7, zmm3, zmm6",
            "vmulps zmm8, zmm1, zmm6", "vfmadd231ps zmm8, zmm3, zmm5",
            "vmovups [{xp} + 64], zmm7",
            "vmovups [{xp} + 192], zmm8",
            xp = in(reg) x,
            wp = in(reg) w,
            cp = in(reg) cos,
            sp = in(reg) sin,
            rc = in(reg) &rc,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _, out("zmm8") _,
            options(nostack),
        );
    }

    /// Single-pass AVX-512 softmax-to-u8: computes `mx = max(s[0..g])`, then streams 16 floats at a time:
    /// `ev = exp16(s - mx)`, accumulates `sum += ev`, and packs `round(ev * 127.0) -> u8` directly via `vpmovusdb`.
    /// Never writes `exp` back to RAM! Returns `sum`.
    #[inline(always)]
    pub unsafe fn softmax_row_to_u8_avx512(s: *const f32, g: usize, p_u8: *mut u8) -> f32 {
        let n16 = g / 16;
        let mut mx = f32::NEG_INFINITY;
        if n16 > 0 {
            let mut m_arr = [f32::NEG_INFINITY; 16];
            core::arch::asm!(
                "vmovups zmm0, [{mo}]",
                "2:",
                "vmaxps zmm0, zmm0, [{sp}]",
                "add {sp}, 64",
                "dec {cnt}",
                "jnz 2b",
                "vmovups [{mo}], zmm0",
                sp = inout(reg) s => _,
                cnt = inout(reg) n16 => _,
                mo = in(reg) m_arr.as_mut_ptr(),
                out("zmm0") _,
                options(nostack),
            );
            for &v in &m_arr {
                if v > mx {
                    mx = v;
                }
            }
        }
        for j in n16 * 16..g {
            let v = *s.add(j);
            if v > mx {
                mx = v;
            }
        }
        let mut sum = 0f32;
        if n16 > 0 {
            let cp = &CONSTS as *const ElemConsts;
            let mut sum_arr = [0f32; 16];
            core::arch::asm!(
                "vpxord zmm0, zmm0, zmm0",
                "vbroadcastss zmm16, dword ptr [{mxp}]",
                "vbroadcastss zmm17, dword ptr [{c}]",
                "vbroadcastss zmm18, dword ptr [{c} + 4]",
                "vbroadcastss zmm19, dword ptr [{c} + 8]",
                "vbroadcastss zmm20, dword ptr [{c} + 12]",
                "vbroadcastss zmm21, dword ptr [{c} + 16]",
                "vbroadcastss zmm22, dword ptr [{c} + 20]",
                "vbroadcastss zmm23, dword ptr [{c} + 24]",
                "vbroadcastss zmm24, dword ptr [{c} + 28]",
                "vbroadcastss zmm25, dword ptr [{c} + 32]",
                "vbroadcastss zmm26, dword ptr [{c} + 36]",
                "vbroadcastss zmm27, dword ptr [{c} + 40]",
                "vbroadcastss zmm28, dword ptr [{c} + 44]",
                "vbroadcastss zmm29, dword ptr [{c} + 48]",
                "vbroadcastss zmm30, dword ptr [{c} + 60]",
                "vpbroadcastd zmm31, dword ptr [{c} + 56]",
                "2:",
                "vmovups zmm1, [{sp}]",
                "vsubps zmm1, zmm1, zmm16",
                "vmaxps zmm1, zmm1, zmm17",
                "vminps zmm1, zmm1, zmm18",
                "vmovaps zmm2, zmm20",
                "vfmadd231ps zmm2, zmm1, zmm19",
                "vrndscaleps zmm2, zmm2, 9",
                "vmovaps zmm3, zmm1",
                "vfnmadd231ps zmm3, zmm2, zmm21",
                "vfnmadd231ps zmm3, zmm2, zmm22",
                "vmovaps zmm4, zmm23",
                "vfmadd213ps zmm4, zmm3, zmm24",
                "vfmadd213ps zmm4, zmm3, zmm25",
                "vfmadd213ps zmm4, zmm3, zmm26",
                "vfmadd213ps zmm4, zmm3, zmm27",
                "vfmadd213ps zmm4, zmm3, zmm28",
                "vmulps zmm4, zmm4, zmm3",
                "vfmadd213ps zmm4, zmm3, zmm3",
                "vaddps zmm4, zmm4, zmm29",
                "vcvttps2dq zmm5, zmm2",
                "vpaddd zmm5, zmm5, zmm31",
                "vpslld zmm5, zmm5, 23",
                "vmulps zmm4, zmm4, zmm5",
                "vaddps zmm0, zmm0, zmm4",
                "vmulps zmm4, zmm4, zmm30",
                "vcvtps2dq zmm4, zmm4",
                "vpmovusdb [{dp}], zmm4",
                "add {sp}, 64",
                "add {dp}, 16",
                "dec {cnt}",
                "jnz 2b",
                "vmovups [{so}], zmm0",
                sp = inout(reg) s => _,
                dp = inout(reg) p_u8 => _,
                cnt = inout(reg) n16 => _,
                c = in(reg) cp,
                mxp = in(reg) &mx,
                so = in(reg) sum_arr.as_mut_ptr(),
                out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _, out("zmm4") _, out("zmm5") _,
                out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _, out("zmm20") _,
                out("zmm21") _, out("zmm22") _, out("zmm23") _, out("zmm24") _,
                out("zmm25") _, out("zmm26") _, out("zmm27") _, out("zmm28") _,
                out("zmm29") _, out("zmm30") _, out("zmm31") _,
                options(nostack),
            );
            sum = super::sum16(&sum_arr);
        }
        for j in n16 * 16..g {
            let e = super::exp_f32(*s.add(j) - mx);
            sum += e;
            *p_u8.add(j) = (e * 127.0 + 0.5) as u8;
        }
        sum
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon_elem {
    use std::arch::aarch64::*;
    const C1: f32 = 0.693_359_4;
    const C2: f32 = -2.121_944_4e-4;
    const P: [f32; 6] = [1.987_569_1e-4, 1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 5.000_000_1e-1];

    /// 4x-unrolled NEON exp (16 floats in parallel across all 4 Firestorm/Avalanche FMA pipes!).
    #[inline(always)]
    unsafe fn exp_x4(mut x0: float32x4_t, mut x1: float32x4_t, mut x2: float32x4_t, mut x3: float32x4_t)
                     -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
        let lo = vdupq_n_f32(-87.3);
        let hi = vdupq_n_f32(88.3);
        let half = vdupq_n_f32(0.5);
        let one = vdupq_n_f32(1.0);
        let b127 = vdupq_n_s32(127);

        x0 = vminq_f32(vmaxq_f32(x0, lo), hi);
        x1 = vminq_f32(vmaxq_f32(x1, lo), hi);
        x2 = vminq_f32(vmaxq_f32(x2, lo), hi);
        x3 = vminq_f32(vmaxq_f32(x3, lo), hi);

        let fx0 = vrndmq_f32(vfmaq_n_f32(half, x0, std::f32::consts::LOG2_E));
        let fx1 = vrndmq_f32(vfmaq_n_f32(half, x1, std::f32::consts::LOG2_E));
        let fx2 = vrndmq_f32(vfmaq_n_f32(half, x2, std::f32::consts::LOG2_E));
        let fx3 = vrndmq_f32(vfmaq_n_f32(half, x3, std::f32::consts::LOG2_E));

        let r0 = vfmsq_n_f32(vfmsq_n_f32(x0, fx0, C1), fx0, C2);
        let r1 = vfmsq_n_f32(vfmsq_n_f32(x1, fx1, C1), fx1, C2);
        let r2 = vfmsq_n_f32(vfmsq_n_f32(x2, fx2, C1), fx2, C2);
        let r3 = vfmsq_n_f32(vfmsq_n_f32(x3, fx3, C1), fx3, C2);

        let mut y0 = vdupq_n_f32(P[0]);
        let mut y1 = y0;
        let mut y2 = y0;
        let mut y3 = y0;
        for &c in &P[1..] {
            let vc = vdupq_n_f32(c);
            y0 = vfmaq_f32(vc, y0, r0);
            y1 = vfmaq_f32(vc, y1, r1);
            y2 = vfmaq_f32(vc, y2, r2);
            y3 = vfmaq_f32(vc, y3, r3);
        }
        y0 = vaddq_f32(vfmaq_f32(r0, vmulq_f32(y0, r0), r0), one);
        y1 = vaddq_f32(vfmaq_f32(r1, vmulq_f32(y1, r1), r1), one);
        y2 = vaddq_f32(vfmaq_f32(r2, vmulq_f32(y2, r2), r2), one);
        y3 = vaddq_f32(vfmaq_f32(r3, vmulq_f32(y3, r3), r3), one);

        let e0 = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(fx0), b127));
        let e1 = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(fx1), b127));
        let e2 = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(fx2), b127));
        let e3 = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(fx3), b127));

        (
            vmulq_f32(y0, vreinterpretq_f32_s32(e0)),
            vmulq_f32(y1, vreinterpretq_f32_s32(e1)),
            vmulq_f32(y2, vreinterpretq_f32_s32(e2)),
            vmulq_f32(y3, vreinterpretq_f32_s32(e3)),
        )
    }

    #[inline(always)]
    unsafe fn rcp_f32(d: float32x4_t) -> float32x4_t {
        let mut r = vrecpeq_f32(d);
        r = vmulq_f32(r, vrecpsq_f32(d, r));
        vmulq_f32(r, vrecpsq_f32(d, r))
    }

    #[inline(always)]
    pub unsafe fn exp_slice_neon(x: &mut [f32]) {
        let len = x.len();
        let p = x.as_mut_ptr();
        let mut i = 0;
        while i + 16 <= len {
            let (e0, e1, e2, e3) = exp_x4(vld1q_f32(p.add(i)), vld1q_f32(p.add(i + 4)),
                                          vld1q_f32(p.add(i + 8)), vld1q_f32(p.add(i + 12)));
            vst1q_f32(p.add(i), e0);
            vst1q_f32(p.add(i + 4), e1);
            vst1q_f32(p.add(i + 8), e2);
            vst1q_f32(p.add(i + 12), e3);
            i += 16;
        }
        while i + 4 <= len {
            let c: &mut [f32; 4] = (&mut x[i..i + 4]).try_into().unwrap();
            super::simd::exp4(c);
            i += 4;
        }
        while i < len {
            x[i] = super::exp_f32(x[i]);
            i += 1;
        }
    }

    #[inline(always)]
    pub unsafe fn silu_slice_neon(x: &mut [f32]) {
        let len = x.len();
        let p = x.as_mut_ptr();
        let one = vdupq_n_f32(1.0);
        let mut i = 0;
        while i + 16 <= len {
            let v0 = vld1q_f32(p.add(i));
            let v1 = vld1q_f32(p.add(i + 4));
            let v2 = vld1q_f32(p.add(i + 8));
            let v3 = vld1q_f32(p.add(i + 12));
            let (e0, e1, e2, e3) = exp_x4(vnegq_f32(v0), vnegq_f32(v1), vnegq_f32(v2), vnegq_f32(v3));
            vst1q_f32(p.add(i), vmulq_f32(v0, rcp_f32(vaddq_f32(one, e0))));
            vst1q_f32(p.add(i + 4), vmulq_f32(v1, rcp_f32(vaddq_f32(one, e1))));
            vst1q_f32(p.add(i + 8), vmulq_f32(v2, rcp_f32(vaddq_f32(one, e2))));
            vst1q_f32(p.add(i + 12), vmulq_f32(v3, rcp_f32(vaddq_f32(one, e3))));
            i += 16;
        }
        while i < len {
            x[i] /= 1.0 + super::exp_f32(-x[i]);
            i += 1;
        }
    }

    #[inline(always)]
    pub unsafe fn silu_gate_row_neon(a: &[f32], g: &[f32], o: &mut [f32]) {
        let len = o.len();
        let (ap, gp, op) = (a.as_ptr(), g.as_ptr(), o.as_mut_ptr());
        let one = vdupq_n_f32(1.0);
        let mut i = 0;
        while i + 16 <= len {
            let g0 = vld1q_f32(gp.add(i));
            let g1 = vld1q_f32(gp.add(i + 4));
            let g2 = vld1q_f32(gp.add(i + 8));
            let g3 = vld1q_f32(gp.add(i + 12));
            let (e0, e1, e2, e3) = exp_x4(vnegq_f32(g0), vnegq_f32(g1), vnegq_f32(g2), vnegq_f32(g3));
            let s0 = vmulq_f32(vmulq_f32(g0, rcp_f32(vaddq_f32(one, e0))), vld1q_f32(ap.add(i)));
            let s1 = vmulq_f32(vmulq_f32(g1, rcp_f32(vaddq_f32(one, e1))), vld1q_f32(ap.add(i + 4)));
            let s2 = vmulq_f32(vmulq_f32(g2, rcp_f32(vaddq_f32(one, e2))), vld1q_f32(ap.add(i + 8)));
            let s3 = vmulq_f32(vmulq_f32(g3, rcp_f32(vaddq_f32(one, e3))), vld1q_f32(ap.add(i + 12)));
            vst1q_f32(op.add(i), s0);
            vst1q_f32(op.add(i + 4), s1);
            vst1q_f32(op.add(i + 8), s2);
            vst1q_f32(op.add(i + 12), s3);
            i += 16;
        }
        while i < len {
            o[i] = (g[i] / (1.0 + super::exp_f32(-g[i]))) * a[i];
            i += 1;
        }
    }

    #[inline(always)]
    pub unsafe fn softmax_row_neon(s: &mut [f32]) {
        let len = s.len();
        let p = s.as_mut_ptr();
        let mut m0 = vdupq_n_f32(f32::NEG_INFINITY);
        let (mut m1, mut m2, mut m3) = (m0, m0, m0);
        let mut i = 0;
        while i + 16 <= len {
            m0 = vmaxq_f32(m0, vld1q_f32(p.add(i)));
            m1 = vmaxq_f32(m1, vld1q_f32(p.add(i + 4)));
            m2 = vmaxq_f32(m2, vld1q_f32(p.add(i + 8)));
            m3 = vmaxq_f32(m3, vld1q_f32(p.add(i + 12)));
            i += 16;
        }
        let mut mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        while i < len {
            mx = mx.max(*p.add(i));
            i += 1;
        }
        let vmx = vdupq_n_f32(mx);
        let mut a0 = vdupq_n_f32(0.0);
        let (mut a1, mut a2, mut a3) = (a0, a0, a0);
        i = 0;
        while i + 16 <= len {
            let (e0, e1, e2, e3) = exp_x4(
                vsubq_f32(vld1q_f32(p.add(i)), vmx),
                vsubq_f32(vld1q_f32(p.add(i + 4)), vmx),
                vsubq_f32(vld1q_f32(p.add(i + 8)), vmx),
                vsubq_f32(vld1q_f32(p.add(i + 12)), vmx),
            );
            vst1q_f32(p.add(i), e0);
            vst1q_f32(p.add(i + 4), e1);
            vst1q_f32(p.add(i + 8), e2);
            vst1q_f32(p.add(i + 12), e3);
            a0 = vaddq_f32(a0, e0);
            a1 = vaddq_f32(a1, e1);
            a2 = vaddq_f32(a2, e2);
            a3 = vaddq_f32(a3, e3);
            i += 16;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        while i < len {
            let e = super::exp_f32(*p.add(i) - mx);
            *p.add(i) = e;
            sum += e;
            i += 1;
        }
        let inv = 1.0 / sum;
        let vinv = vdupq_n_f32(inv);
        i = 0;
        while i + 16 <= len {
            vst1q_f32(p.add(i), vmulq_f32(vld1q_f32(p.add(i)), vinv));
            vst1q_f32(p.add(i + 4), vmulq_f32(vld1q_f32(p.add(i + 4)), vinv));
            vst1q_f32(p.add(i + 8), vmulq_f32(vld1q_f32(p.add(i + 8)), vinv));
            vst1q_f32(p.add(i + 12), vmulq_f32(vld1q_f32(p.add(i + 12)), vinv));
            i += 16;
        }
        while i < len {
            *p.add(i) *= inv;
            i += 1;
        }
    }

    /// Single-pass 4x-unrolled NEON softmax-to-u8: never writes `exp` back to RAM! Returns `sum`.
    #[inline(always)]
    pub unsafe fn softmax_row_to_u8_neon(s: *const f32, g: usize, p_u8: *mut u8) -> f32 {
        let mut m0 = vdupq_n_f32(f32::NEG_INFINITY);
        let (mut m1, mut m2, mut m3) = (m0, m0, m0);
        let mut i = 0;
        while i + 16 <= g {
            m0 = vmaxq_f32(m0, vld1q_f32(s.add(i)));
            m1 = vmaxq_f32(m1, vld1q_f32(s.add(i + 4)));
            m2 = vmaxq_f32(m2, vld1q_f32(s.add(i + 8)));
            m3 = vmaxq_f32(m3, vld1q_f32(s.add(i + 12)));
            i += 16;
        }
        let mut mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        while i < g {
            mx = mx.max(*s.add(i));
            i += 1;
        }
        let vmx = vdupq_n_f32(mx);
        let s127 = vdupq_n_f32(127.0);
        let mut a0 = vdupq_n_f32(0.0);
        let (mut a1, mut a2, mut a3) = (a0, a0, a0);
        i = 0;
        while i + 16 <= g {
            let (e0, e1, e2, e3) = exp_x4(
                vsubq_f32(vld1q_f32(s.add(i)), vmx),
                vsubq_f32(vld1q_f32(s.add(i + 4)), vmx),
                vsubq_f32(vld1q_f32(s.add(i + 8)), vmx),
                vsubq_f32(vld1q_f32(s.add(i + 12)), vmx),
            );
            a0 = vaddq_f32(a0, e0);
            a1 = vaddq_f32(a1, e1);
            a2 = vaddq_f32(a2, e2);
            a3 = vaddq_f32(a3, e3);
            let q0 = vqmovun_s32(vcvtnq_s32_f32(vmulq_f32(e0, s127)));
            let q1 = vqmovun_s32(vcvtnq_s32_f32(vmulq_f32(e1, s127)));
            let q2 = vqmovun_s32(vcvtnq_s32_f32(vmulq_f32(e2, s127)));
            let q3 = vqmovun_s32(vcvtnq_s32_f32(vmulq_f32(e3, s127)));
            let lo = vqmovn_u16(vcombine_u16(q0, q1));
            let hi = vqmovn_u16(vcombine_u16(q2, q3));
            vst1q_u8(p_u8.add(i), vcombine_u8(lo, hi));
            i += 16;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        while i < g {
            let e = super::exp_f32(*s.add(i) - mx);
            sum += e;
            *p_u8.add(i) = (e * 127.0 + 0.5) as u8;
            i += 1;
        }
        sum
    }

    #[inline(always)]
    pub unsafe fn rms_norm_rope_64_neon(x: *mut f32, w: *const f32, cos: *const f32, sin: *const f32, eps: f32) {
        let mut ss0 = vdupq_n_f32(0.0);
        let (mut ss1, mut ss2, mut ss3) = (ss0, ss0, ss0);
        for k in 0..4 {
            let o = k * 16;
            let v0 = vld1q_f32(x.add(o));
            let v1 = vld1q_f32(x.add(o + 4));
            let v2 = vld1q_f32(x.add(o + 8));
            let v3 = vld1q_f32(x.add(o + 12));
            ss0 = vfmaq_f32(ss0, v0, v0);
            ss1 = vfmaq_f32(ss1, v1, v1);
            ss2 = vfmaq_f32(ss2, v2, v2);
            ss3 = vfmaq_f32(ss3, v3, v3);
        }
        let ss = vaddvq_f32(vaddq_f32(vaddq_f32(ss0, ss1), vaddq_f32(ss2, ss3)));
        let inv = vdupq_n_f32(1.0 / (ss * (1.0 / 64.0) + eps).sqrt());
        for k in 0..8 {
            let o = k * 4;
            let a = vmulq_f32(vmulq_f32(vld1q_f32(x.add(o)), inv), vld1q_f32(w.add(o)));
            let b = vmulq_f32(vmulq_f32(vld1q_f32(x.add(32 + o)), inv), vld1q_f32(w.add(32 + o)));
            let c = vld1q_f32(cos.add(o));
            let s = vld1q_f32(sin.add(o));
            vst1q_f32(x.add(o), vfmsq_f32(vmulq_f32(a, c), b, s));
            vst1q_f32(x.add(32 + o), vfmaq_f32(vmulq_f32(a, s), b, c));
        }
    }
}

/// The same arithmetic as exp_f32, vectorised per architecture.
mod simd {
    #[allow(dead_code)]
    const C1: f32 = 0.693_359_4;
    #[allow(dead_code)]
    const C2: f32 = -2.121_944_4e-4;
    #[allow(dead_code)]
    const P: [f32; 6] = [1.987_569_1e-4, 1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 5.000_000_1e-1];

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    mod imp {
        use super::*;
        use std::arch::x86_64::*;
        #[inline(always)]
        pub fn exp8(v: &mut [f32; 8]) {
            unsafe {
                let x = _mm256_loadu_ps(v.as_ptr());
                let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3)), _mm256_set1_ps(88.3));
                let fx = _mm256_floor_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E), _mm256_set1_ps(0.5)));
                let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(C2), _mm256_fnmadd_ps(fx, _mm256_set1_ps(C1), x));
                let mut y = _mm256_set1_ps(P[0]);
                for &c in &P[1..] {
                    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(c));
                }
                y = _mm256_add_ps(_mm256_fmadd_ps(_mm256_mul_ps(y, r), r, r), _mm256_set1_ps(1.0));
                let e = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(127)));
                _mm256_storeu_ps(v.as_mut_ptr(), _mm256_mul_ps(y, _mm256_castsi256_ps(e)));
            }
        }
        #[inline(always)]
        pub fn exp4(v: &mut [f32; 4]) {
            let mut tmp = [v[0], v[1], v[2], v[3], 0.0, 0.0, 0.0, 0.0];
            exp8(&mut tmp);
            v.copy_from_slice(&tmp[..4]);
        }
    }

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

    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"),
                  all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))))]
    mod imp {
        #[inline(always)]
        pub fn exp4(v: &mut [f32; 4]) {
            for x in v.iter_mut() {
                *x = super::super::exp_f32(*x);
            }
        }
    }

    pub use imp::exp4;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    pub use imp::exp8;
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
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let (ap, bp) = (a.as_ptr(), b.as_ptr());
        let mut s0 = vdupq_n_f32(0.0);
        let (mut s1, mut s2, mut s3) = (s0, s0, s0);
        let mut i = 0;
        while i + 16 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            s1 = vfmaq_f32(s1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
            s2 = vfmaq_f32(s2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
            s3 = vfmaq_f32(s3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
            i += 16;
        }
        while i + 4 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            i += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        return sum;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        use std::arch::x86_64::*;
        let (ap, bp) = (a.as_ptr(), b.as_ptr());
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)), s1);
            i += 16;
        }
        while i + 8 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
            i += 8;
        }
        let s = _mm256_add_ps(s0, s1);
        let lo = _mm256_castps256_ps128(s);
        let hi = _mm256_extractf128_ps::<1>(s);
        let v = _mm_add_ps(lo, hi);
        let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
        let v = _mm_add_ss(v, _mm_shuffle_ps::<0x55>(v, v));
        let mut sum = _mm_cvtss_f32(v);
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        return sum;
    }
    #[allow(unreachable_code)]
    {
        let mut acc = [0f32; 8];
        let mut i = 0;
        while i + 8 <= n {
            for k in 0..8 {
                acc[k] += a[i + k] * b[i + k];
            }
            i += 8;
        }
        let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        while i < n {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }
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

/// Fused in-place RMSNorm + RoPE (uses 4-ZMM AVX-512F or NEON kernel when `x.len() == 64`).
#[inline]
pub fn rms_norm_rope_inplace(x: &mut [f32], w: &[f32], cos: &[f32], sin: &[f32], eps: f32) {
    #[cfg(target_arch = "aarch64")]
    if x.len() == 64 {
        unsafe { neon_elem::rms_norm_rope_64_neon(x.as_mut_ptr(), w.as_ptr(), cos.as_ptr(), sin.as_ptr(), eps) };
        return;
    }
    #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512f", feature = "avx512")))]
    if x.len() == 64 && std::arch::is_x86_feature_detected!("avx512f") {
        unsafe { avx512_elem::rms_norm_rope_64_avx512(x.as_mut_ptr(), w.as_ptr(), cos.as_ptr(), sin.as_ptr(), eps) };
        return;
    }
    rms_norm_inplace(x, w, eps);
    let half = cos.len();
    let (a, b) = x.split_at_mut(half);
    for i in 0..half {
        let (x1, x2) = (a[i], b[i]);
        a[i] = x1 * cos[i] - x2 * sin[i];
        b[i] = x1 * sin[i] + x2 * cos[i];
    }
}

/// RMSNorm of every row of width d.
pub fn rms_norm(x: &[f32], y: &mut [f32], d: usize, w: &[f32], eps: f32) {
    for (xr, yr) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
        rms_norm_row(xr, yr, &w[..d], eps);
    }
}

/// In-place SiLU: x[i] = x[i] / (1 + exp(-x[i])), vectorised via AVX-512 16-wide / 4x-unrolled NEON 16-wide / exp8 / exp4.
pub fn silu_slice(x: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon_elem::silu_slice_neon(x) };
        return;
    }
    #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512f", feature = "avx512")))]
    if x.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
        let n16 = x.len() / 16;
        unsafe { avx512_elem::silu_slice_avx512(x.as_mut_ptr(), n16) };
        for v in &mut x[n16 * 16..] {
            *v /= 1.0 + exp_f32(-*v);
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        let mut ch = x.chunks_exact_mut(8);
        for c in &mut ch {
            let mut neg = [-c[0], -c[1], -c[2], -c[3], -c[4], -c[5], -c[6], -c[7]];
            simd::exp8(&mut neg);
            for i in 0..8 {
                c[i] /= 1.0 + neg[i];
            }
        }
        for v in ch.into_remainder() {
            *v /= 1.0 + exp_f32(-*v);
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        let mut ch = x.chunks_exact_mut(4);
        for c in &mut ch {
            let mut neg = [-c[0], -c[1], -c[2], -c[3]];
            simd::exp4(&mut neg);
            for i in 0..4 {
                c[i] /= 1.0 + neg[i];
            }
        }
        for v in ch.into_remainder() {
            *v /= 1.0 + exp_f32(-*v);
        }
    }
}

/// Gated MLP activation for rows of [a | g] (width 2h): out[r] = silu(g) * a, silu(g) = g / (1 + exp(-g)).
pub fn silu_gate(ag: &[f32], h: usize, out: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512f", feature = "avx512")))]
    let use_avx512 = h >= 16 && std::arch::is_x86_feature_detected!("avx512f");
    for (src, o) in ag.chunks_exact(2 * h).zip(out.chunks_exact_mut(h)) {
        let (a, g) = src.split_at(h);
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { neon_elem::silu_gate_row_neon(a, g, o) };
            continue;
        }
        #[allow(unreachable_code)]
        {
        #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512f", feature = "avx512")))]
        if use_avx512 {
            let n16 = h / 16;
            unsafe { avx512_elem::silu_gate_row_avx512(a.as_ptr(), g.as_ptr(), o.as_mut_ptr(), n16) };
            for i in n16 * 16..h {
                o[i] = (g[i] / (1.0 + exp_f32(-g[i]))) * a[i];
            }
            continue;
        }
        let mut i = 0;
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        while i + 8 <= h {
            let mut neg = [-g[i], -g[i + 1], -g[i + 2], -g[i + 3], -g[i + 4], -g[i + 5], -g[i + 6], -g[i + 7]];
            simd::exp8(&mut neg);
            for k in 0..8 {
                o[i + k] = (g[i + k] / (1.0 + neg[k])) * a[i + k];
            }
            i += 8;
        }
        while i + 4 <= h {
            let mut neg = [-g[i], -g[i + 1], -g[i + 2], -g[i + 3]];
            simd::exp4(&mut neg);
            o[i] = (g[i] / (1.0 + neg[0])) * a[i];
            o[i + 1] = (g[i + 1] / (1.0 + neg[1])) * a[i + 1];
            o[i + 2] = (g[i + 2] / (1.0 + neg[2])) * a[i + 2];
            o[i + 3] = (g[i + 3] / (1.0 + neg[3])) * a[i + 3];
            i += 4;
        }
        while i < h {
            o[i] = (g[i] / (1.0 + exp_f32(-g[i]))) * a[i];
            i += 1;
        }
        }
    }
}

/// In place softmax of one row (4x-unrolled NEON 16-wide on aarch64, AVX2 8-wide on x86_64).
#[inline]
pub fn softmax_row(s: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon_elem::softmax_row_neon(s) };
        return;
    }
    #[allow(unreachable_code)]
    {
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
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    let sum = {
        let mut acc = [0f32; 8];
        let mut ch8 = s.chunks_exact_mut(8);
        for c in &mut ch8 {
            let c8: &mut [f32; 8] = c.try_into().unwrap();
            for i in 0..8 {
                c8[i] -= mx;
            }
            simd::exp8(c8);
            for i in 0..8 {
                acc[i] += c8[i];
            }
        }
        let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        for v in ch8.into_remainder() {
            let e = exp_f32(*v - mx);
            *v = e;
            sum += e;
        }
        sum
    };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    let sum = {
        let mut acc = [0f32; 4];
        let mut ch4 = s.chunks_exact_mut(4);
        for c in &mut ch4 {
            let c4: &mut [f32; 4] = c.try_into().unwrap();
            c4[0] -= mx;
            c4[1] -= mx;
            c4[2] -= mx;
            c4[3] -= mx;
            simd::exp4(c4);
            acc[0] += c4[0];
            acc[1] += c4[1];
            acc[2] += c4[2];
            acc[3] += c4[3];
        }
        let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        for v in ch4.into_remainder() {
            let e = exp_f32(*v - mx);
            *v = e;
            sum += e;
        }
        sum
    };
    let inv = 1.0 / sum;
    for v in s.iter_mut() {
        *v *= inv;
    }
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
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    {
        let w3 = 3 * d;
        let (qo, ko, vo) = (h * dh, d + h * dh, 2 * d + h * dh);
        let _ = (kp, vp);
        assert!(qkv.len() >= n * w3 && olen >= n * d && s.len() >= n.min(QB) * n);
        let mut i0 = 0;
        while i0 < n {
            let qb = QB.min(n - i0);
            accel::cblas_sgemm(101, 111, 112, qb as i32, n as i32, dh as i32, 1.0, qkv[i0 * w3 + qo..].as_ptr(),
                               w3 as i32, qkv[ko..].as_ptr(), w3 as i32, 0.0, s.as_mut_ptr(), n as i32);
            for row in s[..qb * n].chunks_exact_mut(n) {
                softmax_row(row);
            }
            accel::cblas_sgemm(101, 111, 111, qb as i32, dh as i32, n as i32, 1.0, s.as_ptr(), n as i32,
                               qkv[vo..].as_ptr(), w3 as i32, 0.0, out.add(i0 * d + qo), d as i32);
            i0 += qb;
        }
        return;
    }
    #[allow(unreachable_code)]
    {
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
}

/// One query block [i0, i0 + qb) of one head of `attention`, using Accelerate AMX on macOS or prepacked K/V panels.
#[allow(clippy::too_many_arguments)]
pub unsafe fn attention_head_qblock(qkv: &[f32], n: usize, d: usize, dh: usize, h: usize, i0: usize, qb: usize,
                                    kp: &[f32], vp: &[f32], s: &mut [f32], out: *mut f32, olen: usize) {
    let w3 = 3 * d;
    let (qo, ko, vo) = (h * dh, d + h * dh, 2 * d + h * dh);
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    {
        let _ = (kp, vp);
        assert!(qkv.len() >= n * w3 && olen >= (i0 + qb) * d && s.len() >= qb * n);
        accel::cblas_sgemm(101, 111, 112, qb as i32, n as i32, dh as i32, 1.0, qkv[i0 * w3 + qo..].as_ptr(),
                           w3 as i32, qkv[ko..].as_ptr(), w3 as i32, 0.0, s.as_mut_ptr(), n as i32);
        for row in s[..qb * n].chunks_exact_mut(n) {
            softmax_row(row);
        }
        accel::cblas_sgemm(101, 111, 111, qb as i32, dh as i32, n as i32, 1.0, s.as_ptr(), n as i32,
                           qkv[vo..].as_ptr(), w3 as i32, 0.0, out.add(i0 * d + qo), d as i32);
        return;
    }
    #[allow(unreachable_code)]
    {
        let _ = (ko, vo);
        gemm_panels(&qkv[i0 * w3 + qo..], w3, qb, dh, n, kp, &mut s[..qb * n], n);
        for row in s[..qb * n].chunks_exact_mut(n) {
            softmax_row(row);
        }
        gemm_panels_ptr(&s[..qb * n], n, qb, n, dh, vp, out.add(i0 * d + qo), olen - (i0 * d + qo), d);
    }
}

/// Multi-head grouped attention parallelized over `(group, head, q_block)` for full multi-core utilization even on
/// long single-group full attention (e.g. N=4750, heads=10 on 8-96 cores).
pub fn attention_grouped_par(qkv: &[f32], n: usize, g: usize, d: usize, heads: usize, att: &mut [f32]) {
    let dh = d / heads;
    // the fused 7-bit attention kernels are native only (qgemm_opt); the browser builds use the float path below
    #[cfg(not(target_arch = "wasm32"))]
    if crate::qgemm::dot7() && g >= 128 && dh <= crate::qgemm::G7 {
        crate::qgemm::attention_q8_par(qkv, n, g, d, heads, att);
        return;
    }
    let groups = n / g;
    let ap = crate::par::SyncPtr::new(att);
    let qb_step = if g >= 512 { 128 } else { QB };
    let n_qblks = g.div_ceil(qb_step);
    let gh = groups * heads;

    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    {
        // On Accelerate (AMX): for long full attention (g >= 512), pack contiguous Q/K/V [gh, g, dh] once per head
        // (avoids 38x redundant strided repacking of K/V with ldb=3*d inside cblas_sgemm!), reuse TLS buffer (zero page
        // faults), and parallelize over (head, q_block=192) with 4x-unrolled NEON softmax!
        if g >= 512 {
            thread_local! {
                static AMX_QKV: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            let w3 = 3 * d;
            let head_sz = g * dh;
            let total_qkv = 3 * gh * head_sz;
            let qb_amx = 192usize;
            let n_blks = g.div_ceil(qb_amx);
            AMX_QKV.with(|cell| {
                let mut buf = cell.borrow_mut();
                if buf.len() < total_qkv {
                    buf.resize(total_qkv, 0.0);
                }
                let q_off = 0usize;
                let k_off = gh * head_sz;
                let v_off = 2 * gh * head_sz;
                let bp = crate::par::SyncPtr::new(&mut buf[..total_qkv]);
                crate::par::par_for(gh, &|i| {
                    let (gi, h) = (i / heads, i % heads);
                    let src = &qkv[gi * g * w3..(gi + 1) * g * w3];
                    let (qo, ko, vo) = (h * dh, d + h * dh, 2 * d + h * dh);
                    unsafe {
                        let qd = bp.slice(q_off + i * head_sz, q_off + (i + 1) * head_sz);
                        let kd = bp.slice(k_off + i * head_sz, k_off + (i + 1) * head_sz);
                        let vd = bp.slice(v_off + i * head_sz, v_off + (i + 1) * head_sz);
                        for r in 0..g {
                            let row = &src[r * w3..];
                            qd[r * dh..(r + 1) * dh].copy_from_slice(&row[qo..qo + dh]);
                            kd[r * dh..(r + 1) * dh].copy_from_slice(&row[ko..ko + dh]);
                            vd[r * dh..(r + 1) * dh].copy_from_slice(&row[vo..vo + dh]);
                        }
                    }
                });
                let total_tasks = gh * n_blks;
                let qkv_c = &buf[..total_qkv];
                crate::par::par_for(total_tasks, &|t| {
                    let blk = t % n_blks;
                    let i = t / n_blks;
                    let (gi, h) = (i / heads, i % heads);
                    let i0 = blk * qb_amx;
                    let qb = qb_amx.min(g - i0);
                    let qh = &qkv_c[q_off + i * head_sz + i0 * dh..];
                    let kh = &qkv_c[k_off + i * head_sz..];
                    let vh = &qkv_c[v_off + i * head_sz..];
                    crate::scratch::with(|sc| {
                        crate::scratch::grow(&mut sc.sc, qb * g);
                        let s = &mut sc.sc[..qb * g];
                        unsafe {
                            accel::cblas_sgemm(101, 111, 112, qb as i32, g as i32, dh as i32, 1.0,
                                               qh.as_ptr(), dh as i32, kh.as_ptr(), dh as i32, 0.0, s.as_mut_ptr(), g as i32);
                            for row in s.chunks_exact_mut(g) {
                                softmax_row(row);
                            }
                            let o = ap.ptr().add((gi * g + i0) * d + h * dh);
                            accel::cblas_sgemm(101, 111, 111, qb as i32, dh as i32, g as i32, 1.0,
                                               s.as_ptr(), g as i32, vh.as_ptr(), dh as i32, 0.0, o, d as i32);
                        }
                    });
                });
            });
            return;
        }
        // Short groups (channel attention): parallelize directly over (group, head, q_block).
        let total_tasks = gh * n_qblks;
        crate::par::par_for(total_tasks, &|t| {
            let blk = t % n_qblks;
            let gh_idx = t / n_qblks;
            let (gi, h) = (gh_idx / heads, gh_idx % heads);
            let i0 = blk * qb_step;
            let qb = qb_step.min(g - i0);
            crate::scratch::with(|sc| {
                crate::scratch::grow(&mut sc.sc, qb * g);
                let q = &qkv[gi * g * 3 * d..(gi + 1) * g * 3 * d];
                unsafe {
                    let o = ap.ptr().add(gi * g * d);
                    attention_head_qblock(q, g, d, dh, h, i0, qb, &[], &[], &mut sc.sc[..qb * g], o, ap.len() - gi * g * d);
                }
            });
        });
        return;
    }
    #[allow(unreachable_code)]
    {
        // Pure Rust path: if many (group, head) pairs already saturate threads, keep per-thread scratch K/V packing.
        let t = crate::par::threads();
        if gh >= 2 * t || n_qblks <= 1 {
            crate::par::par_for(gh, &|i| {
                let (gi, h) = (i / heads, i % heads);
                crate::scratch::with(|sc| {
                    let np = g.div_ceil(NR) * NR * dh;
                    crate::scratch::grow(&mut sc.kp, np);
                    crate::scratch::grow(&mut sc.vp, np);
                    crate::scratch::grow(&mut sc.sc, g.min(QB) * g);
                    let q = &qkv[gi * g * 3 * d..(gi + 1) * g * 3 * d];
                    unsafe {
                        let o = ap.ptr().add(gi * g * d);
                        attention_head(q, g, d, dh, h, o, ap.len() - gi * g * d, &mut sc.kp, &mut sc.vp, &mut sc.sc);
                    }
                });
            });
        } else {
            // Few (group, head) pairs (e.g. full attention: groups=1, heads=10): prepack K/V per head in parallel,
            // then parallelize over (group, head, q_block) so all cores stay 100% busy!
            let np = g.div_ceil(NR) * NR * dh;
            let mut kps = vec![0f32; gh * np];
            let mut vps = vec![0f32; gh * np];
            let kpp = crate::par::SyncPtr::new(&mut kps);
            let vpp = crate::par::SyncPtr::new(&mut vps);
            let w3 = 3 * d;
            crate::par::par_for(gh, &|i| {
                let (gi, h) = (i / heads, i % heads);
                let q = &qkv[gi * g * w3..(gi + 1) * g * w3];
                let (ko, vo) = (d + h * dh, 2 * d + h * dh);
                unsafe {
                    pack_bt(&q[ko..], w3, dh, g, kpp.slice(i * np, (i + 1) * np));
                    pack_b(&q[vo..], w3, g, dh, 1.0, vpp.slice(i * np, (i + 1) * np));
                }
            });
            let total_tasks = gh * n_qblks;
            crate::par::par_for(total_tasks, &|idx| {
                let blk = idx % n_qblks;
                let i = idx / n_qblks;
                let (gi, h) = (i / heads, i % heads);
                let i0 = blk * qb_step;
                let qb = qb_step.min(g - i0);
                crate::scratch::with(|sc| {
                    crate::scratch::grow(&mut sc.sc, qb * g);
                    let q = &qkv[gi * g * w3..(gi + 1) * g * w3];
                    unsafe {
                        let o = ap.ptr().add(gi * g * d);
                        attention_head_qblock(q, g, d, dh, h, i0, qb, &kps[i * np..(i + 1) * np],
                                              &vps[i * np..(i + 1) * np], &mut sc.sc[..qb * g], o, ap.len() - gi * g * d);
                    }
                });
            });
        }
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
