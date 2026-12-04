//! Integer matrix multiply for int8 weights: each input row is quantised to int16 with its own scale
//! (q = round(x * QMAX / max|x|), 15 bits, relative error ~3e-5 of the row's largest value), the int8 weights are
//! widened to int16 one panel slice (<= KC x 16) at a time, and products are summed in int32 by
//! `i32x4.dot_i16x8_s` (WebAssembly SIMD128: 8 multiply-adds per instruction, twice the float32 mul + add rate).
//! Every KC block's int32 sums become float32 (times the row scale, then the column scale), so they never
//! overflow: |sum| <= KC * 127 * QMAX = 1.07e9 < 2^31.
//!
//! Panel slice layout for the dot instruction: per k pair p, 16 columns x (k = 2p, 2p + 1), so one v128 holds 4
//! columns' pairs; a row's pair (x[2p], x[2p + 1]) is splat as one int32 to all lanes.
//!
//! On by default where it pays (wasm32 with SIMD128); elsewhere a scalar version runs when `set_enabled(true)`
//! (tests). The f32 path (kernels.rs) handles every other weight format.
//!
//! A second, coarser integer path (`set_dot7(true)`): rows quantised to 7 bits, unsigned with zero point 64
//! (q = clamp(round(x * 63 / max|x|) + 64, 0, 127), one scale per 64 depths), int8 weights repacked in groups of 4 depths, products summed by
//! `i32x4.relaxed_dot_i8x16_i7x16_add_s` (relaxed SIMD: one `sdot` on ARM, 16 multiply-adds; deterministic because
//! the 7-bit operand is never negative), and the zero point removed with the weights' column sums. Faster where the
//! CPU has an int8 dot product, but activations carry only 7 bits: off unless enabled.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::kernels::{KC, MC, NR};
use crate::par;

pub const QMAX: f32 = 16383.0;

static ENABLED: AtomicBool =
    AtomicBool::new(cfg!(all(target_arch = "wasm32", target_feature = "simd128", not(target_feature = "relaxed-simd"))));

/// Use the integer path for int8 matrices (default: on in wasm SIMD builds, off elsewhere).
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed) || DOT7.load(Ordering::Relaxed)
}
/// The int16 path's own switch (set_enabled), whatever the 7-bit path does.
pub fn int16_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

static DOT7: AtomicBool = AtomicBool::new(false);
static DOT7_ROLES: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0xff);
/// Which matrices take the 7-bit path when it is on (bits of Linear::role: 1 qkv, 2 proj, 4 up, 8 down, 16
/// other); the rest take the int16 path.
pub fn set_dot7_roles(mask: u8) {
    DOT7_ROLES.store(mask, Ordering::Relaxed);
}
/// Use the 7-bit-activation int8 dot path for int8 matrices (takes precedence over the int16 path).
pub fn set_dot7(on: bool) {
    DOT7.store(on, Ordering::Relaxed);
}
pub fn dot7() -> bool {
    DOT7.load(Ordering::Relaxed)
}

thread_local! {
    /// quantised input rows and their scales (the calling thread's)
    static QX: RefCell<(Vec<i16>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    /// one panel slice widened to int16 pairs (per thread)
    static QP: RefCell<Vec<i16>> = const { RefCell::new(Vec::new()) };
    /// 7-bit path: quantised rows (u8) and scales; one panel slice in groups of 4 depths and its column sums
    static QX7: RefCell<(Vec<u8>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    static QP7: RefCell<(Vec<i8>, Vec<[i32; NR]>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

const Z7: i32 = 64;

/// Depths per activation scale on the 7-bit path: one outlier dimension coarsens only its own group.
pub const G7: usize = 64;

/// Rows [a, b) of x quantised to 7 bits (zero point 64), one scale per G7 depths: xq stride kp (a multiple of G7),
/// sx stride kp / G7.
fn quantize7(x: &[f32], xs: usize, k: usize, kp: usize, a: usize, b: usize, xq: &mut [u8], sx: &mut [f32]) {
    let ng = kp / G7;
    for r in a..b {
        let row = &x[r * xs..r * xs + k];
        let dst = &mut xq[(r - a) * kp..(r - a + 1) * kp];
        dst.fill(Z7 as u8);
        let sr = &mut sx[(r - a) * ng..(r - a + 1) * ng];
        for g in 0..ng {
            let (lo, hi) = (g * G7, ((g + 1) * G7).min(k));
            if lo >= hi {
                sr[g] = 0.0;
                continue;
            }
            let mut mx = 0f32;
            for &v in &row[lo..hi] {
                mx = mx.max(v.abs());
            }
            if mx == 0.0 || !mx.is_finite() {
                sr[g] = if mx.is_finite() { 0.0 } else { f32::NAN };
                continue;
            }
            let inv = 63.0 / mx;
            for (d, &v) in dst[lo..hi].iter_mut().zip(&row[lo..hi]) {
                *d = ((v * inv).round() as i32 + Z7).clamp(0, 127) as u8;
            }
            sr[g] = mx / 63.0;
        }
    }
}

/// Repack panel jp's int8 slice [k0, k0 + kc) to groups of 4 depths [ceil(kc / 4)][16][4] (zero padded), with the
/// column sums of the slice.
fn quads(q: &[i8], k: usize, jp: usize, k0: usize, kc: usize, dst: &mut Vec<i8>, cs: &mut Vec<[i32; NR]>) {
    let nq = kc.div_ceil(4);
    if dst.len() < nq * 4 * NR {
        dst.resize(nq * 4 * NR, 0);
    }
    let ng = kc.div_ceil(G7);
    cs.clear();
    cs.resize(ng, [0; NR]);
    let base = (jp * k + k0) * NR;
    for g in 0..nq {
        for e in 0..4 {
            let kk = 4 * g + e;
            for c in 0..NR {
                let v = if kk < kc { q[base + kk * NR + c] } else { 0 };
                dst[(g * NR + c) * 4 + e] = v;
                cs[4 * g / G7][c] += v as i32;
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
#[allow(dead_code)] // the fused dot7f is used instead; kept as the plain form of the kernel
#[inline(always)]
unsafe fn dot7k<const R: usize>(xq: *const u8, xs: usize, nq: usize, w: *const i8, out: &mut [[i32; NR]; R]) {
    use std::arch::wasm32::*;
    let z = i32x4_splat(0);
    let mut a = [[z; 4]; R];
    let mut wp = w as *const v128;
    for g in 0..nq {
        let w0 = v128_load(wp);
        let w1 = v128_load(wp.add(1));
        let w2 = v128_load(wp.add(2));
        let w3 = v128_load(wp.add(3));
        for r in 0..R {
            let xv = i32x4_splat(std::ptr::read_unaligned(xq.add(r * xs + 4 * g) as *const i32));
            a[r][0] = i32x4_relaxed_dot_i8x16_i7x16_add(w0, xv, a[r][0]);
            a[r][1] = i32x4_relaxed_dot_i8x16_i7x16_add(w1, xv, a[r][1]);
            a[r][2] = i32x4_relaxed_dot_i8x16_i7x16_add(w2, xv, a[r][2]);
            a[r][3] = i32x4_relaxed_dot_i8x16_i7x16_add(w3, xv, a[r][3]);
        }
        wp = wp.add(4);
    }
    for r in 0..R {
        let o = out[r].as_mut_ptr() as *mut v128;
        for v in 0..4 {
            v128_store(o.add(v), a[r][v]);
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "relaxed-simd")))]
#[inline(always)]
unsafe fn dot7k<const R: usize>(xq: *const u8, xs: usize, nq: usize, w: *const i8, out: &mut [[i32; NR]; R]) {
    for r in 0..R {
        out[r] = [0; NR];
        for g in 0..nq {
            for c in 0..NR {
                let mut s = 0i32;
                for e in 0..4 {
                    s += *w.add((g * NR + c) * 4 + e) as i32 * *xq.add(r * xs + 4 * g + e) as i32;
                }
                out[r][c] += s;
            }
        }
    }
}

/// Relaxed-SIMD kernel over all groups of a block: int32 sums per group, then (sum - 64 colsum) * group scale
/// accumulated in f32 registers. sxr[r] points at row r's group scales for this block.
#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
#[inline(always)]
unsafe fn dot7f<const R: usize>(xq: *const u8, xs: usize, nq: usize, w: *const i8, cs: &[[i32; NR]],
                                sxr: [*const f32; R], out: &mut [[f32; NR]; R]) {
    use std::arch::wasm32::*;
    let qg = G7 / 4;
    let zf = f32x4_splat(0.0);
    let mut f = [[zf; 4]; R];
    let mut wp = w as *const v128;
    let mut g = 0;
    while g * qg < nq {
        let nqg = qg.min(nq - g * qg);
        let zi = i32x4_splat(0);
        let mut a = [[zi; 4]; R];
        for q in 0..nqg {
            let w0 = v128_load(wp);
            let w1 = v128_load(wp.add(1));
            let w2 = v128_load(wp.add(2));
            let w3 = v128_load(wp.add(3));
            for r in 0..R {
                let xv = i32x4_splat(std::ptr::read_unaligned(xq.add(r * xs + 4 * (g * qg + q)) as *const i32));
                a[r][0] = i32x4_relaxed_dot_i8x16_i7x16_add(w0, xv, a[r][0]);
                a[r][1] = i32x4_relaxed_dot_i8x16_i7x16_add(w1, xv, a[r][1]);
                a[r][2] = i32x4_relaxed_dot_i8x16_i7x16_add(w2, xv, a[r][2]);
                a[r][3] = i32x4_relaxed_dot_i8x16_i7x16_add(w3, xv, a[r][3]);
            }
            wp = wp.add(4);
        }
        let cp = cs[g].as_ptr() as *const v128;
        let z = [v128_load(cp), v128_load(cp.add(1)), v128_load(cp.add(2)), v128_load(cp.add(3))];
        for r in 0..R {
            let sc = f32x4_splat(*sxr[r].add(g));
            for v in 0..4 {
                let d = i32x4_sub(a[r][v], i32x4_shl(z[v], 6)); // - 64 * colsum
                f[r][v] = f32x4_relaxed_madd(f32x4_convert_i32x4(d), sc, f[r][v]);
            }
        }
        g += 1;
    }
    for r in 0..R {
        let o = out[r].as_mut_ptr() as *mut v128;
        for v in 0..4 {
            v128_store(o.add(v), f[r][v]);
        }
    }
}

/// Prepacked 4-depth quads + per-G7-group column sums for the 7-bit dot path, computed lazily once on first use
/// (zero memory when dot7 is off; zero per-call repacking on native when dot7 is on).
#[derive(Clone, Debug, Default)]
pub struct Q7Cache {
    #[cfg(not(target_arch = "wasm32"))]
    inner: std::sync::Arc<std::sync::OnceLock<Q7Packed>>,
}

#[cfg(not(target_arch = "wasm32"))]
pub use crate::qgemm_opt::{attention_q8_par, forward_conv_k7_q7, forward_down_k4_q7};

#[cfg(not(target_arch = "wasm32"))]
impl Q7Cache {
    pub(crate) fn get_or_init(&self, q: &[i8], k: usize, n: usize) -> &Q7Packed {
        self.inner.get_or_init(|| build_q7(q, k, n))
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub(crate) struct Q7Packed {
    pub(crate) nq: usize,
    pub(crate) ng: usize,
    pub(crate) quads: Vec<i8>,
    pub(crate) cs: Vec<[i32; NR]>,
}

#[cfg(not(target_arch = "wasm32"))]
fn build_q7(q: &[i8], k: usize, n: usize) -> Q7Packed {
    let np = n.div_ceil(NR);
    let nq = k.div_ceil(4);
    let ng = k.div_ceil(G7);
    let mut out_q = vec![0i8; np * nq * 4 * NR];
    let mut out_cs = vec![[0i32; NR]; np * ng];
    for jp in 0..np {
        let base_in = jp * k * NR;
        let base_q = jp * nq * 4 * NR;
        let base_cs = jp * ng;
        for g in 0..nq {
            let gi = (4 * g) / G7;
            for e in 0..4 {
                let kk = 4 * g + e;
                if kk < k {
                    let row = &q[base_in + kk * NR..base_in + (kk + 1) * NR];
                    for c in 0..NR {
                        let v = row[c];
                        out_q[base_q + (g * NR + c) * 4 + e] = v;
                        out_cs[base_cs + gi][c] += v as i32;
                    }
                }
            }
        }
    }
    Q7Packed { nq, ng, quads: out_q, cs: out_cs }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sdot_lane<const LANE: u32>(mut acc: std::arch::aarch64::int32x4_t, w: std::arch::aarch64::int8x16_t,
                                     x: std::arch::aarch64::int8x16_t) -> std::arch::aarch64::int32x4_t {
    match LANE {
        0 => core::arch::asm!("sdot {a:v}.4s, {w:v}.16b, {x:v}.4b[0]", a = inout(vreg) acc, w = in(vreg) w, x = in(vreg_low16) x, options(pure, nomem, nostack)),
        1 => core::arch::asm!("sdot {a:v}.4s, {w:v}.16b, {x:v}.4b[1]", a = inout(vreg) acc, w = in(vreg) w, x = in(vreg_low16) x, options(pure, nomem, nostack)),
        2 => core::arch::asm!("sdot {a:v}.4s, {w:v}.16b, {x:v}.4b[2]", a = inout(vreg) acc, w = in(vreg) w, x = in(vreg_low16) x, options(pure, nomem, nostack)),
        _ => core::arch::asm!("sdot {a:v}.4s, {w:v}.16b, {x:v}.4b[3]", a = inout(vreg) acc, w = in(vreg) w, x = in(vreg_low16) x, options(pure, nomem, nostack)),
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sdot_vec(mut acc: std::arch::aarch64::int32x4_t, w: std::arch::aarch64::int8x16_t,
                   x: std::arch::aarch64::int8x16_t) -> std::arch::aarch64::int32x4_t {
    core::arch::asm!("sdot {a:v}.4s, {w:v}.16b, {x:v}.16b", a = inout(vreg) acc, w = in(vreg) w, x = in(vreg) x, options(pure, nomem, nostack));
    acc
}

/// Native AArch64 NEON `+dotprod` fused kernel over all G7 groups of a KC block:
/// 16 int8 MACs per `sdot` instruction; xq bytes are in 0..=127 so signed == unsigned.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot7f_aarch64<const R: usize>(xq: *const u8, xs: usize, nq: usize, w: *const i8, cs: &[[i32; NR]],
                                        sxr: [*const f32; R], out: &mut [[f32; NR]; R]) {
    use std::arch::aarch64::*;
    let qg = G7 / 4; // 16 quads per group
    let zf = vdupq_n_f32(0.0);
    let mut f = [[zf; 4]; R];
    let mut wp = w;
    let mut g = 0usize;
    while g * qg < nq {
        let nqg = qg.min(nq - g * qg);
        let zi = vdupq_n_s32(0);
        let mut a = [[zi; 4]; R];
        let mut q = 0usize;
        let xbase = g * G7;
        while q + 4 <= nqg {
            let mut xv = [vdupq_n_s8(0); R];
            for r in 0..R {
                xv[r] = vld1q_s8(xq.add(r * xs + xbase + 4 * q) as *const i8);
            }
            macro_rules! step {
                ($lane:literal) => {{
                    let w0 = vld1q_s8(wp);
                    let w1 = vld1q_s8(wp.add(16));
                    let w2 = vld1q_s8(wp.add(32));
                    let w3 = vld1q_s8(wp.add(48));
                    for r in 0..R {
                        a[r][0] = sdot_lane::<$lane>(a[r][0], w0, xv[r]);
                        a[r][1] = sdot_lane::<$lane>(a[r][1], w1, xv[r]);
                        a[r][2] = sdot_lane::<$lane>(a[r][2], w2, xv[r]);
                        a[r][3] = sdot_lane::<$lane>(a[r][3], w3, xv[r]);
                    }
                    wp = wp.add(64);
                }};
            }
            step!(0);
            step!(1);
            step!(2);
            step!(3);
            q += 4;
        }
        while q < nqg {
            let w0 = vld1q_s8(wp);
            let w1 = vld1q_s8(wp.add(16));
            let w2 = vld1q_s8(wp.add(32));
            let w3 = vld1q_s8(wp.add(48));
            for r in 0..R {
                let word = std::ptr::read_unaligned(xq.add(r * xs + xbase + 4 * q) as *const i32);
                let xv = vreinterpretq_s8_s32(vdupq_n_s32(word));
                a[r][0] = sdot_vec(a[r][0], w0, xv);
                a[r][1] = sdot_vec(a[r][1], w1, xv);
                a[r][2] = sdot_vec(a[r][2], w2, xv);
                a[r][3] = sdot_vec(a[r][3], w3, xv);
            }
            wp = wp.add(64);
            q += 1;
        }
        let cp = cs[g].as_ptr();
        let z0 = vshlq_n_s32::<6>(vld1q_s32(cp));
        let z1 = vshlq_n_s32::<6>(vld1q_s32(cp.add(4)));
        let z2 = vshlq_n_s32::<6>(vld1q_s32(cp.add(8)));
        let z3 = vshlq_n_s32::<6>(vld1q_s32(cp.add(12)));
        for r in 0..R {
            let sc = vdupq_n_f32(*sxr[r].add(g));
            f[r][0] = vfmaq_f32(f[r][0], vcvtq_f32_s32(vsubq_s32(a[r][0], z0)), sc);
            f[r][1] = vfmaq_f32(f[r][1], vcvtq_f32_s32(vsubq_s32(a[r][1], z1)), sc);
            f[r][2] = vfmaq_f32(f[r][2], vcvtq_f32_s32(vsubq_s32(a[r][2], z2)), sc);
            f[r][3] = vfmaq_f32(f[r][3], vcvtq_f32_s32(vsubq_s32(a[r][3], z3)), sc);
        }
        g += 1;
    }
    for r in 0..R {
        let o = out[r].as_mut_ptr();
        vst1q_f32(o, f[r][0]);
        vst1q_f32(o.add(4), f[r][1]);
        vst1q_f32(o.add(8), f[r][2]);
        vst1q_f32(o.add(12), f[r][3]);
    }
}

/// Native x86-64 AVX2 + FMA fused kernel over all G7 groups of a KC block:
/// `maddubs_epi16` (u8 * i8 -> i16 pairs, max 2*127*127 = 32258 < 32767) + `madd_epi16(..., 1)` -> 8 x i32 lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot7f_x86_avx2<const R: usize>(xq: *const u8, xs: usize, nq: usize, w: *const i8, cs: &[[i32; NR]],
                                         sxr: [*const f32; R], out: &mut [[f32; NR]; R]) {
    use std::arch::x86_64::*;
    let qg = G7 / 4;
    let zf = _mm256_setzero_ps();
    let ones = _mm256_set1_epi16(1);
    let mut f = [[zf; 2]; R];
    let mut wp = w;
    let mut g = 0usize;
    while g * qg < nq {
        let nqg = qg.min(nq - g * qg);
        let zi = _mm256_setzero_si256();
        let mut a = [[zi; 2]; R];
        let xbase = g * G7;
        for q in 0..nqg {
            let w0 = _mm256_loadu_si256(wp as *const __m256i);
            let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
            for r in 0..R {
                let word = std::ptr::read_unaligned(xq.add(r * xs + xbase + 4 * q) as *const i32);
                let xv = _mm256_set1_epi32(word);
                let p0 = _mm256_maddubs_epi16(xv, w0);
                let p1 = _mm256_maddubs_epi16(xv, w1);
                a[r][0] = _mm256_add_epi32(a[r][0], _mm256_madd_epi16(p0, ones));
                a[r][1] = _mm256_add_epi32(a[r][1], _mm256_madd_epi16(p1, ones));
            }
            wp = wp.add(64);
        }
        let cp = cs[g].as_ptr();
        let z0 = _mm256_slli_epi32::<6>(_mm256_loadu_si256(cp as *const __m256i));
        let z1 = _mm256_slli_epi32::<6>(_mm256_loadu_si256(cp.add(8) as *const __m256i));
        for r in 0..R {
            let sc = _mm256_broadcast_ss(&*sxr[r].add(g));
            f[r][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a[r][0], z0)), sc, f[r][0]);
            f[r][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a[r][1], z1)), sc, f[r][1]);
        }
        g += 1;
    }
    for r in 0..R {
        let o = out[r].as_mut_ptr();
        _mm256_storeu_ps(o, f[r][0]);
        _mm256_storeu_ps(o.add(8), f[r][1]);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn block7<const R: usize>(xq: &[u8], xs: usize, sx: &[f32], ng_row: usize, i: usize, k0: usize, nq: usize,
                                 w: &[i8], cs: &[[i32; NR]], sw: &[f32], bias: Option<&[f32]>, y: *mut f32,
                                 ylen: usize, ys: usize, j0: usize, nc: usize, acc: bool) {
    assert!(xq.len() >= (i + R - 1) * xs + k0 + 4 * nq && w.len() >= nq * 4 * NR && sw.len() >= NR);
    assert!((i + R - 1) * ys + j0 + nc <= ylen);
    let qg = G7 / 4; // quads per group
    let mut f = [[0f32; NR]; R];
    #[allow(unused_mut, unused_assignments)]
    let mut done = false;
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    {
        let mut sxr = [std::ptr::null::<f32>(); R];
        for r in 0..R {
            sxr[r] = sx.as_ptr().add((i + r) * ng_row + k0 / G7);
        }
        assert!(sx.len() >= (i + R - 1) * ng_row + k0 / G7 + nq.div_ceil(qg));
        dot7f::<R>(xq.as_ptr().add(i * xs + k0), xs, nq, w.as_ptr(), cs, sxr, &mut f);
        done = true;
    }
    #[cfg(target_arch = "aarch64")]
    if !done && std::arch::is_aarch64_feature_detected!("dotprod") {
        let mut sxr = [std::ptr::null::<f32>(); R];
        for r in 0..R {
            sxr[r] = sx.as_ptr().add((i + r) * ng_row + k0 / G7);
        }
        assert!(sx.len() >= (i + R - 1) * ng_row + k0 / G7 + nq.div_ceil(qg));
        dot7f_aarch64::<R>(xq.as_ptr().add(i * xs + k0), xs, nq, w.as_ptr(), cs, sxr, &mut f);
        done = true;
    }
    #[cfg(target_arch = "x86_64")]
    if !done && std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        let mut sxr = [std::ptr::null::<f32>(); R];
        for r in 0..R {
            sxr[r] = sx.as_ptr().add((i + r) * ng_row + k0 / G7);
        }
        assert!(sx.len() >= (i + R - 1) * ng_row + k0 / G7 + nq.div_ceil(qg));
        dot7f_x86_avx2::<R>(xq.as_ptr().add(i * xs + k0), xs, nq, w.as_ptr(), cs, sxr, &mut f);
        done = true;
    }
    if !done {
        let mut s = [[0i32; NR]; R];
        let mut g = 0;
        while g * qg < nq {
            let nqg = qg.min(nq - g * qg);
            dot7k::<R>(xq.as_ptr().add(i * xs + k0 + g * G7), xs, nqg, w.as_ptr().add(g * qg * 4 * NR), &mut s);
            let gi = k0 / G7 + g;
            for r in 0..R {
                let sc = sx[(i + r) * ng_row + gi];
                for c in 0..NR {
                    f[r][c] += (s[r][c] - Z7 * cs[g][c]) as f32 * sc;
                }
            }
            g += 1;
        }
    }
    for r in 0..R {
        let row = std::slice::from_raw_parts_mut(y.add((i + r) * ys + j0), nc);
        for c in 0..nc {
            let mut v = f[r][c] * sw[c];
            if let Some(b) = bias {
                v += b[c];
            }
            if acc {
                row[c] += v;
            } else {
                row[c] = v;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn range7(xq: &[u8], kp: usize, sx: &[f32], m: usize, k: usize, n: usize, q: &[i8], scale: &[f32],
                 bias: &[f32], y: *mut f32, ylen: usize, ys: usize, acc: bool, jp0: usize, jp1: usize,
                 #[cfg(not(target_arch = "wasm32"))] pre: Option<&Q7Packed>,
                 buf: &mut (Vec<i8>, Vec<[i32; NR]>)) {
    let ngr = kp / G7;
    // 3 rows on aarch64/wasm (31/32 NEON regs); 2 rows on x86_64 (AVX2 has 16 YMM regs)
    const R: usize = if cfg!(target_arch = "x86_64") { 2 } else { 3 };
    let mut i0 = 0;
    while i0 < m {
        let mi = MC.min(m - i0);
        let mut k0 = 0;
        while k0 < k {
            let kc = KC.min(k - k0);
            let nq = kc.div_ceil(4);
            let first = k0 == 0;
            for jp in jp0..jp1 {
                let (w, cs): (&[i8], &[[i32; NR]]) = {
                    #[cfg(not(target_arch = "wasm32"))]
                    if let Some(p) = pre {
                        let q_off = (jp * p.nq + k0 / 4) * 4 * NR;
                        let c_off = jp * p.ng + k0 / G7;
                        let ng_blk = kc.div_ceil(G7);
                        (&p.quads[q_off..q_off + nq * 4 * NR], &p.cs[c_off..c_off + ng_blk])
                    } else {
                        let (wb, csb) = (&mut buf.0, &mut buf.1);
                        quads(q, k, jp, k0, kc, wb, csb);
                        (&wb[..nq * 4 * NR], &csb[..])
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        let (wb, csb) = (&mut buf.0, &mut buf.1);
                        quads(q, k, jp, k0, kc, wb, csb);
                        (&wb[..nq * 4 * NR], &csb[..])
                    }
                };
                let sw = &scale[jp * NR..jp * NR + NR];
                let b = if first && !bias.is_empty() { Some(&bias[jp * NR..jp * NR + NR]) } else { None };
                let (j0, nc) = (jp * NR, (n - jp * NR).min(NR));
                let a = acc || !first;
                let mut i = i0;
                while i + R <= i0 + mi {
                    block7::<R>(xq, kp, sx, ngr, i, k0, nq, w, cs, sw, b, y, ylen, ys, j0, nc, a);
                    i += R;
                }
                match i0 + mi - i {
                    1 => block7::<1>(xq, kp, sx, ngr, i, k0, nq, w, cs, sw, b, y, ylen, ys, j0, nc, a),
                    2 => block7::<2>(xq, kp, sx, ngr, i, k0, nq, w, cs, sw, b, y, ylen, ys, j0, nc, a),
                    _ => {}
                }
            }
            k0 += kc;
        }
        i0 += mi;
    }
}

#[allow(clippy::too_many_arguments)]
fn forward7(x: &[f32], xs: usize, m: usize, k: usize, n: usize, q: &[i8], scale: &[f32], bias: &[f32],
            y: &mut [f32], ys: usize, acc: bool, par: bool, cache: Option<&Q7Cache>) {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(c) = cache {
        let pre = c.get_or_init(q, k, n);
        crate::qgemm_opt::forward7_fast(x, xs, m, k, n, pre, scale, bias, y, ys, acc, par);
        return;
    }
    let kp = k.div_ceil(G7) * G7;
    let ng = kp / G7;
    let np = n.div_ceil(NR);
    #[cfg(not(target_arch = "wasm32"))]
    let pre: Option<&Q7Packed> = cache.map(|c| c.inner.get_or_init(|| build_q7(q, k, n)));
    #[cfg(target_arch = "wasm32")]
    let _ = cache;
    QX7.with(|cell| {
        let mut g = cell.borrow_mut();
        let (xq, sx) = &mut *g;
        if xq.len() < m * kp {
            xq.resize(m * kp, 0);
        }
        if sx.len() < m * ng {
            sx.resize(m * ng, 0.0);
        }
        let t = if par { par::threads() } else { 1 };
        if t > 1 && m >= 32 {
            let step = m.div_ceil(2 * t).max(8);
            let (xp, sp) = (Ptr(xq.as_mut_ptr()), Ptr(sx.as_mut_ptr()));
            par::par_for(m.div_ceil(step), &|i| {
                let (a, b) = (i * step, ((i + 1) * step).min(m));
                // SAFETY: each piece owns rows [a, b)
                let (xr, sr) = unsafe {
                    (std::slice::from_raw_parts_mut(xp.get().add(a * kp), (b - a) * kp),
                     std::slice::from_raw_parts_mut(sp.get().add(a * ng), (b - a) * ng))
                };
                quantize7(x, xs, k, kp, a, b, xr, sr);
            });
        } else {
            quantize7(x, xs, k, kp, 0, m, &mut xq[..m * kp], &mut sx[..m * ng]);
        }
        let (xq, sx) = (&xq[..m * kp], &sx[..m * ng]);
        let ylen = y.len();
        let yp = Ptr(y.as_mut_ptr());
        if t > 1 && np >= 2 {
            let tasks = (3 * t).min(np / 2).max(2).min(np);
            par::par_for(tasks, &|i| {
                let (jp0, jp1) = (i * np / tasks, (i + 1) * np / tasks);
                QP7.with(|b| unsafe {
                    range7(xq, kp, sx, m, k, n, q, scale, bias, yp.get(), ylen, ys, acc, jp0, jp1,
                           #[cfg(not(target_arch = "wasm32"))] pre, &mut b.borrow_mut())
                });
            });
        } else {
            QP7.with(|b| unsafe {
                range7(xq, kp, sx, m, k, n, q, scale, bias, yp.get(), ylen, ys, acc, 0, np,
                       #[cfg(not(target_arch = "wasm32"))] pre, &mut b.borrow_mut())
            });
        }
    });
}

#[derive(Clone, Copy)]
struct Ptr<T>(*mut T);
unsafe impl<T> Send for Ptr<T> {}
unsafe impl<T> Sync for Ptr<T> {}
impl<T> Ptr<T> {
    fn get(&self) -> *mut T {
        self.0
    }
}

/// Quantise rows [a, b) of x (stride xs, k values) into xq (stride kp, zero padded) with scales sx.
fn quantize(x: &[f32], xs: usize, k: usize, kp: usize, a: usize, b: usize, xq: &mut [i16], sx: &mut [f32]) {
    for r in a..b {
        let row = &x[r * xs..r * xs + k];
        let mut mx = 0f32;
        for &v in row {
            mx = mx.max(v.abs());
        }
        let dst = &mut xq[(r - a) * kp..(r - a + 1) * kp];
        if mx == 0.0 || !mx.is_finite() {
            dst.fill(0);
            sx[r - a] = if mx.is_finite() { 0.0 } else { f32::NAN };
            continue;
        }
        let inv = QMAX / mx;
        for (d, &v) in dst.iter_mut().zip(row) {
            *d = (v * inv).round() as i16;
        }
        dst[k..].fill(0);
        sx[r - a] = mx / QMAX;
    }
}

/// Widen panel jp's int8 slice [k0, k0 + kc) (packed [jp][k][16]) to int16 pairs [ceil(kc / 2)][16][2].
fn widen(q: &[i8], k: usize, jp: usize, k0: usize, kc: usize, dst: &mut Vec<i16>) {
    let pairs = kc.div_ceil(2);
    if dst.len() < pairs * 2 * NR {
        dst.resize(pairs * 2 * NR, 0);
    }
    let base = (jp * k + k0) * NR;
    for p in 0..pairs {
        let o = p * 2 * NR;
        let r0 = &q[base + 2 * p * NR..base + 2 * p * NR + NR];
        for c in 0..NR {
            dst[o + 2 * c] = r0[c] as i16;
        }
        if 2 * p + 1 < kc {
            let r1 = &q[base + (2 * p + 1) * NR..base + (2 * p + 2) * NR];
            for c in 0..NR {
                dst[o + 2 * c + 1] = r1[c] as i16;
            }
        } else {
            for c in 0..NR {
                dst[o + 2 * c + 1] = 0;
            }
        }
    }
}

/// int32 sums of R rows x 16 columns over `pairs` k pairs.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn dot<const R: usize>(xq: *const i16, xs: usize, pairs: usize, w: *const i16, out: &mut [[i32; NR]; R]) {
    use std::arch::wasm32::*;
    let z = i32x4_splat(0);
    let mut a = [[z; 4]; R];
    let mut wp = w as *const v128;
    for p in 0..pairs {
        let w0 = v128_load(wp);
        let w1 = v128_load(wp.add(1));
        let w2 = v128_load(wp.add(2));
        let w3 = v128_load(wp.add(3));
        for r in 0..R {
            let xv = i32x4_splat(std::ptr::read_unaligned(xq.add(r * xs + 2 * p) as *const i32));
            a[r][0] = i32x4_add(a[r][0], i32x4_dot_i16x8(xv, w0));
            a[r][1] = i32x4_add(a[r][1], i32x4_dot_i16x8(xv, w1));
            a[r][2] = i32x4_add(a[r][2], i32x4_dot_i16x8(xv, w2));
            a[r][3] = i32x4_add(a[r][3], i32x4_dot_i16x8(xv, w3));
        }
        wp = wp.add(4);
    }
    for r in 0..R {
        let o = out[r].as_mut_ptr() as *mut v128;
        for v in 0..4 {
            v128_store(o.add(v), a[r][v]);
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
unsafe fn dot<const R: usize>(xq: *const i16, xs: usize, pairs: usize, w: *const i16, out: &mut [[i32; NR]; R]) {
    for r in 0..R {
        out[r] = [0; NR];
    }
    for p in 0..pairs {
        let wr = w.add(p * 2 * NR);
        for r in 0..R {
            let x0 = *xq.add(r * xs + 2 * p) as i32;
            let x1 = *xq.add(r * xs + 2 * p + 1) as i32;
            for c in 0..NR {
                out[r][c] += x0 * *wr.add(2 * c) as i32 + x1 * *wr.add(2 * c + 1) as i32;
            }
        }
    }
}

/// R rows of one block: y[rows, j0..j0 + nc] (+)= (int32 sums) * sx[row] * sw[col] (+ bias on the first block).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn block<const R: usize>(xq: &[i16], xs: usize, sx: &[f32], i: usize, k0: usize, pairs: usize, w: &[i16],
                                sw: &[f32], bias: Option<&[f32]>, y: *mut f32, ylen: usize, ys: usize, yr0: usize,
                                j0: usize, nc: usize, acc: bool) {
    assert!(xq.len() >= (i + R - 1) * xs + k0 + 2 * pairs && w.len() >= pairs * 2 * NR && sw.len() >= NR);
    assert!((yr0 + R - 1) * ys + j0 + nc <= ylen);
    let mut s = [[0i32; NR]; R];
    dot::<R>(xq.as_ptr().add(i * xs + k0), xs, pairs, w.as_ptr(), &mut s);
    for r in 0..R {
        let row = std::slice::from_raw_parts_mut(y.add((yr0 + r) * ys + j0), nc);
        let f = sx[i + r];
        for c in 0..nc {
            let mut v = s[r][c] as f32 * f * sw[c];
            if let Some(b) = bias {
                v += b[c];
            }
            if acc {
                row[c] += v;
            } else {
                row[c] = v;
            }
        }
    }
}

/// y (+)= x W^T + b for int8 W (packed panels `q`, per-row scales `scale` padded to the panels), columns of panels
/// [jp0, jp1), from quantised rows xq (stride kp) with scales sx. Safety: no other thread touches these columns.
#[allow(clippy::too_many_arguments)]
unsafe fn range(xq: &[i16], kp: usize, sx: &[f32], m: usize, k: usize, n: usize, q: &[i8], scale: &[f32],
                bias: &[f32], y: *mut f32, ylen: usize, ys: usize, acc: bool, jp0: usize, jp1: usize,
                buf: &mut Vec<i16>) {
    const R: usize = 4;
    let mut i0 = 0;
    while i0 < m {
        let mi = MC.min(m - i0);
        let mut k0 = 0;
        while k0 < k {
            let kc = KC.min(k - k0);
            let pairs = kc.div_ceil(2);
            let first = k0 == 0;
            for jp in jp0..jp1 {
                widen(q, k, jp, k0, kc, buf);
                let w = &buf[..pairs * 2 * NR];
                let sw = &scale[jp * NR..jp * NR + NR];
                let b = if first && !bias.is_empty() { Some(&bias[jp * NR..jp * NR + NR]) } else { None };
                let (j0, nc) = (jp * NR, (n - jp * NR).min(NR));
                let a = acc || !first;
                let mut i = i0;
                while i + R <= i0 + mi {
                    block::<R>(xq, kp, sx, i, k0, pairs, w, sw, b, y, ylen, ys, i, j0, nc, a);
                    i += R;
                }
                match i0 + mi - i {
                    1 => block::<1>(xq, kp, sx, i, k0, pairs, w, sw, b, y, ylen, ys, i, j0, nc, a),
                    2 => block::<2>(xq, kp, sx, i, k0, pairs, w, sw, b, y, ylen, ys, i, j0, nc, a),
                    3 => block::<3>(xq, kp, sx, i, k0, pairs, w, sw, b, y, ylen, ys, i, j0, nc, a),
                    _ => {}
                }
            }
            k0 += kc;
        }
        i0 += mi;
    }
}

/// `Linear::forward(_par)` for int8 weights through the integer path. `par`: split rows (quantisation) and output
/// panels (multiply) over the thread pool; every element is computed as on one thread.
#[allow(clippy::too_many_arguments)]
pub fn forward(x: &[f32], xs: usize, m: usize, k: usize, n: usize, q: &[i8], scale: &[f32], bias: &[f32],
               y: &mut [f32], ys: usize, acc: bool, par: bool, role: u8) {
    forward_cached(x, xs, m, k, n, q, scale, bias, y, ys, acc, par, role, None)
}

/// As `forward`, reusing a prepacked `Q7Cache` when the 7-bit dot path is active.
#[allow(clippy::too_many_arguments)]
pub fn forward_cached(x: &[f32], xs: usize, m: usize, k: usize, n: usize, q: &[i8], scale: &[f32], bias: &[f32],
                      y: &mut [f32], ys: usize, acc: bool, par: bool, role: u8, cache: Option<&Q7Cache>) {
    if m == 0 {
        return;
    }
    if dot7() && DOT7_ROLES.load(Ordering::Relaxed) & role != 0 {
        return forward7(x, xs, m, k, n, q, scale, bias, y, ys, acc, par, cache);
    }
    let kp = k + (k & 1);
    let np = n.div_ceil(NR);
    QX.with(|cell| {
        let mut g = cell.borrow_mut();
        let (xq, sx) = &mut *g;
        if xq.len() < m * kp {
            xq.resize(m * kp, 0);
        }
        if sx.len() < m {
            sx.resize(m, 0.0);
        }
        let t = if par { par::threads() } else { 1 };
        if t > 1 && m >= 32 {
            let step = m.div_ceil(2 * t).max(8);
            let (xp, sp) = (Ptr(xq.as_mut_ptr()), Ptr(sx.as_mut_ptr()));
            par::par_for(m.div_ceil(step), &|i| {
                let (a, b) = (i * step, ((i + 1) * step).min(m));
                // SAFETY: each piece owns rows [a, b) of xq and sx
                let (xr, sr) = unsafe {
                    (std::slice::from_raw_parts_mut(xp.get().add(a * kp), (b - a) * kp),
                     std::slice::from_raw_parts_mut(sp.get().add(a), b - a))
                };
                quantize(x, xs, k, kp, a, b, xr, sr);
            });
        } else {
            quantize(x, xs, k, kp, 0, m, &mut xq[..m * kp], &mut sx[..m]);
        }
        let (xq, sx) = (&xq[..m * kp], &sx[..m]);
        let ylen = y.len();
        let yp = Ptr(y.as_mut_ptr());
        if t > 1 && np >= 2 {
            let tasks = (3 * t).min(np / 2).max(2).min(np);
            par::par_for(tasks, &|i| {
                let (jp0, jp1) = (i * np / tasks, (i + 1) * np / tasks);
                QP.with(|b| unsafe {
                    range(xq, kp, sx, m, k, n, q, scale, bias, yp.get(), ylen, ys, acc, jp0, jp1, &mut b.borrow_mut())
                });
            });
        } else {
            QP.with(|b| unsafe {
                range(xq, kp, sx, m, k, n, q, scale, bias, yp.get(), ylen, ys, acc, 0, np, &mut b.borrow_mut())
            });
        }
    });
}
