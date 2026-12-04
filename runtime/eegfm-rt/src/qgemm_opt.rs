//! High-throughput native integer kernels for pEEG-Flow & Transformer inference:
//! - AVX-512 VNNI 2-panel (`12 x 32`, `24 vpdpbusd`/iter, `2x` broadcast reuse), AVX2 (`R=5`), AArch64 (`sdot`, `R=6`)
//! - 2D `(row_tile, panel_pair)` parallelism keeping 32-96 CPU cores saturated even on narrow stages (d0 = 160)
//! - Single-quantize fused multi-tap Conv1d(k=7) and Down(k=4, s=2) (7x fewer quantizations & DRAM writes)
//! - Cache-resident INT8 VNNI Attention: SIMD row-major Q/K/V packing, 2-panel fused `QK^T`, single-pass AVX-512
//!   `exp16 + sum + vpmovusdb` softmax-to-u8, and fused 4-panel (`6 x 64`) `P @ V` with zero-point 0.

use std::cell::RefCell;

use crate::kernels::{self, Linear, Weights, KC, NR};
use crate::par::{self, SyncPtr};
use crate::qgemm::{Q7Packed, G7};

const Z7: i32 = 64;

thread_local! {
    static Q7_ACT: RefCell<(Vec<u8>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    static ATT_BLK: RefCell<(Vec<f32>, Vec<u8>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    static ATT_PACK: RefCell<AttPackBuf> = RefCell::new(AttPackBuf::default());
    static ATT_LOCAL: RefCell<AttLocalBuf> = RefCell::new(AttLocalBuf::default());
}

#[derive(Default)]
struct AttLocalBuf {
    qq: Vec<u8>,
    sq: Vec<f32>,
    kq: Vec<i8>,
    cs_k: Vec<[i32; NR]>,
    sk: Vec<f32>,
    vq: Vec<i8>,
    sv: Vec<f32>,
    inv_v: Vec<f32>,
    s_blk: Vec<f32>,
    p_u8: Vec<u8>,
}

#[derive(Default)]
struct AttPackBuf {
    qq: Vec<u8>,
    sq: Vec<f32>,
    kq: Vec<i8>,
    cs_k: Vec<[i32; NR]>,
    sk: Vec<f32>,
    vq: Vec<i8>,
    sv: Vec<f32>,
    v_max_part: Vec<f32>,
    inv_v: Vec<f32>,
}

#[derive(Clone, Copy)]
struct MutPtr<T>(*mut T);
unsafe impl<T> Send for MutPtr<T> {}
unsafe impl<T> Sync for MutPtr<T> {}
impl<T> MutPtr<T> {
    #[inline(always)]
    fn get(&self) -> *mut T {
        self.0
    }
}

#[inline(always)]
fn has_avx512_vnni() -> bool {
    #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
    {
        return std::arch::is_x86_feature_detected!("avx512vnni");
    }
    #[allow(unreachable_code)]
    false
}

// ----------------------------------------------------------------------------- core u8 x i8 -> i32 dot microkernels

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
#[repr(C)]
struct VnniAcc12 {
    f: [[f32; NR]; 12], // 0..768
    cs: [i32; NR],      // 768..832
    sx: [f32; 12],      // 832..880
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
#[repr(C)]
struct VnniAcc12x2 {
    f0: [[f32; NR]; 12], // 0..768
    f1: [[f32; NR]; 12], // 768..1536
    cs0: [i32; NR],      // 1536..1600
    cs1: [i32; NR],      // 1600..1664
    sx: [f32; 12],       // 1664..1712
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
#[repr(C)]
struct VnniQk12x2 {
    cs0: [i32; NR],  // 0..64
    cs1: [i32; NR],  // 64..128
    sk0: [f32; NR],  // 128..192
    sk1: [f32; NR],  // 192..256
    sq: [f32; 12],   // 256..304
    s_dst: *mut f32, // 304..312
    s_stride: usize, // 312..320 (bytes)
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
#[repr(C)]
struct VnniPv6 {
    sv: [f32; 64],     // 0..256
    sp: [f32; 6],      // 256..280
    out_dst: *mut f32, // 280..288
    out_stride: usize, // 288..296 (bytes)
}

/// Fused 2-panel (`12 x 32`) AVX-512 VNNI microkernel: 24 `vpdpbusd` per 14 loads (`2x` broadcast reuse!) +
/// fused `(acc - 64*cs)*sx` accumulation directly into `acc.f0[0..12]` & `acc.f1[0..12]`.
#[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
#[inline(always)]
unsafe fn vnni_group_r12_p2(xq: *const u8, xs: usize, nq: usize, w0: *const i8, w_panel_stride: usize,
                            acc: *mut VnniAcc12x2) {
    if nq == 0 {
        return;
    }
    let x0 = xq;
    let x1 = xq.add(xs);
    let x2 = xq.add(2 * xs);
    let x3 = xq.add(3 * xs);
    let x4 = xq.add(4 * xs);
    let x5 = xq.add(5 * xs);
    let xs6 = 6 * xs;
    core::arch::asm!(
        "vpxord zmm0, zmm0, zmm0",   "vpxord zmm1, zmm1, zmm1",
        "vpxord zmm2, zmm2, zmm2",   "vpxord zmm3, zmm3, zmm3",
        "vpxord zmm4, zmm4, zmm4",   "vpxord zmm5, zmm5, zmm5",
        "vpxord zmm6, zmm6, zmm6",   "vpxord zmm7, zmm7, zmm7",
        "vpxord zmm8, zmm8, zmm8",   "vpxord zmm9, zmm9, zmm9",
        "vpxord zmm10, zmm10, zmm10","vpxord zmm11, zmm11, zmm11",
        "vpxord zmm12, zmm12, zmm12","vpxord zmm13, zmm13, zmm13",
        "vpxord zmm14, zmm14, zmm14","vpxord zmm15, zmm15, zmm15",
        "vpxord zmm16, zmm16, zmm16","vpxord zmm17, zmm17, zmm17",
        "vpxord zmm18, zmm18, zmm18","vpxord zmm19, zmm19, zmm19",
        "vpxord zmm20, zmm20, zmm20","vpxord zmm21, zmm21, zmm21",
        "vpxord zmm22, zmm22, zmm22","vpxord zmm23, zmm23, zmm23",
        "2:",
        "vmovdqu32 zmm24, [{wp}]",
        "vmovdqu32 zmm25, [{wp} + {wps}]",
        "vpbroadcastd zmm26, dword ptr [{x0}]",
        "vpbroadcastd zmm27, dword ptr [{x1}]",
        "vpbroadcastd zmm28, dword ptr [{x2}]",
        "vpbroadcastd zmm29, dword ptr [{x3}]",
        "vpdpbusd zmm0,  zmm26, zmm24", "vpdpbusd zmm12, zmm26, zmm25",
        "vpdpbusd zmm1,  zmm27, zmm24", "vpdpbusd zmm13, zmm27, zmm25",
        "vpdpbusd zmm2,  zmm28, zmm24", "vpdpbusd zmm14, zmm28, zmm25",
        "vpdpbusd zmm3,  zmm29, zmm24", "vpdpbusd zmm15, zmm29, zmm25",
        "vpbroadcastd zmm26, dword ptr [{x4}]",
        "vpbroadcastd zmm27, dword ptr [{x5}]",
        "vpbroadcastd zmm28, dword ptr [{x0} + {xs6}]",
        "vpbroadcastd zmm29, dword ptr [{x1} + {xs6}]",
        "vpdpbusd zmm4,  zmm26, zmm24", "vpdpbusd zmm16, zmm26, zmm25",
        "vpdpbusd zmm5,  zmm27, zmm24", "vpdpbusd zmm17, zmm27, zmm25",
        "vpdpbusd zmm6,  zmm28, zmm24", "vpdpbusd zmm18, zmm28, zmm25",
        "vpdpbusd zmm7,  zmm29, zmm24", "vpdpbusd zmm19, zmm29, zmm25",
        "vpbroadcastd zmm26, dword ptr [{x2} + {xs6}]",
        "vpbroadcastd zmm27, dword ptr [{x3} + {xs6}]",
        "vpbroadcastd zmm28, dword ptr [{x4} + {xs6}]",
        "vpbroadcastd zmm29, dword ptr [{x5} + {xs6}]",
        "vpdpbusd zmm8,  zmm26, zmm24", "vpdpbusd zmm20, zmm26, zmm25",
        "vpdpbusd zmm9,  zmm27, zmm24", "vpdpbusd zmm21, zmm27, zmm25",
        "vpdpbusd zmm10, zmm28, zmm24", "vpdpbusd zmm22, zmm28, zmm25",
        "vpdpbusd zmm11, zmm29, zmm24", "vpdpbusd zmm23, zmm29, zmm25",
        "add {x0}, 4", "add {x1}, 4", "add {x2}, 4",
        "add {x3}, 4", "add {x4}, 4", "add {x5}, 4",
        "add {wp}, 64",
        "dec {cnt}",
        "jnz 2b",
        // Fused epilogue: cs0 at +1536, cs1 at +1600, sx[0..12] at +1664
        "vmovdqu32 zmm24, [{op} + 1536]", "vpslld zmm24, zmm24, 6",
        "vmovdqu32 zmm25, [{op} + 1600]", "vpslld zmm25, zmm25, 6",
        "vpsubd zmm0, zmm0, zmm24",   "vcvtdq2ps zmm0, zmm0",   "vmovups zmm26, [{op}]",        "vfmadd231ps zmm26, zmm0,  dword ptr [{op} + 1664]{{1to16}}", "vmovups [{op}], zmm26",
        "vpsubd zmm12, zmm12, zmm25", "vcvtdq2ps zmm12, zmm12", "vmovups zmm27, [{op} + 768]",  "vfmadd231ps zmm27, zmm12, dword ptr [{op} + 1664]{{1to16}}", "vmovups [{op} + 768], zmm27",
        "vpsubd zmm1, zmm1, zmm24",   "vcvtdq2ps zmm1, zmm1",   "vmovups zmm26, [{op} + 64]",   "vfmadd231ps zmm26, zmm1,  dword ptr [{op} + 1668]{{1to16}}", "vmovups [{op} + 64], zmm26",
        "vpsubd zmm13, zmm13, zmm25", "vcvtdq2ps zmm13, zmm13", "vmovups zmm27, [{op} + 832]",  "vfmadd231ps zmm27, zmm13, dword ptr [{op} + 1668]{{1to16}}", "vmovups [{op} + 832], zmm27",
        "vpsubd zmm2, zmm2, zmm24",   "vcvtdq2ps zmm2, zmm2",   "vmovups zmm26, [{op} + 128]",  "vfmadd231ps zmm26, zmm2,  dword ptr [{op} + 1672]{{1to16}}", "vmovups [{op} + 128], zmm26",
        "vpsubd zmm14, zmm14, zmm25", "vcvtdq2ps zmm14, zmm14", "vmovups zmm27, [{op} + 896]",  "vfmadd231ps zmm27, zmm14, dword ptr [{op} + 1672]{{1to16}}", "vmovups [{op} + 896], zmm27",
        "vpsubd zmm3, zmm3, zmm24",   "vcvtdq2ps zmm3, zmm3",   "vmovups zmm26, [{op} + 192]",  "vfmadd231ps zmm26, zmm3,  dword ptr [{op} + 1676]{{1to16}}", "vmovups [{op} + 192], zmm26",
        "vpsubd zmm15, zmm15, zmm25", "vcvtdq2ps zmm15, zmm15", "vmovups zmm27, [{op} + 960]",  "vfmadd231ps zmm27, zmm15, dword ptr [{op} + 1676]{{1to16}}", "vmovups [{op} + 960], zmm27",
        "vpsubd zmm4, zmm4, zmm24",   "vcvtdq2ps zmm4, zmm4",   "vmovups zmm26, [{op} + 256]",  "vfmadd231ps zmm26, zmm4,  dword ptr [{op} + 1680]{{1to16}}", "vmovups [{op} + 256], zmm26",
        "vpsubd zmm16, zmm16, zmm25", "vcvtdq2ps zmm16, zmm16", "vmovups zmm27, [{op} + 1024]", "vfmadd231ps zmm27, zmm16, dword ptr [{op} + 1680]{{1to16}}", "vmovups [{op} + 1024], zmm27",
        "vpsubd zmm5, zmm5, zmm24",   "vcvtdq2ps zmm5, zmm5",   "vmovups zmm26, [{op} + 320]",  "vfmadd231ps zmm26, zmm5,  dword ptr [{op} + 1684]{{1to16}}", "vmovups [{op} + 320], zmm26",
        "vpsubd zmm17, zmm17, zmm25", "vcvtdq2ps zmm17, zmm17", "vmovups zmm27, [{op} + 1088]", "vfmadd231ps zmm27, zmm17, dword ptr [{op} + 1684]{{1to16}}", "vmovups [{op} + 1088], zmm27",
        "vpsubd zmm6, zmm6, zmm24",   "vcvtdq2ps zmm6, zmm6",   "vmovups zmm26, [{op} + 384]",  "vfmadd231ps zmm26, zmm6,  dword ptr [{op} + 1688]{{1to16}}", "vmovups [{op} + 384], zmm26",
        "vpsubd zmm18, zmm18, zmm25", "vcvtdq2ps zmm18, zmm18", "vmovups zmm27, [{op} + 1152]", "vfmadd231ps zmm27, zmm18, dword ptr [{op} + 1688]{{1to16}}", "vmovups [{op} + 1152], zmm27",
        "vpsubd zmm7, zmm7, zmm24",   "vcvtdq2ps zmm7, zmm7",   "vmovups zmm26, [{op} + 448]",  "vfmadd231ps zmm26, zmm7,  dword ptr [{op} + 1692]{{1to16}}", "vmovups [{op} + 448], zmm26",
        "vpsubd zmm19, zmm19, zmm25", "vcvtdq2ps zmm19, zmm19", "vmovups zmm27, [{op} + 1216]", "vfmadd231ps zmm27, zmm19, dword ptr [{op} + 1692]{{1to16}}", "vmovups [{op} + 1216], zmm27",
        "vpsubd zmm8, zmm8, zmm24",   "vcvtdq2ps zmm8, zmm8",   "vmovups zmm26, [{op} + 512]",  "vfmadd231ps zmm26, zmm8,  dword ptr [{op} + 1696]{{1to16}}", "vmovups [{op} + 512], zmm26",
        "vpsubd zmm20, zmm20, zmm25", "vcvtdq2ps zmm20, zmm20", "vmovups zmm27, [{op} + 1280]", "vfmadd231ps zmm27, zmm20, dword ptr [{op} + 1696]{{1to16}}", "vmovups [{op} + 1280], zmm27",
        "vpsubd zmm9, zmm9, zmm24",   "vcvtdq2ps zmm9, zmm9",   "vmovups zmm26, [{op} + 576]",  "vfmadd231ps zmm26, zmm9,  dword ptr [{op} + 1700]{{1to16}}", "vmovups [{op} + 576], zmm26",
        "vpsubd zmm21, zmm21, zmm25", "vcvtdq2ps zmm21, zmm21", "vmovups zmm27, [{op} + 1344]", "vfmadd231ps zmm27, zmm21, dword ptr [{op} + 1700]{{1to16}}", "vmovups [{op} + 1344], zmm27",
        "vpsubd zmm10, zmm10, zmm24", "vcvtdq2ps zmm10, zmm10", "vmovups zmm26, [{op} + 640]",  "vfmadd231ps zmm26, zmm10, dword ptr [{op} + 1704]{{1to16}}", "vmovups [{op} + 640], zmm26",
        "vpsubd zmm22, zmm22, zmm25", "vcvtdq2ps zmm22, zmm22", "vmovups zmm27, [{op} + 1408]", "vfmadd231ps zmm27, zmm22, dword ptr [{op} + 1704]{{1to16}}", "vmovups [{op} + 1408], zmm27",
        "vpsubd zmm11, zmm11, zmm24", "vcvtdq2ps zmm11, zmm11", "vmovups zmm26, [{op} + 704]",  "vfmadd231ps zmm26, zmm11, dword ptr [{op} + 1708]{{1to16}}", "vmovups [{op} + 704], zmm26",
        "vpsubd zmm23, zmm23, zmm25", "vcvtdq2ps zmm23, zmm23", "vmovups zmm27, [{op} + 1472]", "vfmadd231ps zmm27, zmm23, dword ptr [{op} + 1708]{{1to16}}", "vmovups [{op} + 1472], zmm27",
        x0 = inout(reg) x0 => _, x1 = inout(reg) x1 => _, x2 = inout(reg) x2 => _,
        x3 = inout(reg) x3 => _, x4 = inout(reg) x4 => _, x5 = inout(reg) x5 => _,
        xs6 = in(reg) xs6, wp = inout(reg) w0 => _, wps = in(reg) w_panel_stride,
        cnt = inout(reg) nq => _, op = in(reg) acc,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
        out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
        out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
        out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
        out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
        out("zmm28") _, out("zmm29") _,
        options(nostack),
    );
}

/// Fused 2-panel (`12 x 32`) `Q_u8 @ K_i8^T` AVX-512 VNNI microkernel: computes `12 x 32` scores and stores
/// dequantized floats directly into `s_blk [12, s_stride]`.
#[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
#[inline(always)]
unsafe fn vnni_qk_r12_p2(xq: *const u8, xs: usize, nq: usize, k0: *const i8, k_panel_stride: usize,
                         ctx: *const VnniQk12x2) {
    let x0 = xq;
    let x1 = xq.add(xs);
    let x2 = xq.add(2 * xs);
    let x3 = xq.add(3 * xs);
    let x4 = xq.add(4 * xs);
    let x5 = xq.add(5 * xs);
    let xs6 = 6 * xs;
    core::arch::asm!(
        "vpxord zmm0, zmm0, zmm0",   "vpxord zmm1, zmm1, zmm1",
        "vpxord zmm2, zmm2, zmm2",   "vpxord zmm3, zmm3, zmm3",
        "vpxord zmm4, zmm4, zmm4",   "vpxord zmm5, zmm5, zmm5",
        "vpxord zmm6, zmm6, zmm6",   "vpxord zmm7, zmm7, zmm7",
        "vpxord zmm8, zmm8, zmm8",   "vpxord zmm9, zmm9, zmm9",
        "vpxord zmm10, zmm10, zmm10","vpxord zmm11, zmm11, zmm11",
        "vpxord zmm12, zmm12, zmm12","vpxord zmm13, zmm13, zmm13",
        "vpxord zmm14, zmm14, zmm14","vpxord zmm15, zmm15, zmm15",
        "vpxord zmm16, zmm16, zmm16","vpxord zmm17, zmm17, zmm17",
        "vpxord zmm18, zmm18, zmm18","vpxord zmm19, zmm19, zmm19",
        "vpxord zmm20, zmm20, zmm20","vpxord zmm21, zmm21, zmm21",
        "vpxord zmm22, zmm22, zmm22","vpxord zmm23, zmm23, zmm23",
        "2:",
        "vmovdqu32 zmm24, [{wp}]",
        "vmovdqu32 zmm25, [{wp} + {wps}]",
        "vpbroadcastd zmm26, dword ptr [{x0}]",
        "vpbroadcastd zmm27, dword ptr [{x1}]",
        "vpbroadcastd zmm28, dword ptr [{x2}]",
        "vpbroadcastd zmm29, dword ptr [{x3}]",
        "vpdpbusd zmm0,  zmm26, zmm24", "vpdpbusd zmm12, zmm26, zmm25",
        "vpdpbusd zmm1,  zmm27, zmm24", "vpdpbusd zmm13, zmm27, zmm25",
        "vpdpbusd zmm2,  zmm28, zmm24", "vpdpbusd zmm14, zmm28, zmm25",
        "vpdpbusd zmm3,  zmm29, zmm24", "vpdpbusd zmm15, zmm29, zmm25",
        "vpbroadcastd zmm26, dword ptr [{x4}]",
        "vpbroadcastd zmm27, dword ptr [{x5}]",
        "vpbroadcastd zmm28, dword ptr [{x0} + {xs6}]",
        "vpbroadcastd zmm29, dword ptr [{x1} + {xs6}]",
        "vpdpbusd zmm4,  zmm26, zmm24", "vpdpbusd zmm16, zmm26, zmm25",
        "vpdpbusd zmm5,  zmm27, zmm24", "vpdpbusd zmm17, zmm27, zmm25",
        "vpdpbusd zmm6,  zmm28, zmm24", "vpdpbusd zmm18, zmm28, zmm25",
        "vpdpbusd zmm7,  zmm29, zmm24", "vpdpbusd zmm19, zmm29, zmm25",
        "vpbroadcastd zmm26, dword ptr [{x2} + {xs6}]",
        "vpbroadcastd zmm27, dword ptr [{x3} + {xs6}]",
        "vpbroadcastd zmm28, dword ptr [{x4} + {xs6}]",
        "vpbroadcastd zmm29, dword ptr [{x5} + {xs6}]",
        "vpdpbusd zmm8,  zmm26, zmm24", "vpdpbusd zmm20, zmm26, zmm25",
        "vpdpbusd zmm9,  zmm27, zmm24", "vpdpbusd zmm21, zmm27, zmm25",
        "vpdpbusd zmm10, zmm28, zmm24", "vpdpbusd zmm22, zmm28, zmm25",
        "vpdpbusd zmm11, zmm29, zmm24", "vpdpbusd zmm23, zmm29, zmm25",
        "add {x0}, 4", "add {x1}, 4", "add {x2}, 4",
        "add {x3}, 4", "add {x4}, 4", "add {x5}, 4",
        "add {wp}, 64",
        "dec {cnt}",
        "jnz 2b",
        // Epilogue: reuse dead x0 = s_dst, x1 = s_stride
        "mov {x0}, qword ptr [{op} + 304]",
        "mov {x1}, qword ptr [{op} + 312]",
        "vmovdqu32 zmm24, [{op}]",      "vpslld zmm24, zmm24, 6",
        "vmovdqu32 zmm25, [{op} + 64]", "vpslld zmm25, zmm25, 6",
        "vmovups zmm26, [{op} + 128]",
        "vmovups zmm27, [{op} + 192]",
        "vmulps zmm28, zmm26, dword ptr [{op} + 256]{{1to16}}", "vmulps zmm29, zmm27, dword ptr [{op} + 256]{{1to16}}",
        "vpsubd zmm0, zmm0, zmm24",   "vcvtdq2ps zmm0, zmm0",   "vmulps zmm0, zmm0, zmm28",   "vmovups [{x0}], zmm0",
        "vpsubd zmm12, zmm12, zmm25", "vcvtdq2ps zmm12, zmm12", "vmulps zmm12, zmm12, zmm29", "vmovups [{x0} + 64], zmm12", "add {x0}, {x1}",
        "vmulps zmm28, zmm26, dword ptr [{op} + 260]{{1to16}}", "vmulps zmm29, zmm27, dword ptr [{op} + 260]{{1to16}}",
        "vpsubd zmm1, zmm1, zmm24",   "vcvtdq2ps zmm1, zmm1",   "vmulps zmm1, zmm1, zmm28",   "vmovups [{x0}], zmm1",
        "vpsubd zmm13, zmm13, zmm25", "vcvtdq2ps zmm13, zmm13", "vmulps zmm13, zmm13, zmm29", "vmovups [{x0} + 64], zmm13", "add {x0}, {x1}",
        "vmulps zmm28, zmm26, dword ptr [{op} + 264]{{1to16}}", "vmulps zmm29, zmm27, dword ptr [{op} + 264]{{1to16}}",
        "vpsubd zmm2, zmm2, zmm24",   "vcvtdq2ps zmm2, zmm2",   "vmulps zmm2, zmm2, zmm28",   "vmovups [{x0}], zmm2",
        "vpsubd zmm14, zmm14, zmm25", "vcvtdq2ps zmm14, zmm14", "vmulps zmm14, zmm14, zmm29", "vmovups [{x0} + 64], zmm14", "add {x0}, {x1}",
        "vmulps zmm28, zmm26, dword ptr [{op} + 268]{{1to16}}", "vmulps zmm29, zmm27, dword ptr [{op} + 268]{{1to16}}",
        "vpsubd zmm3, zmm3, zmm24",   "vcvtdq2ps zmm3, zmm3",   "vmulps zmm3, zmm3, zmm28",   "vmovups [{x0}], zmm3",
        "vpsubd zmm15, zmm15, zmm25", "vcvtdq2ps zmm15, zmm15", "vmulps zmm15, zmm15, zmm29", "vmovups [{x0} + 64], zmm15", "add {x0}, {x1}",
        "vmulps zmm28, zmm26, dword ptr [{op} + 272]{{1to16}}", "vmulps zmm29, zmm27, dword ptr [{op} + 272]{{1to16}}",
        "vpsubd zmm4, zmm4, zmm24",   "vcvtdq2ps zmm4, zmm4",   "vmulps zmm4, zmm4, zmm28",   "vmovups [{x0}], zmm4",
        "vpsubd zmm16, zmm16, zmm25", "vcvtdq2ps zmm16, zmm16", "vmulps zmm16, zmm16, zmm29", "vmovups [{x0} + 64], zmm16", "add {x0}, {x1}",
        "vmulps zmm28, zmm26, dword ptr [{op} + 276]{{1to16}}", "vmulps zmm29, zmm27, dword ptr [{op} + 276]{{1to16}}",
        "vpsubd zmm5, zmm5, zmm24",   "vcvtdq2ps zmm5, zmm5",   "vmulps zmm5, zmm5, zmm28",   "vmovups [{x0}], zmm5",
        "vpsubd zmm17, zmm17, zmm25", "vcvtdq2ps zmm17, zmm17", "vmulps zmm17, zmm17, zmm29", "vmovups [{x0} + 64], zmm17", "add {x0}, {x1}",
        "vmulps zmm28, zmm26, dword ptr [{op} + 280]{{1to16}}", "vmulps zmm29, zmm27, dword ptr [{op} + 280]{{1to16}}",
        "vpsubd zmm6, zmm6, zmm24",   "vcvtdq2ps zmm6, zmm6",   "vmulps zmm6, zmm6, zmm28",   "vmovups [{x0}], zmm6",
        "vpsubd zmm18, zmm18, zmm25", "vcvtdq2ps zmm18, zmm18", "vmulps zmm18, zmm18, zmm29", "vmovups [{x0} + 64], zmm18", "add {x0}, {x1}",
        "vmulps zmm28, zmm26, dword ptr [{op} + 284]{{1to16}}", "vmulps zmm29, zmm27, dword ptr [{op} + 284]{{1to16}}",
        "vpsubd zmm7, zmm7, zmm24",   "vcvtdq2ps zmm7, zmm7",   "vmulps zmm7, zmm7, zmm28",   "vmovups [{x0}], zmm7",
        "vpsubd zmm19, zmm19, zmm25", "vcvtdq2ps zmm19, zmm19", "vmulps zmm19, zmm19, zmm29", "vmovups [{x0} + 64], zmm19", "add {x0}, {x1}",
        "vmulps zmm28, zmm26, dword ptr [{op} + 288]{{1to16}}", "vmulps zmm29, zmm27, dword ptr [{op} + 288]{{1to16}}",
        "vpsubd zmm8, zmm8, zmm24",   "vcvtdq2ps zmm8, zmm8",   "vmulps zmm8, zmm8, zmm28",   "vmovups [{x0}], zmm8",
        "vpsubd zmm20, zmm20, zmm25", "vcvtdq2ps zmm20, zmm20", "vmulps zmm20, zmm20, zmm29", "vmovups [{x0} + 64], zmm20", "add {x0}, {x1}",
        "vmulps zmm28, zmm26, dword ptr [{op} + 292]{{1to16}}", "vmulps zmm29, zmm27, dword ptr [{op} + 292]{{1to16}}",
        "vpsubd zmm9, zmm9, zmm24",   "vcvtdq2ps zmm9, zmm9",   "vmulps zmm9, zmm9, zmm28",   "vmovups [{x0}], zmm9",
        "vpsubd zmm21, zmm21, zmm25", "vcvtdq2ps zmm21, zmm21", "vmulps zmm21, zmm21, zmm29", "vmovups [{x0} + 64], zmm21", "add {x0}, {x1}",
        "vmulps zmm28, zmm26, dword ptr [{op} + 296]{{1to16}}", "vmulps zmm29, zmm27, dword ptr [{op} + 296]{{1to16}}",
        "vpsubd zmm10, zmm10, zmm24", "vcvtdq2ps zmm10, zmm10", "vmulps zmm10, zmm10, zmm28", "vmovups [{x0}], zmm10",
        "vpsubd zmm22, zmm22, zmm25", "vcvtdq2ps zmm22, zmm22", "vmulps zmm22, zmm22, zmm29", "vmovups [{x0} + 64], zmm22", "add {x0}, {x1}",
        "vmulps zmm28, zmm26, dword ptr [{op} + 300]{{1to16}}", "vmulps zmm29, zmm27, dword ptr [{op} + 300]{{1to16}}",
        "vpsubd zmm11, zmm11, zmm24", "vcvtdq2ps zmm11, zmm11", "vmulps zmm11, zmm11, zmm28", "vmovups [{x0}], zmm11",
        "vpsubd zmm23, zmm23, zmm25", "vcvtdq2ps zmm23, zmm23", "vmulps zmm23, zmm23, zmm29", "vmovups [{x0} + 64], zmm23",
        x0 = inout(reg) x0 => _, x1 = inout(reg) x1 => _, x2 = inout(reg) x2 => _,
        x3 = inout(reg) x3 => _, x4 = inout(reg) x4 => _, x5 = inout(reg) x5 => _,
        xs6 = in(reg) xs6, wp = inout(reg) k0 => _, wps = in(reg) k_panel_stride,
        cnt = inout(reg) nq => _, op = in(reg) ctx,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
        out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
        out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
        out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
        out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
        out("zmm28") _, out("zmm29") _,
        options(nostack),
    );
}

/// Fused 4-panel (`6 x 64`) `P_u8 @ V_i8` AVX-512 VNNI microkernel (zero-point 0, 24 `vpdpbusd` per 10 loads,
/// single pass over `p_u8`, streaming 256 bytes/step of interleaved `V [nq_g, 4, 16, 4]`, fused scale & store).
#[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
#[inline(always)]
unsafe fn vnni_pv_r6_d64(p: *const u8, ps: usize, nq_g: usize, v: *const i8, ctx: *const VnniPv6) {
    let x0 = p;
    let x1 = p.add(ps);
    let x2 = p.add(2 * ps);
    let x3 = p.add(3 * ps);
    let x4 = p.add(4 * ps);
    let x5 = p.add(5 * ps);
    core::arch::asm!(
        "vpxord zmm0, zmm0, zmm0",   "vpxord zmm1, zmm1, zmm1",   "vpxord zmm2, zmm2, zmm2",   "vpxord zmm3, zmm3, zmm3",
        "vpxord zmm4, zmm4, zmm4",   "vpxord zmm5, zmm5, zmm5",   "vpxord zmm6, zmm6, zmm6",   "vpxord zmm7, zmm7, zmm7",
        "vpxord zmm8, zmm8, zmm8",   "vpxord zmm9, zmm9, zmm9",   "vpxord zmm10, zmm10, zmm10","vpxord zmm11, zmm11, zmm11",
        "vpxord zmm12, zmm12, zmm12","vpxord zmm13, zmm13, zmm13","vpxord zmm14, zmm14, zmm14","vpxord zmm15, zmm15, zmm15",
        "vpxord zmm16, zmm16, zmm16","vpxord zmm17, zmm17, zmm17","vpxord zmm18, zmm18, zmm18","vpxord zmm19, zmm19, zmm19",
        "vpxord zmm20, zmm20, zmm20","vpxord zmm21, zmm21, zmm21","vpxord zmm22, zmm22, zmm22","vpxord zmm23, zmm23, zmm23",
        "2:",
        "vmovdqu32 zmm24, [{vp}]",
        "vmovdqu32 zmm25, [{vp} + 64]",
        "vmovdqu32 zmm26, [{vp} + 128]",
        "vmovdqu32 zmm27, [{vp} + 192]",
        "vpbroadcastd zmm28, dword ptr [{x0}]",
        "vpbroadcastd zmm29, dword ptr [{x1}]",
        "vpbroadcastd zmm30, dword ptr [{x2}]",
        "vpdpbusd zmm0,  zmm28, zmm24", "vpdpbusd zmm1,  zmm28, zmm25", "vpdpbusd zmm2,  zmm28, zmm26", "vpdpbusd zmm3,  zmm28, zmm27",
        "vpdpbusd zmm4,  zmm29, zmm24", "vpdpbusd zmm5,  zmm29, zmm25", "vpdpbusd zmm6,  zmm29, zmm26", "vpdpbusd zmm7,  zmm29, zmm27",
        "vpdpbusd zmm8,  zmm30, zmm24", "vpdpbusd zmm9,  zmm30, zmm25", "vpdpbusd zmm10, zmm30, zmm26", "vpdpbusd zmm11, zmm30, zmm27",
        "vpbroadcastd zmm28, dword ptr [{x3}]",
        "vpbroadcastd zmm29, dword ptr [{x4}]",
        "vpbroadcastd zmm30, dword ptr [{x5}]",
        "vpdpbusd zmm12, zmm28, zmm24", "vpdpbusd zmm13, zmm28, zmm25", "vpdpbusd zmm14, zmm28, zmm26", "vpdpbusd zmm15, zmm28, zmm27",
        "vpdpbusd zmm16, zmm29, zmm24", "vpdpbusd zmm17, zmm29, zmm25", "vpdpbusd zmm18, zmm29, zmm26", "vpdpbusd zmm19, zmm29, zmm27",
        "vpdpbusd zmm20, zmm30, zmm24", "vpdpbusd zmm21, zmm30, zmm25", "vpdpbusd zmm22, zmm30, zmm26", "vpdpbusd zmm23, zmm30, zmm27",
        "add {x0}, 4", "add {x1}, 4", "add {x2}, 4",
        "add {x3}, 4", "add {x4}, 4", "add {x5}, 4",
        "add {vp}, 256",
        "dec {cnt}",
        "jnz 2b",
        // Fused scale & store epilogue
        "mov {x0}, qword ptr [{op} + 280]",
        "mov {x1}, qword ptr [{op} + 288]",
        "vmovups zmm24, [{op}]",
        "vmovups zmm25, [{op} + 64]",
        "vmovups zmm26, [{op} + 128]",
        "vmovups zmm27, [{op} + 192]",
        "vbroadcastss zmm28, dword ptr [{op} + 256]",
        "vcvtdq2ps zmm0, zmm0",   "vmulps zmm0, zmm0, zmm24",   "vmulps zmm0, zmm0, zmm28",   "vmovups [{x0}], zmm0",
        "vcvtdq2ps zmm1, zmm1",   "vmulps zmm1, zmm1, zmm25",   "vmulps zmm1, zmm1, zmm28",   "vmovups [{x0} + 64], zmm1",
        "vcvtdq2ps zmm2, zmm2",   "vmulps zmm2, zmm2, zmm26",   "vmulps zmm2, zmm2, zmm28",   "vmovups [{x0} + 128], zmm2",
        "vcvtdq2ps zmm3, zmm3",   "vmulps zmm3, zmm3, zmm27",   "vmulps zmm3, zmm3, zmm28",   "vmovups [{x0} + 192], zmm3", "add {x0}, {x1}",
        "vbroadcastss zmm28, dword ptr [{op} + 260]",
        "vcvtdq2ps zmm4, zmm4",   "vmulps zmm4, zmm4, zmm24",   "vmulps zmm4, zmm4, zmm28",   "vmovups [{x0}], zmm4",
        "vcvtdq2ps zmm5, zmm5",   "vmulps zmm5, zmm5, zmm25",   "vmulps zmm5, zmm5, zmm28",   "vmovups [{x0} + 64], zmm5",
        "vcvtdq2ps zmm6, zmm6",   "vmulps zmm6, zmm6, zmm26",   "vmulps zmm6, zmm6, zmm28",   "vmovups [{x0} + 128], zmm6",
        "vcvtdq2ps zmm7, zmm7",   "vmulps zmm7, zmm7, zmm27",   "vmulps zmm7, zmm7, zmm28",   "vmovups [{x0} + 192], zmm7", "add {x0}, {x1}",
        "vbroadcastss zmm28, dword ptr [{op} + 264]",
        "vcvtdq2ps zmm8, zmm8",   "vmulps zmm8, zmm8, zmm24",   "vmulps zmm8, zmm8, zmm28",   "vmovups [{x0}], zmm8",
        "vcvtdq2ps zmm9, zmm9",   "vmulps zmm9, zmm9, zmm25",   "vmulps zmm9, zmm9, zmm28",   "vmovups [{x0} + 64], zmm9",
        "vcvtdq2ps zmm10, zmm10", "vmulps zmm10, zmm10, zmm26", "vmulps zmm10, zmm10, zmm28", "vmovups [{x0} + 128], zmm10",
        "vcvtdq2ps zmm11, zmm11", "vmulps zmm11, zmm11, zmm27", "vmulps zmm11, zmm11, zmm28", "vmovups [{x0} + 192], zmm11", "add {x0}, {x1}",
        "vbroadcastss zmm28, dword ptr [{op} + 268]",
        "vcvtdq2ps zmm12, zmm12", "vmulps zmm12, zmm12, zmm24", "vmulps zmm12, zmm12, zmm28", "vmovups [{x0}], zmm12",
        "vcvtdq2ps zmm13, zmm13", "vmulps zmm13, zmm13, zmm25", "vmulps zmm13, zmm13, zmm28", "vmovups [{x0} + 64], zmm13",
        "vcvtdq2ps zmm14, zmm14", "vmulps zmm14, zmm14, zmm26", "vmulps zmm14, zmm14, zmm28", "vmovups [{x0} + 128], zmm14",
        "vcvtdq2ps zmm15, zmm15", "vmulps zmm15, zmm15, zmm27", "vmulps zmm15, zmm15, zmm28", "vmovups [{x0} + 192], zmm15", "add {x0}, {x1}",
        "vbroadcastss zmm28, dword ptr [{op} + 272]",
        "vcvtdq2ps zmm16, zmm16", "vmulps zmm16, zmm16, zmm24", "vmulps zmm16, zmm16, zmm28", "vmovups [{x0}], zmm16",
        "vcvtdq2ps zmm17, zmm17", "vmulps zmm17, zmm17, zmm25", "vmulps zmm17, zmm17, zmm28", "vmovups [{x0} + 64], zmm17",
        "vcvtdq2ps zmm18, zmm18", "vmulps zmm18, zmm18, zmm26", "vmulps zmm18, zmm18, zmm28", "vmovups [{x0} + 128], zmm18",
        "vcvtdq2ps zmm19, zmm19", "vmulps zmm19, zmm19, zmm27", "vmulps zmm19, zmm19, zmm28", "vmovups [{x0} + 192], zmm19", "add {x0}, {x1}",
        "vbroadcastss zmm28, dword ptr [{op} + 276]",
        "vcvtdq2ps zmm20, zmm20", "vmulps zmm20, zmm20, zmm24", "vmulps zmm20, zmm20, zmm28", "vmovups [{x0}], zmm20",
        "vcvtdq2ps zmm21, zmm21", "vmulps zmm21, zmm21, zmm25", "vmulps zmm21, zmm21, zmm28", "vmovups [{x0} + 64], zmm21",
        "vcvtdq2ps zmm22, zmm22", "vmulps zmm22, zmm22, zmm26", "vmulps zmm22, zmm22, zmm28", "vmovups [{x0} + 128], zmm22",
        "vcvtdq2ps zmm23, zmm23", "vmulps zmm23, zmm23, zmm27", "vmulps zmm23, zmm23, zmm28", "vmovups [{x0} + 192], zmm23",
        x0 = inout(reg) x0 => _, x1 = inout(reg) x1 => _, x2 = inout(reg) x2 => _,
        x3 = inout(reg) x3 => _, x4 = inout(reg) x4 => _, x5 = inout(reg) x5 => _,
        vp = inout(reg) v => _, cnt = inout(reg) nq_g => _, op = in(reg) ctx,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
        out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
        out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
        out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
        out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
        out("zmm28") _, out("zmm29") _, out("zmm30") _,
        options(nostack),
    );
}

/// Fused single-panel AVX-512 VNNI `vpdpbusd` + `(acc - 64*cs)*sx` accumulation directly into `acc.f[0..12]`.
#[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
#[inline(always)]
unsafe fn vnni_group_r12(xq: *const u8, xs: usize, nq: usize, w: *const i8, acc: *mut VnniAcc12) {
    if nq == 0 {
        return;
    }
    let x0 = xq;
    let x1 = xq.add(xs);
    let x2 = xq.add(2 * xs);
    let x3 = xq.add(3 * xs);
    let x4 = xq.add(4 * xs);
    let x5 = xq.add(5 * xs);
    let xs6 = 6 * xs;
    core::arch::asm!(
        "vpxord zmm0, zmm0, zmm0",   "vpxord zmm1, zmm1, zmm1",
        "vpxord zmm2, zmm2, zmm2",   "vpxord zmm3, zmm3, zmm3",
        "vpxord zmm4, zmm4, zmm4",   "vpxord zmm5, zmm5, zmm5",
        "vpxord zmm6, zmm6, zmm6",   "vpxord zmm7, zmm7, zmm7",
        "vpxord zmm8, zmm8, zmm8",   "vpxord zmm9, zmm9, zmm9",
        "vpxord zmm10, zmm10, zmm10","vpxord zmm11, zmm11, zmm11",
        "2:",
        "vmovdqu32 zmm16, [{wp}]",
        "vpbroadcastd zmm17, dword ptr [{x0}]",
        "vpbroadcastd zmm18, dword ptr [{x1}]",
        "vpbroadcastd zmm19, dword ptr [{x2}]",
        "vpbroadcastd zmm20, dword ptr [{x3}]",
        "vpdpbusd zmm0, zmm17, zmm16",
        "vpdpbusd zmm1, zmm18, zmm16",
        "vpdpbusd zmm2, zmm19, zmm16",
        "vpdpbusd zmm3, zmm20, zmm16",
        "vpbroadcastd zmm17, dword ptr [{x4}]",
        "vpbroadcastd zmm18, dword ptr [{x5}]",
        "vpbroadcastd zmm19, dword ptr [{x0} + {xs6}]",
        "vpbroadcastd zmm20, dword ptr [{x1} + {xs6}]",
        "vpdpbusd zmm4, zmm17, zmm16",
        "vpdpbusd zmm5, zmm18, zmm16",
        "vpdpbusd zmm6, zmm19, zmm16",
        "vpdpbusd zmm7, zmm20, zmm16",
        "vpbroadcastd zmm17, dword ptr [{x2} + {xs6}]",
        "vpbroadcastd zmm18, dword ptr [{x3} + {xs6}]",
        "vpbroadcastd zmm19, dword ptr [{x4} + {xs6}]",
        "vpbroadcastd zmm20, dword ptr [{x5} + {xs6}]",
        "vpdpbusd zmm8, zmm17, zmm16",
        "vpdpbusd zmm9, zmm18, zmm16",
        "vpdpbusd zmm10, zmm19, zmm16",
        "vpdpbusd zmm11, zmm20, zmm16",
        "add {x0}, 4", "add {x1}, 4", "add {x2}, 4",
        "add {x3}, 4", "add {x4}, 4", "add {x5}, 4",
        "add {wp}, 64",
        "dec {cnt}",
        "jnz 2b",
        "vmovdqu32 zmm16, [{op} + 768]",
        "vpslld zmm16, zmm16, 6",
        "vpsubd zmm0, zmm0, zmm16",   "vcvtdq2ps zmm0, zmm0",   "vmovups zmm17, [{op}]",       "vfmadd231ps zmm17, zmm0, dword ptr [{op} + 832]{{1to16}}",  "vmovups [{op}], zmm17",
        "vpsubd zmm1, zmm1, zmm16",   "vcvtdq2ps zmm1, zmm1",   "vmovups zmm18, [{op} + 64]",  "vfmadd231ps zmm18, zmm1, dword ptr [{op} + 836]{{1to16}}",  "vmovups [{op} + 64], zmm18",
        "vpsubd zmm2, zmm2, zmm16",   "vcvtdq2ps zmm2, zmm2",   "vmovups zmm19, [{op} + 128]", "vfmadd231ps zmm19, zmm2, dword ptr [{op} + 840]{{1to16}}",  "vmovups [{op} + 128], zmm19",
        "vpsubd zmm3, zmm3, zmm16",   "vcvtdq2ps zmm3, zmm3",   "vmovups zmm20, [{op} + 192]", "vfmadd231ps zmm20, zmm3, dword ptr [{op} + 844]{{1to16}}",  "vmovups [{op} + 192], zmm20",
        "vpsubd zmm4, zmm4, zmm16",   "vcvtdq2ps zmm4, zmm4",   "vmovups zmm17, [{op} + 256]", "vfmadd231ps zmm17, zmm4, dword ptr [{op} + 848]{{1to16}}",  "vmovups [{op} + 256], zmm17",
        "vpsubd zmm5, zmm5, zmm16",   "vcvtdq2ps zmm5, zmm5",   "vmovups zmm18, [{op} + 320]", "vfmadd231ps zmm18, zmm5, dword ptr [{op} + 852]{{1to16}}",  "vmovups [{op} + 320], zmm18",
        "vpsubd zmm6, zmm6, zmm16",   "vcvtdq2ps zmm6, zmm6",   "vmovups zmm19, [{op} + 384]", "vfmadd231ps zmm19, zmm6, dword ptr [{op} + 856]{{1to16}}",  "vmovups [{op} + 384], zmm19",
        "vpsubd zmm7, zmm7, zmm16",   "vcvtdq2ps zmm7, zmm7",   "vmovups zmm20, [{op} + 448]", "vfmadd231ps zmm20, zmm7, dword ptr [{op} + 860]{{1to16}}",  "vmovups [{op} + 448], zmm20",
        "vpsubd zmm8, zmm8, zmm16",   "vcvtdq2ps zmm8, zmm8",   "vmovups zmm17, [{op} + 512]", "vfmadd231ps zmm17, zmm8, dword ptr [{op} + 864]{{1to16}}",  "vmovups [{op} + 512], zmm17",
        "vpsubd zmm9, zmm9, zmm16",   "vcvtdq2ps zmm9, zmm9",   "vmovups zmm18, [{op} + 576]", "vfmadd231ps zmm18, zmm9, dword ptr [{op} + 868]{{1to16}}",  "vmovups [{op} + 576], zmm18",
        "vpsubd zmm10, zmm10, zmm16", "vcvtdq2ps zmm10, zmm10", "vmovups zmm19, [{op} + 640]", "vfmadd231ps zmm19, zmm10, dword ptr [{op} + 872]{{1to16}}", "vmovups [{op} + 640], zmm19",
        "vpsubd zmm11, zmm11, zmm16", "vcvtdq2ps zmm11, zmm11", "vmovups zmm20, [{op} + 704]", "vfmadd231ps zmm20, zmm11, dword ptr [{op} + 876]{{1to16}}", "vmovups [{op} + 704], zmm20",
        x0 = inout(reg) x0 => _, x1 = inout(reg) x1 => _, x2 = inout(reg) x2 => _,
        x3 = inout(reg) x3 => _, x4 = inout(reg) x4 => _, x5 = inout(reg) x5 => _,
        xs6 = in(reg) xs6, wp = inout(reg) w => _, cnt = inout(reg) nq => _, op = in(reg) acc,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
        out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _, out("zmm20") _,
        options(nostack),
    );
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
#[inline(always)]
unsafe fn vnni_r12(xq: *const u8, xs: usize, nq: usize, w: *const i8, out: *mut [i32; NR]) {
    if nq == 0 {
        for r in 0..12 {
            *out.add(r) = [0; NR];
        }
        return;
    }
    let x0 = xq;
    let x1 = xq.add(xs);
    let x2 = xq.add(2 * xs);
    let x3 = xq.add(3 * xs);
    let x4 = xq.add(4 * xs);
    let x5 = xq.add(5 * xs);
    let xs6 = 6 * xs;
    core::arch::asm!(
        "vpxord zmm0, zmm0, zmm0",   "vpxord zmm1, zmm1, zmm1",
        "vpxord zmm2, zmm2, zmm2",   "vpxord zmm3, zmm3, zmm3",
        "vpxord zmm4, zmm4, zmm4",   "vpxord zmm5, zmm5, zmm5",
        "vpxord zmm6, zmm6, zmm6",   "vpxord zmm7, zmm7, zmm7",
        "vpxord zmm8, zmm8, zmm8",   "vpxord zmm9, zmm9, zmm9",
        "vpxord zmm10, zmm10, zmm10","vpxord zmm11, zmm11, zmm11",
        "2:",
        "vmovdqu32 zmm16, [{wp}]",
        "vpbroadcastd zmm17, dword ptr [{x0}]",
        "vpbroadcastd zmm18, dword ptr [{x1}]",
        "vpbroadcastd zmm19, dword ptr [{x2}]",
        "vpbroadcastd zmm20, dword ptr [{x3}]",
        "vpdpbusd zmm0, zmm17, zmm16",
        "vpdpbusd zmm1, zmm18, zmm16",
        "vpdpbusd zmm2, zmm19, zmm16",
        "vpdpbusd zmm3, zmm20, zmm16",
        "vpbroadcastd zmm17, dword ptr [{x4}]",
        "vpbroadcastd zmm18, dword ptr [{x5}]",
        "vpbroadcastd zmm19, dword ptr [{x0} + {xs6}]",
        "vpbroadcastd zmm20, dword ptr [{x1} + {xs6}]",
        "vpdpbusd zmm4, zmm17, zmm16",
        "vpdpbusd zmm5, zmm18, zmm16",
        "vpdpbusd zmm6, zmm19, zmm16",
        "vpdpbusd zmm7, zmm20, zmm16",
        "vpbroadcastd zmm17, dword ptr [{x2} + {xs6}]",
        "vpbroadcastd zmm18, dword ptr [{x3} + {xs6}]",
        "vpbroadcastd zmm19, dword ptr [{x4} + {xs6}]",
        "vpbroadcastd zmm20, dword ptr [{x5} + {xs6}]",
        "vpdpbusd zmm8, zmm17, zmm16",
        "vpdpbusd zmm9, zmm18, zmm16",
        "vpdpbusd zmm10, zmm19, zmm16",
        "vpdpbusd zmm11, zmm20, zmm16",
        "add {x0}, 4", "add {x1}, 4", "add {x2}, 4",
        "add {x3}, 4", "add {x4}, 4", "add {x5}, 4",
        "add {wp}, 64",
        "dec {cnt}",
        "jnz 2b",
        "vmovdqu32 [{op}], zmm0",       "vmovdqu32 [{op} + 64], zmm1",
        "vmovdqu32 [{op} + 128], zmm2", "vmovdqu32 [{op} + 192], zmm3",
        "vmovdqu32 [{op} + 256], zmm4", "vmovdqu32 [{op} + 320], zmm5",
        "vmovdqu32 [{op} + 384], zmm6", "vmovdqu32 [{op} + 448], zmm7",
        "vmovdqu32 [{op} + 512], zmm8", "vmovdqu32 [{op} + 576], zmm9",
        "vmovdqu32 [{op} + 640], zmm10","vmovdqu32 [{op} + 704], zmm11",
        x0 = inout(reg) x0 => _, x1 = inout(reg) x1 => _, x2 = inout(reg) x2 => _,
        x3 = inout(reg) x3 => _, x4 = inout(reg) x4 => _, x5 = inout(reg) x5 => _,
        xs6 = in(reg) xs6, wp = inout(reg) w => _, cnt = inout(reg) nq => _, op = in(reg) out,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
        out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _, out("zmm20") _,
        options(nostack),
    );
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
#[inline(always)]
unsafe fn vnni_r6(xq: *const u8, xs: usize, nq: usize, w: *const i8, out: *mut [i32; NR]) {
    if nq == 0 {
        for r in 0..6 {
            *out.add(r) = [0; NR];
        }
        return;
    }
    let x0 = xq;
    let x1 = xq.add(xs);
    let x2 = xq.add(2 * xs);
    let x3 = xq.add(3 * xs);
    let x4 = xq.add(4 * xs);
    let x5 = xq.add(5 * xs);
    core::arch::asm!(
        "vpxord zmm0, zmm0, zmm0", "vpxord zmm1, zmm1, zmm1",
        "vpxord zmm2, zmm2, zmm2", "vpxord zmm3, zmm3, zmm3",
        "vpxord zmm4, zmm4, zmm4", "vpxord zmm5, zmm5, zmm5",
        "2:",
        "vmovdqu32 zmm16, [{wp}]",
        "vpbroadcastd zmm17, dword ptr [{x0}]",
        "vpbroadcastd zmm18, dword ptr [{x1}]",
        "vpbroadcastd zmm19, dword ptr [{x2}]",
        "vpdpbusd zmm0, zmm17, zmm16",
        "vpdpbusd zmm1, zmm18, zmm16",
        "vpdpbusd zmm2, zmm19, zmm16",
        "vpbroadcastd zmm17, dword ptr [{x3}]",
        "vpbroadcastd zmm18, dword ptr [{x4}]",
        "vpbroadcastd zmm19, dword ptr [{x5}]",
        "vpdpbusd zmm3, zmm17, zmm16",
        "vpdpbusd zmm4, zmm18, zmm16",
        "vpdpbusd zmm5, zmm19, zmm16",
        "add {x0}, 4", "add {x1}, 4", "add {x2}, 4",
        "add {x3}, 4", "add {x4}, 4", "add {x5}, 4",
        "add {wp}, 64",
        "dec {cnt}",
        "jnz 2b",
        "vmovdqu32 [{op}], zmm0",       "vmovdqu32 [{op} + 64], zmm1",
        "vmovdqu32 [{op} + 128], zmm2", "vmovdqu32 [{op} + 192], zmm3",
        "vmovdqu32 [{op} + 256], zmm4", "vmovdqu32 [{op} + 320], zmm5",
        x0 = inout(reg) x0 => _, x1 = inout(reg) x1 => _, x2 = inout(reg) x2 => _,
        x3 = inout(reg) x3 => _, x4 = inout(reg) x4 => _, x5 = inout(reg) x5 => _,
        wp = inout(reg) w => _, cnt = inout(reg) nq => _, op = in(reg) out,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _, out("zmm4") _, out("zmm5") _,
        out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
        options(nostack),
    );
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
#[inline(always)]
unsafe fn vnni_r1(xq: *const u8, nq: usize, w: *const i8, out: *mut [i32; NR]) {
    if nq == 0 {
        *out = [0; NR];
        return;
    }
    core::arch::asm!(
        "vpxord zmm0, zmm0, zmm0",
        "2:",
        "vmovdqu32 zmm1, [{wp}]",
        "vpbroadcastd zmm2, dword ptr [{xp}]",
        "vpdpbusd zmm0, zmm2, zmm1",
        "add {xp}, 4",
        "add {wp}, 64",
        "dec {cnt}",
        "jnz 2b",
        "vmovdqu32 [{op}], zmm0",
        xp = inout(reg) xq => _, wp = inout(reg) w => _, cnt = inout(reg) nq => _, op = in(reg) out,
        out("zmm0") _, out("zmm1") _, out("zmm2") _,
        options(nostack),
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn avx2_dot<const R: usize>(xq: *const u8, xs: usize, nq: usize, w: *const i8, out: &mut [[i32; NR]; R]) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let zi = _mm256_setzero_si256();
    let mut a = [[zi; 2]; R];
    let mut wp = w;
    for q in 0..nq {
        let w0 = _mm256_loadu_si256(wp as *const __m256i);
        let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
        for r in 0..R {
            let word = std::ptr::read_unaligned(xq.add(r * xs + 4 * q) as *const i32);
            let xv = _mm256_set1_epi32(word);
            a[r][0] = _mm256_add_epi32(a[r][0], _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w0), ones));
            a[r][1] = _mm256_add_epi32(a[r][1], _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w1), ones));
        }
        wp = wp.add(64);
    }
    for r in 0..R {
        let o = out[r].as_mut_ptr() as *mut __m256i;
        _mm256_storeu_si256(o, a[r][0]);
        _mm256_storeu_si256(o.add(1), a[r][1]);
    }
}

#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct NeonAcc6 {
    f: [[f32; NR]; 6], // 0..384
    cs: [i32; NR],     // 384..448
    sx: [f32; 8],      // 448..480 (6 valid + 2 pad)
}

#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct NeonQk6 {
    cs: [i32; NR],   // 0..64
    sk: [f32; NR],   // 64..128
    sq: [f32; 8],    // 128..160 (6 valid + 2 pad)
    s_dst: *mut f32, // 160..168
    s_stride: usize, // 168..176 (bytes)
}

#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct NeonPv6 {
    sv: [f32; NR],     // 0..64
    sp: [f32; 8],      // 64..96 (6 valid + 2 pad)
    out_dst: *mut f32, // 96..104
    out_stride: usize, // 104..112 (bytes)
}

/// Fused 4-quad lane-indexed AArch64 NEON `sdot` + `(acc - 64*cs)*sx` accumulation directly into `acc.f[0..6]`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn aarch64_sdot_group_r6(xq: *const u8, xs: usize, nq: usize, w: *const i8, acc: *mut NeonAcc6) {
    debug_assert_eq!(nq % 4, 0);
    let nq4 = nq / 4;
    if nq4 == 0 {
        return;
    }
    let x0 = xq;
    let x1 = xq.add(xs);
    let x2 = xq.add(2 * xs);
    let x3 = xq.add(3 * xs);
    let x4 = xq.add(4 * xs);
    let x5 = xq.add(5 * xs);
    core::arch::asm!(
        "movi v8.4s, #0",  "movi v9.4s, #0",  "movi v10.4s, #0", "movi v11.4s, #0",
        "movi v12.4s, #0", "movi v13.4s, #0", "movi v14.4s, #0", "movi v15.4s, #0",
        "movi v16.4s, #0", "movi v17.4s, #0", "movi v18.4s, #0", "movi v19.4s, #0",
        "movi v20.4s, #0", "movi v21.4s, #0", "movi v22.4s, #0", "movi v23.4s, #0",
        "movi v24.4s, #0", "movi v25.4s, #0", "movi v26.4s, #0", "movi v27.4s, #0",
        "movi v28.4s, #0", "movi v29.4s, #0", "movi v30.4s, #0", "movi v31.4s, #0",
        "2:",
        "ldr q0, [{x0}], #16", "ldr q1, [{x1}], #16", "ldr q2, [{x2}], #16",
        "ldr q3, [{x3}], #16", "ldr q4, [{x4}], #16", "ldr q5, [{x5}], #16",
        "ldp q6, q7, [{wp}]",
        "sdot v8.4s,  v6.16b, v0.4b[0]", "sdot v9.4s,  v7.16b, v0.4b[0]",
        "sdot v12.4s, v6.16b, v1.4b[0]", "sdot v13.4s, v7.16b, v1.4b[0]",
        "sdot v16.4s, v6.16b, v2.4b[0]", "sdot v17.4s, v7.16b, v2.4b[0]",
        "sdot v20.4s, v6.16b, v3.4b[0]", "sdot v21.4s, v7.16b, v3.4b[0]",
        "sdot v24.4s, v6.16b, v4.4b[0]", "sdot v25.4s, v7.16b, v4.4b[0]",
        "sdot v28.4s, v6.16b, v5.4b[0]", "sdot v29.4s, v7.16b, v5.4b[0]",
        "ldp q6, q7, [{wp}, #32]",
        "sdot v10.4s, v6.16b, v0.4b[0]", "sdot v11.4s, v7.16b, v0.4b[0]",
        "sdot v14.4s, v6.16b, v1.4b[0]", "sdot v15.4s, v7.16b, v1.4b[0]",
        "sdot v18.4s, v6.16b, v2.4b[0]", "sdot v19.4s, v7.16b, v2.4b[0]",
        "sdot v22.4s, v6.16b, v3.4b[0]", "sdot v23.4s, v7.16b, v3.4b[0]",
        "sdot v26.4s, v6.16b, v4.4b[0]", "sdot v27.4s, v7.16b, v4.4b[0]",
        "sdot v30.4s, v6.16b, v5.4b[0]", "sdot v31.4s, v7.16b, v5.4b[0]",
        "ldp q6, q7, [{wp}, #64]",
        "sdot v8.4s,  v6.16b, v0.4b[1]", "sdot v9.4s,  v7.16b, v0.4b[1]",
        "sdot v12.4s, v6.16b, v1.4b[1]", "sdot v13.4s, v7.16b, v1.4b[1]",
        "sdot v16.4s, v6.16b, v2.4b[1]", "sdot v17.4s, v7.16b, v2.4b[1]",
        "sdot v20.4s, v6.16b, v3.4b[1]", "sdot v21.4s, v7.16b, v3.4b[1]",
        "sdot v24.4s, v6.16b, v4.4b[1]", "sdot v25.4s, v7.16b, v4.4b[1]",
        "sdot v28.4s, v6.16b, v5.4b[1]", "sdot v29.4s, v7.16b, v5.4b[1]",
        "ldp q6, q7, [{wp}, #96]",
        "sdot v10.4s, v6.16b, v0.4b[1]", "sdot v11.4s, v7.16b, v0.4b[1]",
        "sdot v14.4s, v6.16b, v1.4b[1]", "sdot v15.4s, v7.16b, v1.4b[1]",
        "sdot v18.4s, v6.16b, v2.4b[1]", "sdot v19.4s, v7.16b, v2.4b[1]",
        "sdot v22.4s, v6.16b, v3.4b[1]", "sdot v23.4s, v7.16b, v3.4b[1]",
        "sdot v26.4s, v6.16b, v4.4b[1]", "sdot v27.4s, v7.16b, v4.4b[1]",
        "sdot v30.4s, v6.16b, v5.4b[1]", "sdot v31.4s, v7.16b, v5.4b[1]",
        "ldp q6, q7, [{wp}, #128]",
        "sdot v8.4s,  v6.16b, v0.4b[2]", "sdot v9.4s,  v7.16b, v0.4b[2]",
        "sdot v12.4s, v6.16b, v1.4b[2]", "sdot v13.4s, v7.16b, v1.4b[2]",
        "sdot v16.4s, v6.16b, v2.4b[2]", "sdot v17.4s, v7.16b, v2.4b[2]",
        "sdot v20.4s, v6.16b, v3.4b[2]", "sdot v21.4s, v7.16b, v3.4b[2]",
        "sdot v24.4s, v6.16b, v4.4b[2]", "sdot v25.4s, v7.16b, v4.4b[2]",
        "sdot v28.4s, v6.16b, v5.4b[2]", "sdot v29.4s, v7.16b, v5.4b[2]",
        "ldp q6, q7, [{wp}, #160]",
        "sdot v10.4s, v6.16b, v0.4b[2]", "sdot v11.4s, v7.16b, v0.4b[2]",
        "sdot v14.4s, v6.16b, v1.4b[2]", "sdot v15.4s, v7.16b, v1.4b[2]",
        "sdot v18.4s, v6.16b, v2.4b[2]", "sdot v19.4s, v7.16b, v2.4b[2]",
        "sdot v22.4s, v6.16b, v3.4b[2]", "sdot v23.4s, v7.16b, v3.4b[2]",
        "sdot v26.4s, v6.16b, v4.4b[2]", "sdot v27.4s, v7.16b, v4.4b[2]",
        "sdot v30.4s, v6.16b, v5.4b[2]", "sdot v31.4s, v7.16b, v5.4b[2]",
        "ldp q6, q7, [{wp}, #192]",
        "sdot v8.4s,  v6.16b, v0.4b[3]", "sdot v9.4s,  v7.16b, v0.4b[3]",
        "sdot v12.4s, v6.16b, v1.4b[3]", "sdot v13.4s, v7.16b, v1.4b[3]",
        "sdot v16.4s, v6.16b, v2.4b[3]", "sdot v17.4s, v7.16b, v2.4b[3]",
        "sdot v20.4s, v6.16b, v3.4b[3]", "sdot v21.4s, v7.16b, v3.4b[3]",
        "sdot v24.4s, v6.16b, v4.4b[3]", "sdot v25.4s, v7.16b, v4.4b[3]",
        "sdot v28.4s, v6.16b, v5.4b[3]", "sdot v29.4s, v7.16b, v5.4b[3]",
        "ldp q6, q7, [{wp}, #224]",
        "add {wp}, {wp}, #256",
        "sdot v10.4s, v6.16b, v0.4b[3]", "sdot v11.4s, v7.16b, v0.4b[3]",
        "sdot v14.4s, v6.16b, v1.4b[3]", "sdot v15.4s, v7.16b, v1.4b[3]",
        "sdot v18.4s, v6.16b, v2.4b[3]", "sdot v19.4s, v7.16b, v2.4b[3]",
        "sdot v22.4s, v6.16b, v3.4b[3]", "sdot v23.4s, v7.16b, v3.4b[3]",
        "sdot v26.4s, v6.16b, v4.4b[3]", "sdot v27.4s, v7.16b, v4.4b[3]",
        "sdot v30.4s, v6.16b, v5.4b[3]", "sdot v31.4s, v7.16b, v5.4b[3]",
        "subs {cnt}, {cnt}, #1",
        "b.ne 2b",
        // Fused NEON epilogue: cs at +384, sx at +448, f[0..6] at 0..384
        "ldp q0, q1, [{op}, #384]", "ldp q2, q3, [{op}, #416]",
        "shl v0.4s, v0.4s, #6", "shl v1.4s, v1.4s, #6", "shl v2.4s, v2.4s, #6", "shl v3.4s, v3.4s, #6",
        "ldp q4, q5, [{op}, #448]",
        // row 0
        "sub v8.4s, v8.4s, v0.4s",   "sub v9.4s, v9.4s, v1.4s",   "sub v10.4s, v10.4s, v2.4s", "sub v11.4s, v11.4s, v3.4s",
        "scvtf v8.4s, v8.4s",        "scvtf v9.4s, v9.4s",        "scvtf v10.4s, v10.4s",      "scvtf v11.4s, v11.4s",
        "ldp q6, q7, [{op}]",        "fmla v6.4s, v8.4s, v4.s[0]",  "fmla v7.4s, v9.4s, v4.s[0]",  "stp q6, q7, [{op}]",
        "ldp q6, q7, [{op}, #32]",   "fmla v6.4s, v10.4s, v4.s[0]", "fmla v7.4s, v11.4s, v4.s[0]", "stp q6, q7, [{op}, #32]",
        // row 1
        "sub v12.4s, v12.4s, v0.4s", "sub v13.4s, v13.4s, v1.4s", "sub v14.4s, v14.4s, v2.4s", "sub v15.4s, v15.4s, v3.4s",
        "scvtf v12.4s, v12.4s",      "scvtf v13.4s, v13.4s",      "scvtf v14.4s, v14.4s",      "scvtf v15.4s, v15.4s",
        "ldp q6, q7, [{op}, #64]",   "fmla v6.4s, v12.4s, v4.s[1]", "fmla v7.4s, v13.4s, v4.s[1]", "stp q6, q7, [{op}, #64]",
        "ldp q6, q7, [{op}, #96]",   "fmla v6.4s, v14.4s, v4.s[1]", "fmla v7.4s, v15.4s, v4.s[1]", "stp q6, q7, [{op}, #96]",
        // row 2
        "sub v16.4s, v16.4s, v0.4s", "sub v17.4s, v17.4s, v1.4s", "sub v18.4s, v18.4s, v2.4s", "sub v19.4s, v19.4s, v3.4s",
        "scvtf v16.4s, v16.4s",      "scvtf v17.4s, v17.4s",      "scvtf v18.4s, v18.4s",      "scvtf v19.4s, v19.4s",
        "ldp q6, q7, [{op}, #128]",  "fmla v6.4s, v16.4s, v4.s[2]", "fmla v7.4s, v17.4s, v4.s[2]", "stp q6, q7, [{op}, #128]",
        "ldp q6, q7, [{op}, #160]",  "fmla v6.4s, v18.4s, v4.s[2]", "fmla v7.4s, v19.4s, v4.s[2]", "stp q6, q7, [{op}, #160]",
        // row 3
        "sub v20.4s, v20.4s, v0.4s", "sub v21.4s, v21.4s, v1.4s", "sub v22.4s, v22.4s, v2.4s", "sub v23.4s, v23.4s, v3.4s",
        "scvtf v20.4s, v20.4s",      "scvtf v21.4s, v21.4s",      "scvtf v22.4s, v22.4s",      "scvtf v23.4s, v23.4s",
        "ldp q6, q7, [{op}, #192]",  "fmla v6.4s, v20.4s, v4.s[3]", "fmla v7.4s, v21.4s, v4.s[3]", "stp q6, q7, [{op}, #192]",
        "ldp q6, q7, [{op}, #224]",  "fmla v6.4s, v22.4s, v4.s[3]", "fmla v7.4s, v23.4s, v4.s[3]", "stp q6, q7, [{op}, #224]",
        // row 4
        "sub v24.4s, v24.4s, v0.4s", "sub v25.4s, v25.4s, v1.4s", "sub v26.4s, v26.4s, v2.4s", "sub v27.4s, v27.4s, v3.4s",
        "scvtf v24.4s, v24.4s",      "scvtf v25.4s, v25.4s",      "scvtf v26.4s, v26.4s",      "scvtf v27.4s, v27.4s",
        "ldp q6, q7, [{op}, #256]",  "fmla v6.4s, v24.4s, v5.s[0]", "fmla v7.4s, v25.4s, v5.s[0]", "stp q6, q7, [{op}, #256]",
        "ldp q6, q7, [{op}, #288]",  "fmla v6.4s, v26.4s, v5.s[0]", "fmla v7.4s, v27.4s, v5.s[0]", "stp q6, q7, [{op}, #288]",
        // row 5
        "sub v28.4s, v28.4s, v0.4s", "sub v29.4s, v29.4s, v1.4s", "sub v30.4s, v30.4s, v2.4s", "sub v31.4s, v31.4s, v3.4s",
        "scvtf v28.4s, v28.4s",      "scvtf v29.4s, v29.4s",      "scvtf v30.4s, v30.4s",      "scvtf v31.4s, v31.4s",
        "ldp q6, q7, [{op}, #320]",  "fmla v6.4s, v28.4s, v5.s[1]", "fmla v7.4s, v29.4s, v5.s[1]", "stp q6, q7, [{op}, #320]",
        "ldp q6, q7, [{op}, #352]",  "fmla v6.4s, v30.4s, v5.s[1]", "fmla v7.4s, v31.4s, v5.s[1]", "stp q6, q7, [{op}, #352]",
        x0 = inout(reg) x0 => _, x1 = inout(reg) x1 => _, x2 = inout(reg) x2 => _,
        x3 = inout(reg) x3 => _, x4 = inout(reg) x4 => _, x5 = inout(reg) x5 => _,
        wp = inout(reg) w => _, cnt = inout(reg) nq4 => _, op = in(reg) acc,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
        out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
        out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _,
        out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
        out("v30") _, out("v31") _,
        options(nostack),
    );
}

/// Fused 4-quad lane-indexed AArch64 NEON `Q_u8 @ K_i8^T` (`6 x 16`): stores dequantized floats straight to `s_blk`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn aarch64_sdot_qk_r6(xq: *const u8, xs: usize, nq: usize, w: *const i8, ctx: *const NeonQk6) {
    debug_assert_eq!(nq % 4, 0);
    let nq4 = nq / 4;
    let x0 = xq;
    let x1 = xq.add(xs);
    let x2 = xq.add(2 * xs);
    let x3 = xq.add(3 * xs);
    let x4 = xq.add(4 * xs);
    let x5 = xq.add(5 * xs);
    core::arch::asm!(
        "movi v8.4s, #0",  "movi v9.4s, #0",  "movi v10.4s, #0", "movi v11.4s, #0",
        "movi v12.4s, #0", "movi v13.4s, #0", "movi v14.4s, #0", "movi v15.4s, #0",
        "movi v16.4s, #0", "movi v17.4s, #0", "movi v18.4s, #0", "movi v19.4s, #0",
        "movi v20.4s, #0", "movi v21.4s, #0", "movi v22.4s, #0", "movi v23.4s, #0",
        "movi v24.4s, #0", "movi v25.4s, #0", "movi v26.4s, #0", "movi v27.4s, #0",
        "movi v28.4s, #0", "movi v29.4s, #0", "movi v30.4s, #0", "movi v31.4s, #0",
        "2:",
        "ldr q0, [{x0}], #16", "ldr q1, [{x1}], #16", "ldr q2, [{x2}], #16",
        "ldr q3, [{x3}], #16", "ldr q4, [{x4}], #16", "ldr q5, [{x5}], #16",
        "ldp q6, q7, [{wp}]",
        "sdot v8.4s,  v6.16b, v0.4b[0]", "sdot v9.4s,  v7.16b, v0.4b[0]",
        "sdot v12.4s, v6.16b, v1.4b[0]", "sdot v13.4s, v7.16b, v1.4b[0]",
        "sdot v16.4s, v6.16b, v2.4b[0]", "sdot v17.4s, v7.16b, v2.4b[0]",
        "sdot v20.4s, v6.16b, v3.4b[0]", "sdot v21.4s, v7.16b, v3.4b[0]",
        "sdot v24.4s, v6.16b, v4.4b[0]", "sdot v25.4s, v7.16b, v4.4b[0]",
        "sdot v28.4s, v6.16b, v5.4b[0]", "sdot v29.4s, v7.16b, v5.4b[0]",
        "ldp q6, q7, [{wp}, #32]",
        "sdot v10.4s, v6.16b, v0.4b[0]", "sdot v11.4s, v7.16b, v0.4b[0]",
        "sdot v14.4s, v6.16b, v1.4b[0]", "sdot v15.4s, v7.16b, v1.4b[0]",
        "sdot v18.4s, v6.16b, v2.4b[0]", "sdot v19.4s, v7.16b, v2.4b[0]",
        "sdot v22.4s, v6.16b, v3.4b[0]", "sdot v23.4s, v7.16b, v3.4b[0]",
        "sdot v26.4s, v6.16b, v4.4b[0]", "sdot v27.4s, v7.16b, v4.4b[0]",
        "sdot v30.4s, v6.16b, v5.4b[0]", "sdot v31.4s, v7.16b, v5.4b[0]",
        "ldp q6, q7, [{wp}, #64]",
        "sdot v8.4s,  v6.16b, v0.4b[1]", "sdot v9.4s,  v7.16b, v0.4b[1]",
        "sdot v12.4s, v6.16b, v1.4b[1]", "sdot v13.4s, v7.16b, v1.4b[1]",
        "sdot v16.4s, v6.16b, v2.4b[1]", "sdot v17.4s, v7.16b, v2.4b[1]",
        "sdot v20.4s, v6.16b, v3.4b[1]", "sdot v21.4s, v7.16b, v3.4b[1]",
        "sdot v24.4s, v6.16b, v4.4b[1]", "sdot v25.4s, v7.16b, v4.4b[1]",
        "sdot v28.4s, v6.16b, v5.4b[1]", "sdot v29.4s, v7.16b, v5.4b[1]",
        "ldp q6, q7, [{wp}, #96]",
        "sdot v10.4s, v6.16b, v0.4b[1]", "sdot v11.4s, v7.16b, v0.4b[1]",
        "sdot v14.4s, v6.16b, v1.4b[1]", "sdot v15.4s, v7.16b, v1.4b[1]",
        "sdot v18.4s, v6.16b, v2.4b[1]", "sdot v19.4s, v7.16b, v2.4b[1]",
        "sdot v22.4s, v6.16b, v3.4b[1]", "sdot v23.4s, v7.16b, v3.4b[1]",
        "sdot v26.4s, v6.16b, v4.4b[1]", "sdot v27.4s, v7.16b, v4.4b[1]",
        "sdot v30.4s, v6.16b, v5.4b[1]", "sdot v31.4s, v7.16b, v5.4b[1]",
        "ldp q6, q7, [{wp}, #128]",
        "sdot v8.4s,  v6.16b, v0.4b[2]", "sdot v9.4s,  v7.16b, v0.4b[2]",
        "sdot v12.4s, v6.16b, v1.4b[2]", "sdot v13.4s, v7.16b, v1.4b[2]",
        "sdot v16.4s, v6.16b, v2.4b[2]", "sdot v17.4s, v7.16b, v2.4b[2]",
        "sdot v20.4s, v6.16b, v3.4b[2]", "sdot v21.4s, v7.16b, v3.4b[2]",
        "sdot v24.4s, v6.16b, v4.4b[2]", "sdot v25.4s, v7.16b, v4.4b[2]",
        "sdot v28.4s, v6.16b, v5.4b[2]", "sdot v29.4s, v7.16b, v5.4b[2]",
        "ldp q6, q7, [{wp}, #160]",
        "sdot v10.4s, v6.16b, v0.4b[2]", "sdot v11.4s, v7.16b, v0.4b[2]",
        "sdot v14.4s, v6.16b, v1.4b[2]", "sdot v15.4s, v7.16b, v1.4b[2]",
        "sdot v18.4s, v6.16b, v2.4b[2]", "sdot v19.4s, v7.16b, v2.4b[2]",
        "sdot v22.4s, v6.16b, v3.4b[2]", "sdot v23.4s, v7.16b, v3.4b[2]",
        "sdot v26.4s, v6.16b, v4.4b[2]", "sdot v27.4s, v7.16b, v4.4b[2]",
        "sdot v30.4s, v6.16b, v5.4b[2]", "sdot v31.4s, v7.16b, v5.4b[2]",
        "ldp q6, q7, [{wp}, #192]",
        "sdot v8.4s,  v6.16b, v0.4b[3]", "sdot v9.4s,  v7.16b, v0.4b[3]",
        "sdot v12.4s, v6.16b, v1.4b[3]", "sdot v13.4s, v7.16b, v1.4b[3]",
        "sdot v16.4s, v6.16b, v2.4b[3]", "sdot v17.4s, v7.16b, v2.4b[3]",
        "sdot v20.4s, v6.16b, v3.4b[3]", "sdot v21.4s, v7.16b, v3.4b[3]",
        "sdot v24.4s, v6.16b, v4.4b[3]", "sdot v25.4s, v7.16b, v4.4b[3]",
        "sdot v28.4s, v6.16b, v5.4b[3]", "sdot v29.4s, v7.16b, v5.4b[3]",
        "ldp q6, q7, [{wp}, #224]",
        "add {wp}, {wp}, #256",
        "sdot v10.4s, v6.16b, v0.4b[3]", "sdot v11.4s, v7.16b, v0.4b[3]",
        "sdot v14.4s, v6.16b, v1.4b[3]", "sdot v15.4s, v7.16b, v1.4b[3]",
        "sdot v18.4s, v6.16b, v2.4b[3]", "sdot v19.4s, v7.16b, v2.4b[3]",
        "sdot v22.4s, v6.16b, v3.4b[3]", "sdot v23.4s, v7.16b, v3.4b[3]",
        "sdot v26.4s, v6.16b, v4.4b[3]", "sdot v27.4s, v7.16b, v4.4b[3]",
        "sdot v30.4s, v6.16b, v5.4b[3]", "sdot v31.4s, v7.16b, v5.4b[3]",
        "subs {cnt}, {cnt}, #1",
        "b.ne 2b",
        // Epilogue: cs at 0, sk at 64, sq at 128, s_dst/s_stride at 160
        "ldp {x0}, {x1}, [{op}, #160]",
        "ldp q0, q1, [{op}]", "ldp q2, q3, [{op}, #32]",
        "shl v0.4s, v0.4s, #6", "shl v1.4s, v1.4s, #6", "shl v2.4s, v2.4s, #6", "shl v3.4s, v3.4s, #6",
        "ldp q4, q5, [{op}, #128]",
        "ldp q6, q7, [{op}, #64]",
        // cols 0..7 for rows 0..5
        "sub v8.4s,  v8.4s,  v0.4s", "sub v9.4s,  v9.4s,  v1.4s", "scvtf v8.4s,  v8.4s",  "scvtf v9.4s,  v9.4s",  "fmul v8.4s,  v8.4s,  v6.4s", "fmul v9.4s,  v9.4s,  v7.4s", "fmul v8.4s,  v8.4s,  v4.s[0]", "fmul v9.4s,  v9.4s,  v4.s[0]",
        "sub v12.4s, v12.4s, v0.4s", "sub v13.4s, v13.4s, v1.4s", "scvtf v12.4s, v12.4s", "scvtf v13.4s, v13.4s", "fmul v12.4s, v12.4s, v6.4s", "fmul v13.4s, v13.4s, v7.4s", "fmul v12.4s, v12.4s, v4.s[1]", "fmul v13.4s, v13.4s, v4.s[1]",
        "sub v16.4s, v16.4s, v0.4s", "sub v17.4s, v17.4s, v1.4s", "scvtf v16.4s, v16.4s", "scvtf v17.4s, v17.4s", "fmul v16.4s, v16.4s, v6.4s", "fmul v17.4s, v17.4s, v7.4s", "fmul v16.4s, v16.4s, v4.s[2]", "fmul v17.4s, v17.4s, v4.s[2]",
        "sub v20.4s, v20.4s, v0.4s", "sub v21.4s, v21.4s, v1.4s", "scvtf v20.4s, v20.4s", "scvtf v21.4s, v21.4s", "fmul v20.4s, v20.4s, v6.4s", "fmul v21.4s, v21.4s, v7.4s", "fmul v20.4s, v20.4s, v4.s[3]", "fmul v21.4s, v21.4s, v4.s[3]",
        "sub v24.4s, v24.4s, v0.4s", "sub v25.4s, v25.4s, v1.4s", "scvtf v24.4s, v24.4s", "scvtf v25.4s, v25.4s", "fmul v24.4s, v24.4s, v6.4s", "fmul v25.4s, v25.4s, v7.4s", "fmul v24.4s, v24.4s, v5.s[0]", "fmul v25.4s, v25.4s, v5.s[0]",
        "sub v28.4s, v28.4s, v0.4s", "sub v29.4s, v29.4s, v1.4s", "scvtf v28.4s, v28.4s", "scvtf v29.4s, v29.4s", "fmul v28.4s, v28.4s, v6.4s", "fmul v29.4s, v29.4s, v7.4s", "fmul v28.4s, v28.4s, v5.s[1]", "fmul v29.4s, v29.4s, v5.s[1]",
        "ldp q6, q7, [{op}, #96]",
        // cols 8..15 for rows 0..5 + direct stp to s_blk
        "sub v10.4s, v10.4s, v2.4s", "sub v11.4s, v11.4s, v3.4s", "scvtf v10.4s, v10.4s", "scvtf v11.4s, v11.4s", "fmul v10.4s, v10.4s, v6.4s", "fmul v11.4s, v11.4s, v7.4s", "fmul v10.4s, v10.4s, v4.s[0]", "fmul v11.4s, v11.4s, v4.s[0]",
        "stp q8,  q9,  [{x0}]", "stp q10, q11, [{x0}, #32]", "add {x0}, {x0}, {x1}",
        "sub v14.4s, v14.4s, v2.4s", "sub v15.4s, v15.4s, v3.4s", "scvtf v14.4s, v14.4s", "scvtf v15.4s, v15.4s", "fmul v14.4s, v14.4s, v6.4s", "fmul v15.4s, v15.4s, v7.4s", "fmul v14.4s, v14.4s, v4.s[1]", "fmul v15.4s, v15.4s, v4.s[1]",
        "stp q12, q13, [{x0}]", "stp q14, q15, [{x0}, #32]", "add {x0}, {x0}, {x1}",
        "sub v18.4s, v18.4s, v2.4s", "sub v19.4s, v19.4s, v3.4s", "scvtf v18.4s, v18.4s", "scvtf v19.4s, v19.4s", "fmul v18.4s, v18.4s, v6.4s", "fmul v19.4s, v19.4s, v7.4s", "fmul v18.4s, v18.4s, v4.s[2]", "fmul v19.4s, v19.4s, v4.s[2]",
        "stp q16, q17, [{x0}]", "stp q18, q19, [{x0}, #32]", "add {x0}, {x0}, {x1}",
        "sub v22.4s, v22.4s, v2.4s", "sub v23.4s, v23.4s, v3.4s", "scvtf v22.4s, v22.4s", "scvtf v23.4s, v23.4s", "fmul v22.4s, v22.4s, v6.4s", "fmul v23.4s, v23.4s, v7.4s", "fmul v22.4s, v22.4s, v4.s[3]", "fmul v23.4s, v23.4s, v4.s[3]",
        "stp q20, q21, [{x0}]", "stp q22, q23, [{x0}, #32]", "add {x0}, {x0}, {x1}",
        "sub v26.4s, v26.4s, v2.4s", "sub v27.4s, v27.4s, v3.4s", "scvtf v26.4s, v26.4s", "scvtf v27.4s, v27.4s", "fmul v26.4s, v26.4s, v6.4s", "fmul v27.4s, v27.4s, v7.4s", "fmul v26.4s, v26.4s, v5.s[0]", "fmul v27.4s, v27.4s, v5.s[0]",
        "stp q24, q25, [{x0}]", "stp q26, q27, [{x0}, #32]", "add {x0}, {x0}, {x1}",
        "sub v30.4s, v30.4s, v2.4s", "sub v31.4s, v31.4s, v3.4s", "scvtf v30.4s, v30.4s", "scvtf v31.4s, v31.4s", "fmul v30.4s, v30.4s, v6.4s", "fmul v31.4s, v31.4s, v7.4s", "fmul v30.4s, v30.4s, v5.s[1]", "fmul v31.4s, v31.4s, v5.s[1]",
        "stp q28, q29, [{x0}]", "stp q30, q31, [{x0}, #32]",
        x0 = inout(reg) x0 => _, x1 = inout(reg) x1 => _, x2 = inout(reg) x2 => _,
        x3 = inout(reg) x3 => _, x4 = inout(reg) x4 => _, x5 = inout(reg) x5 => _,
        wp = inout(reg) w => _, cnt = inout(reg) nq4 => _, op = in(reg) ctx,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
        out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
        out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _,
        out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
        out("v30") _, out("v31") _,
        options(nostack),
    );
}

/// Fused 4-quad lane-indexed AArch64 NEON `P_u8 @ V_i8` (`6 x 16`, `Z = 0`): stores dequantized floats straight to `att`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn aarch64_sdot_pv_r6(pq: *const u8, ps: usize, nq: usize, w: *const i8, ctx: *const NeonPv6) {
    debug_assert_eq!(nq % 4, 0);
    let nq4 = nq / 4;
    let x0 = pq;
    let x1 = pq.add(ps);
    let x2 = pq.add(2 * ps);
    let x3 = pq.add(3 * ps);
    let x4 = pq.add(4 * ps);
    let x5 = pq.add(5 * ps);
    core::arch::asm!(
        "movi v8.4s, #0",  "movi v9.4s, #0",  "movi v10.4s, #0", "movi v11.4s, #0",
        "movi v12.4s, #0", "movi v13.4s, #0", "movi v14.4s, #0", "movi v15.4s, #0",
        "movi v16.4s, #0", "movi v17.4s, #0", "movi v18.4s, #0", "movi v19.4s, #0",
        "movi v20.4s, #0", "movi v21.4s, #0", "movi v22.4s, #0", "movi v23.4s, #0",
        "movi v24.4s, #0", "movi v25.4s, #0", "movi v26.4s, #0", "movi v27.4s, #0",
        "movi v28.4s, #0", "movi v29.4s, #0", "movi v30.4s, #0", "movi v31.4s, #0",
        "2:",
        "ldr q0, [{x0}], #16", "ldr q1, [{x1}], #16", "ldr q2, [{x2}], #16",
        "ldr q3, [{x3}], #16", "ldr q4, [{x4}], #16", "ldr q5, [{x5}], #16",
        "ldp q6, q7, [{wp}]",
        "sdot v8.4s,  v6.16b, v0.4b[0]", "sdot v9.4s,  v7.16b, v0.4b[0]",
        "sdot v12.4s, v6.16b, v1.4b[0]", "sdot v13.4s, v7.16b, v1.4b[0]",
        "sdot v16.4s, v6.16b, v2.4b[0]", "sdot v17.4s, v7.16b, v2.4b[0]",
        "sdot v20.4s, v6.16b, v3.4b[0]", "sdot v21.4s, v7.16b, v3.4b[0]",
        "sdot v24.4s, v6.16b, v4.4b[0]", "sdot v25.4s, v7.16b, v4.4b[0]",
        "sdot v28.4s, v6.16b, v5.4b[0]", "sdot v29.4s, v7.16b, v5.4b[0]",
        "ldp q6, q7, [{wp}, #32]",
        "sdot v10.4s, v6.16b, v0.4b[0]", "sdot v11.4s, v7.16b, v0.4b[0]",
        "sdot v14.4s, v6.16b, v1.4b[0]", "sdot v15.4s, v7.16b, v1.4b[0]",
        "sdot v18.4s, v6.16b, v2.4b[0]", "sdot v19.4s, v7.16b, v2.4b[0]",
        "sdot v22.4s, v6.16b, v3.4b[0]", "sdot v23.4s, v7.16b, v3.4b[0]",
        "sdot v26.4s, v6.16b, v4.4b[0]", "sdot v27.4s, v7.16b, v4.4b[0]",
        "sdot v30.4s, v6.16b, v5.4b[0]", "sdot v31.4s, v7.16b, v5.4b[0]",
        "ldp q6, q7, [{wp}, #64]",
        "sdot v8.4s,  v6.16b, v0.4b[1]", "sdot v9.4s,  v7.16b, v0.4b[1]",
        "sdot v12.4s, v6.16b, v1.4b[1]", "sdot v13.4s, v7.16b, v1.4b[1]",
        "sdot v16.4s, v6.16b, v2.4b[1]", "sdot v17.4s, v7.16b, v2.4b[1]",
        "sdot v20.4s, v6.16b, v3.4b[1]", "sdot v21.4s, v7.16b, v3.4b[1]",
        "sdot v24.4s, v6.16b, v4.4b[1]", "sdot v25.4s, v7.16b, v4.4b[1]",
        "sdot v28.4s, v6.16b, v5.4b[1]", "sdot v29.4s, v7.16b, v5.4b[1]",
        "ldp q6, q7, [{wp}, #96]",
        "sdot v10.4s, v6.16b, v0.4b[1]", "sdot v11.4s, v7.16b, v0.4b[1]",
        "sdot v14.4s, v6.16b, v1.4b[1]", "sdot v15.4s, v7.16b, v1.4b[1]",
        "sdot v18.4s, v6.16b, v2.4b[1]", "sdot v19.4s, v7.16b, v2.4b[1]",
        "sdot v22.4s, v6.16b, v3.4b[1]", "sdot v23.4s, v7.16b, v3.4b[1]",
        "sdot v26.4s, v6.16b, v4.4b[1]", "sdot v27.4s, v7.16b, v4.4b[1]",
        "sdot v30.4s, v6.16b, v5.4b[1]", "sdot v31.4s, v7.16b, v5.4b[1]",
        "ldp q6, q7, [{wp}, #128]",
        "sdot v8.4s,  v6.16b, v0.4b[2]", "sdot v9.4s,  v7.16b, v0.4b[2]",
        "sdot v12.4s, v6.16b, v1.4b[2]", "sdot v13.4s, v7.16b, v1.4b[2]",
        "sdot v16.4s, v6.16b, v2.4b[2]", "sdot v17.4s, v7.16b, v2.4b[2]",
        "sdot v20.4s, v6.16b, v3.4b[2]", "sdot v21.4s, v7.16b, v3.4b[2]",
        "sdot v24.4s, v6.16b, v4.4b[2]", "sdot v25.4s, v7.16b, v4.4b[2]",
        "sdot v28.4s, v6.16b, v5.4b[2]", "sdot v29.4s, v7.16b, v5.4b[2]",
        "ldp q6, q7, [{wp}, #160]",
        "sdot v10.4s, v6.16b, v0.4b[2]", "sdot v11.4s, v7.16b, v0.4b[2]",
        "sdot v14.4s, v6.16b, v1.4b[2]", "sdot v15.4s, v7.16b, v1.4b[2]",
        "sdot v18.4s, v6.16b, v2.4b[2]", "sdot v19.4s, v7.16b, v2.4b[2]",
        "sdot v22.4s, v6.16b, v3.4b[2]", "sdot v23.4s, v7.16b, v3.4b[2]",
        "sdot v26.4s, v6.16b, v4.4b[2]", "sdot v27.4s, v7.16b, v4.4b[2]",
        "sdot v30.4s, v6.16b, v5.4b[2]", "sdot v31.4s, v7.16b, v5.4b[2]",
        "ldp q6, q7, [{wp}, #192]",
        "sdot v8.4s,  v6.16b, v0.4b[3]", "sdot v9.4s,  v7.16b, v0.4b[3]",
        "sdot v12.4s, v6.16b, v1.4b[3]", "sdot v13.4s, v7.16b, v1.4b[3]",
        "sdot v16.4s, v6.16b, v2.4b[3]", "sdot v17.4s, v7.16b, v2.4b[3]",
        "sdot v20.4s, v6.16b, v3.4b[3]", "sdot v21.4s, v7.16b, v3.4b[3]",
        "sdot v24.4s, v6.16b, v4.4b[3]", "sdot v25.4s, v7.16b, v4.4b[3]",
        "sdot v28.4s, v6.16b, v5.4b[3]", "sdot v29.4s, v7.16b, v5.4b[3]",
        "ldp q6, q7, [{wp}, #224]",
        "add {wp}, {wp}, #256",
        "sdot v10.4s, v6.16b, v0.4b[3]", "sdot v11.4s, v7.16b, v0.4b[3]",
        "sdot v14.4s, v6.16b, v1.4b[3]", "sdot v15.4s, v7.16b, v1.4b[3]",
        "sdot v18.4s, v6.16b, v2.4b[3]", "sdot v19.4s, v7.16b, v2.4b[3]",
        "sdot v22.4s, v6.16b, v3.4b[3]", "sdot v23.4s, v7.16b, v3.4b[3]",
        "sdot v26.4s, v6.16b, v4.4b[3]", "sdot v27.4s, v7.16b, v4.4b[3]",
        "sdot v30.4s, v6.16b, v5.4b[3]", "sdot v31.4s, v7.16b, v5.4b[3]",
        "subs {cnt}, {cnt}, #1",
        "b.ne 2b",
        // Epilogue (Z = 0): sv at 0..64, sp at 64..96, out_dst/out_stride at 96..112
        "ldp {x0}, {x1}, [{op}, #96]",
        "ldp q0, q1, [{op}]", "ldp q2, q3, [{op}, #32]",
        "ldp q4, q5, [{op}, #64]",
        // row 0
        "scvtf v8.4s,  v8.4s",  "scvtf v9.4s,  v9.4s",  "scvtf v10.4s, v10.4s", "scvtf v11.4s, v11.4s",
        "fmul  v8.4s,  v8.4s,  v0.4s", "fmul  v9.4s,  v9.4s,  v1.4s", "fmul  v10.4s, v10.4s, v2.4s", "fmul  v11.4s, v11.4s, v3.4s",
        "fmul  v8.4s,  v8.4s,  v4.s[0]", "fmul v9.4s,  v9.4s,  v4.s[0]", "fmul v10.4s, v10.4s, v4.s[0]", "fmul v11.4s, v11.4s, v4.s[0]",
        "stp q8,  q9,  [{x0}]", "stp q10, q11, [{x0}, #32]", "add {x0}, {x0}, {x1}",
        // row 1
        "scvtf v12.4s, v12.4s", "scvtf v13.4s, v13.4s", "scvtf v14.4s, v14.4s", "scvtf v15.4s, v15.4s",
        "fmul  v12.4s, v12.4s, v0.4s", "fmul  v13.4s, v13.4s, v1.4s", "fmul  v14.4s, v14.4s, v2.4s", "fmul  v15.4s, v15.4s, v3.4s",
        "fmul  v12.4s, v12.4s, v4.s[1]", "fmul v13.4s, v13.4s, v4.s[1]", "fmul v14.4s, v14.4s, v4.s[1]", "fmul v15.4s, v15.4s, v4.s[1]",
        "stp q12, q13, [{x0}]", "stp q14, q15, [{x0}, #32]", "add {x0}, {x0}, {x1}",
        // row 2
        "scvtf v16.4s, v16.4s", "scvtf v17.4s, v17.4s", "scvtf v18.4s, v18.4s", "scvtf v19.4s, v19.4s",
        "fmul  v16.4s, v16.4s, v0.4s", "fmul  v17.4s, v17.4s, v1.4s", "fmul  v18.4s, v18.4s, v2.4s", "fmul  v19.4s, v19.4s, v3.4s",
        "fmul  v16.4s, v16.4s, v4.s[2]", "fmul v17.4s, v17.4s, v4.s[2]", "fmul v18.4s, v18.4s, v4.s[2]", "fmul v19.4s, v19.4s, v4.s[2]",
        "stp q16, q17, [{x0}]", "stp q18, q19, [{x0}, #32]", "add {x0}, {x0}, {x1}",
        // row 3
        "scvtf v20.4s, v20.4s", "scvtf v21.4s, v21.4s", "scvtf v22.4s, v22.4s", "scvtf v23.4s, v23.4s",
        "fmul  v20.4s, v20.4s, v0.4s", "fmul  v21.4s, v21.4s, v1.4s", "fmul  v22.4s, v22.4s, v2.4s", "fmul  v23.4s, v23.4s, v3.4s",
        "fmul  v20.4s, v20.4s, v4.s[3]", "fmul v21.4s, v21.4s, v4.s[3]", "fmul v22.4s, v22.4s, v4.s[3]", "fmul v23.4s, v23.4s, v4.s[3]",
        "stp q20, q21, [{x0}]", "stp q22, q23, [{x0}, #32]", "add {x0}, {x0}, {x1}",
        // row 4
        "scvtf v24.4s, v24.4s", "scvtf v25.4s, v25.4s", "scvtf v26.4s, v26.4s", "scvtf v27.4s, v27.4s",
        "fmul  v24.4s, v24.4s, v0.4s", "fmul  v25.4s, v25.4s, v1.4s", "fmul  v26.4s, v26.4s, v2.4s", "fmul  v27.4s, v27.4s, v3.4s",
        "fmul  v24.4s, v24.4s, v5.s[0]", "fmul v25.4s, v25.4s, v5.s[0]", "fmul v26.4s, v26.4s, v5.s[0]", "fmul v27.4s, v27.4s, v5.s[0]",
        "stp q24, q25, [{x0}]", "stp q26, q27, [{x0}, #32]", "add {x0}, {x0}, {x1}",
        // row 5
        "scvtf v28.4s, v28.4s", "scvtf v29.4s, v29.4s", "scvtf v30.4s, v30.4s", "scvtf v31.4s, v31.4s",
        "fmul  v28.4s, v28.4s, v0.4s", "fmul  v29.4s, v29.4s, v1.4s", "fmul  v30.4s, v30.4s, v2.4s", "fmul  v31.4s, v31.4s, v3.4s",
        "fmul  v28.4s, v28.4s, v5.s[1]", "fmul v29.4s, v29.4s, v5.s[1]", "fmul v30.4s, v30.4s, v5.s[1]", "fmul v31.4s, v31.4s, v5.s[1]",
        "stp q28, q29, [{x0}]", "stp q30, q31, [{x0}, #32]",
        x0 = inout(reg) x0 => _, x1 = inout(reg) x1 => _, x2 = inout(reg) x2 => _,
        x3 = inout(reg) x3 => _, x4 = inout(reg) x4 => _, x5 = inout(reg) x5 => _,
        wp = inout(reg) w => _, cnt = inout(reg) nq4 => _, op = in(reg) ctx,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
        out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
        out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _,
        out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
        out("v30") _, out("v31") _,
        options(nostack),
    );
}

/// High-throughput 4-quad lane-indexed AArch64 NEON `sdot` kernel (`6 x 16`, 32/32 NEON regs used, 0 spills,
/// 96 `sdot` per 6 `x` loads + 8 `w` `ldp`s = 1,536 INT8 MACs/iteration!).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn aarch64_sdot_r6_4q(xq: *const u8, xs: usize, nq: usize, w: *const i8, out: *mut [i32; NR]) {
    let nq4 = nq / 4;
    let rem = nq % 4;
    let mut x0 = xq;
    let mut x1 = xq.add(xs);
    let mut x2 = xq.add(2 * xs);
    let mut x3 = xq.add(3 * xs);
    let mut x4 = xq.add(4 * xs);
    let mut x5 = xq.add(5 * xs);
    let mut wp = w;
    if nq4 > 0 {
        core::arch::asm!(
            "movi v8.4s, #0",  "movi v9.4s, #0",  "movi v10.4s, #0", "movi v11.4s, #0",
            "movi v12.4s, #0", "movi v13.4s, #0", "movi v14.4s, #0", "movi v15.4s, #0",
            "movi v16.4s, #0", "movi v17.4s, #0", "movi v18.4s, #0", "movi v19.4s, #0",
            "movi v20.4s, #0", "movi v21.4s, #0", "movi v22.4s, #0", "movi v23.4s, #0",
            "movi v24.4s, #0", "movi v25.4s, #0", "movi v26.4s, #0", "movi v27.4s, #0",
            "movi v28.4s, #0", "movi v29.4s, #0", "movi v30.4s, #0", "movi v31.4s, #0",
            "2:",
            "ldr q0, [{x0}], #16",
            "ldr q1, [{x1}], #16",
            "ldr q2, [{x2}], #16",
            "ldr q3, [{x3}], #16",
            "ldr q4, [{x4}], #16",
            "ldr q5, [{x5}], #16",
            // lane 0
            "ldp q6, q7, [{wp}]",
            "sdot v8.4s,  v6.16b, v0.4b[0]", "sdot v9.4s,  v7.16b, v0.4b[0]",
            "sdot v12.4s, v6.16b, v1.4b[0]", "sdot v13.4s, v7.16b, v1.4b[0]",
            "sdot v16.4s, v6.16b, v2.4b[0]", "sdot v17.4s, v7.16b, v2.4b[0]",
            "sdot v20.4s, v6.16b, v3.4b[0]", "sdot v21.4s, v7.16b, v3.4b[0]",
            "sdot v24.4s, v6.16b, v4.4b[0]", "sdot v25.4s, v7.16b, v4.4b[0]",
            "sdot v28.4s, v6.16b, v5.4b[0]", "sdot v29.4s, v7.16b, v5.4b[0]",
            "ldp q6, q7, [{wp}, #32]",
            "sdot v10.4s, v6.16b, v0.4b[0]", "sdot v11.4s, v7.16b, v0.4b[0]",
            "sdot v14.4s, v6.16b, v1.4b[0]", "sdot v15.4s, v7.16b, v1.4b[0]",
            "sdot v18.4s, v6.16b, v2.4b[0]", "sdot v19.4s, v7.16b, v2.4b[0]",
            "sdot v22.4s, v6.16b, v3.4b[0]", "sdot v23.4s, v7.16b, v3.4b[0]",
            "sdot v26.4s, v6.16b, v4.4b[0]", "sdot v27.4s, v7.16b, v4.4b[0]",
            "sdot v30.4s, v6.16b, v5.4b[0]", "sdot v31.4s, v7.16b, v5.4b[0]",
            // lane 1
            "ldp q6, q7, [{wp}, #64]",
            "sdot v8.4s,  v6.16b, v0.4b[1]", "sdot v9.4s,  v7.16b, v0.4b[1]",
            "sdot v12.4s, v6.16b, v1.4b[1]", "sdot v13.4s, v7.16b, v1.4b[1]",
            "sdot v16.4s, v6.16b, v2.4b[1]", "sdot v17.4s, v7.16b, v2.4b[1]",
            "sdot v20.4s, v6.16b, v3.4b[1]", "sdot v21.4s, v7.16b, v3.4b[1]",
            "sdot v24.4s, v6.16b, v4.4b[1]", "sdot v25.4s, v7.16b, v4.4b[1]",
            "sdot v28.4s, v6.16b, v5.4b[1]", "sdot v29.4s, v7.16b, v5.4b[1]",
            "ldp q6, q7, [{wp}, #96]",
            "sdot v10.4s, v6.16b, v0.4b[1]", "sdot v11.4s, v7.16b, v0.4b[1]",
            "sdot v14.4s, v6.16b, v1.4b[1]", "sdot v15.4s, v7.16b, v1.4b[1]",
            "sdot v18.4s, v6.16b, v2.4b[1]", "sdot v19.4s, v7.16b, v2.4b[1]",
            "sdot v22.4s, v6.16b, v3.4b[1]", "sdot v23.4s, v7.16b, v3.4b[1]",
            "sdot v26.4s, v6.16b, v4.4b[1]", "sdot v27.4s, v7.16b, v4.4b[1]",
            "sdot v30.4s, v6.16b, v5.4b[1]", "sdot v31.4s, v7.16b, v5.4b[1]",
            // lane 2
            "ldp q6, q7, [{wp}, #128]",
            "sdot v8.4s,  v6.16b, v0.4b[2]", "sdot v9.4s,  v7.16b, v0.4b[2]",
            "sdot v12.4s, v6.16b, v1.4b[2]", "sdot v13.4s, v7.16b, v1.4b[2]",
            "sdot v16.4s, v6.16b, v2.4b[2]", "sdot v17.4s, v7.16b, v2.4b[2]",
            "sdot v20.4s, v6.16b, v3.4b[2]", "sdot v21.4s, v7.16b, v3.4b[2]",
            "sdot v24.4s, v6.16b, v4.4b[2]", "sdot v25.4s, v7.16b, v4.4b[2]",
            "sdot v28.4s, v6.16b, v5.4b[2]", "sdot v29.4s, v7.16b, v5.4b[2]",
            "ldp q6, q7, [{wp}, #160]",
            "sdot v10.4s, v6.16b, v0.4b[2]", "sdot v11.4s, v7.16b, v0.4b[2]",
            "sdot v14.4s, v6.16b, v1.4b[2]", "sdot v15.4s, v7.16b, v1.4b[2]",
            "sdot v18.4s, v6.16b, v2.4b[2]", "sdot v19.4s, v7.16b, v2.4b[2]",
            "sdot v22.4s, v6.16b, v3.4b[2]", "sdot v23.4s, v7.16b, v3.4b[2]",
            "sdot v26.4s, v6.16b, v4.4b[2]", "sdot v27.4s, v7.16b, v4.4b[2]",
            "sdot v30.4s, v6.16b, v5.4b[2]", "sdot v31.4s, v7.16b, v5.4b[2]",
            // lane 3
            "ldp q6, q7, [{wp}, #192]",
            "sdot v8.4s,  v6.16b, v0.4b[3]", "sdot v9.4s,  v7.16b, v0.4b[3]",
            "sdot v12.4s, v6.16b, v1.4b[3]", "sdot v13.4s, v7.16b, v1.4b[3]",
            "sdot v16.4s, v6.16b, v2.4b[3]", "sdot v17.4s, v7.16b, v2.4b[3]",
            "sdot v20.4s, v6.16b, v3.4b[3]", "sdot v21.4s, v7.16b, v3.4b[3]",
            "sdot v24.4s, v6.16b, v4.4b[3]", "sdot v25.4s, v7.16b, v4.4b[3]",
            "sdot v28.4s, v6.16b, v5.4b[3]", "sdot v29.4s, v7.16b, v5.4b[3]",
            "ldp q6, q7, [{wp}, #224]",
            "add {wp}, {wp}, #256",
            "sdot v10.4s, v6.16b, v0.4b[3]", "sdot v11.4s, v7.16b, v0.4b[3]",
            "sdot v14.4s, v6.16b, v1.4b[3]", "sdot v15.4s, v7.16b, v1.4b[3]",
            "sdot v18.4s, v6.16b, v2.4b[3]", "sdot v19.4s, v7.16b, v2.4b[3]",
            "sdot v22.4s, v6.16b, v3.4b[3]", "sdot v23.4s, v7.16b, v3.4b[3]",
            "sdot v26.4s, v6.16b, v4.4b[3]", "sdot v27.4s, v7.16b, v4.4b[3]",
            "sdot v30.4s, v6.16b, v5.4b[3]", "sdot v31.4s, v7.16b, v5.4b[3]",
            "subs {cnt}, {cnt}, #1",
            "b.ne 2b",
            "stp q8,  q9,  [{op}]",       "stp q10, q11, [{op}, #32]",
            "stp q12, q13, [{op}, #64]",  "stp q14, q15, [{op}, #96]",
            "stp q16, q17, [{op}, #128]", "stp q18, q19, [{op}, #160]",
            "stp q20, q21, [{op}, #192]", "stp q22, q23, [{op}, #224]",
            "stp q24, q25, [{op}, #256]", "stp q26, q27, [{op}, #288]",
            "stp q28, q29, [{op}, #320]", "stp q30, q31, [{op}, #352]",
            x0 = inout(reg) x0, x1 = inout(reg) x1, x2 = inout(reg) x2,
            x3 = inout(reg) x3, x4 = inout(reg) x4, x5 = inout(reg) x5,
            wp = inout(reg) wp, cnt = inout(reg) nq4 => _, op = in(reg) out,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _,
            out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
            out("v30") _, out("v31") _,
            options(nostack),
        );
    } else {
        for r in 0..6 {
            *out.add(r) = [0; NR];
        }
    }
    if rem > 0 {
        use std::arch::aarch64::*;
        let xs_ptrs = [x0, x1, x2, x3, x4, x5];
        for q in 0..rem {
            let w0 = vld1q_s8(wp);
            let w1 = vld1q_s8(wp.add(16));
            let w2 = vld1q_s8(wp.add(32));
            let w3 = vld1q_s8(wp.add(48));
            for r in 0..6 {
                let o = (*out.add(r)).as_mut_ptr();
                let mut a0 = vld1q_s32(o);
                let mut a1 = vld1q_s32(o.add(4));
                let mut a2 = vld1q_s32(o.add(8));
                let mut a3 = vld1q_s32(o.add(12));
                let word = std::ptr::read_unaligned(xs_ptrs[r].add(4 * q) as *const i32);
                let xv = vreinterpretq_s8_s32(vdupq_n_s32(word));
                core::arch::asm!("sdot {a:v}.4s, {w:v}.16b, {x:v}.16b", a = inout(vreg) a0, w = in(vreg) w0, x = in(vreg) xv, options(pure, nomem, nostack));
                core::arch::asm!("sdot {a:v}.4s, {w:v}.16b, {x:v}.16b", a = inout(vreg) a1, w = in(vreg) w1, x = in(vreg) xv, options(pure, nomem, nostack));
                core::arch::asm!("sdot {a:v}.4s, {w:v}.16b, {x:v}.16b", a = inout(vreg) a2, w = in(vreg) w2, x = in(vreg) xv, options(pure, nomem, nostack));
                core::arch::asm!("sdot {a:v}.4s, {w:v}.16b, {x:v}.16b", a = inout(vreg) a3, w = in(vreg) w3, x = in(vreg) xv, options(pure, nomem, nostack));
                vst1q_s32(o, a0);
                vst1q_s32(o.add(4), a1);
                vst1q_s32(o.add(8), a2);
                vst1q_s32(o.add(12), a3);
            }
            wp = wp.add(64);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn aarch64_sdot<const R: usize>(xq: *const u8, xs: usize, nq: usize, w: *const i8, out: &mut [[i32; NR]; R]) {
    if R == 6 {
        aarch64_sdot_r6_4q(xq, xs, nq, w, out.as_mut_ptr());
        return;
    }
    use std::arch::aarch64::*;
    let zi = vdupq_n_s32(0);
    let mut a = [[zi; 4]; R];
    let mut wp = w;
    for q in 0..nq {
        let w0 = vld1q_s8(wp);
        let w1 = vld1q_s8(wp.add(16));
        let w2 = vld1q_s8(wp.add(32));
        let w3 = vld1q_s8(wp.add(48));
        for r in 0..R {
            let word = std::ptr::read_unaligned(xq.add(r * xs + 4 * q) as *const i32);
            let xv = vreinterpretq_s8_s32(vdupq_n_s32(word));
            core::arch::asm!("sdot {a:v}.4s, {w:v}.16b, {x:v}.16b", a = inout(vreg) a[r][0], w = in(vreg) w0, x = in(vreg) xv, options(pure, nomem, nostack));
            core::arch::asm!("sdot {a:v}.4s, {w:v}.16b, {x:v}.16b", a = inout(vreg) a[r][1], w = in(vreg) w1, x = in(vreg) xv, options(pure, nomem, nostack));
            core::arch::asm!("sdot {a:v}.4s, {w:v}.16b, {x:v}.16b", a = inout(vreg) a[r][2], w = in(vreg) w2, x = in(vreg) xv, options(pure, nomem, nostack));
            core::arch::asm!("sdot {a:v}.4s, {w:v}.16b, {x:v}.16b", a = inout(vreg) a[r][3], w = in(vreg) w3, x = in(vreg) xv, options(pure, nomem, nostack));
        }
        wp = wp.add(64);
    }
    for r in 0..R {
        let o = out[r].as_mut_ptr();
        vst1q_s32(o, a[r][0]);
        vst1q_s32(o.add(4), a[r][1]);
        vst1q_s32(o.add(8), a[r][2]);
        vst1q_s32(o.add(12), a[r][3]);
    }
}

/// Unified `u8 [R, 4*nq] (stride xs) @ i8_quads [nq, 16, 4] -> i32 [R, 16]`.
#[inline(always)]
unsafe fn dot_u8i8<const R: usize>(xq: *const u8, xs: usize, nq: usize, w: *const i8, out: &mut [[i32; NR]; R]) {
    #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        if R == 12 {
            vnni_r12(xq, xs, nq, w, out.as_mut_ptr());
            return;
        }
        if R == 6 {
            vnni_r6(xq, xs, nq, w, out.as_mut_ptr());
            return;
        }
        let mut r = 0;
        if R >= 6 {
            vnni_r6(xq, xs, nq, w, out.as_mut_ptr());
            r = 6;
        }
        while r < R {
            vnni_r1(xq.add(r * xs), nq, w, out.as_mut_ptr().add(r));
            r += 1;
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        avx2_dot::<R>(xq, xs, nq, w, out);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        aarch64_sdot::<R>(xq, xs, nq, w, out);
        return;
    }
    #[allow(unreachable_code)]
    {
        for r in 0..R {
            out[r] = [0; NR];
            for q in 0..nq {
                for c in 0..NR {
                    let mut s = 0i32;
                    for e in 0..4 {
                        s += *w.add((q * NR + c) * 4 + e) as i32 * *xq.add(r * xs + 4 * q + e) as i32;
                    }
                    out[r][c] += s;
                }
            }
        }
    }
}

/// Optimal row tile `R` for the compiled target.
const OPT_R: usize = if cfg!(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512"))) {
    12
} else if cfg!(target_arch = "aarch64") {
    6
} else if cfg!(target_arch = "x86_64") {
    5
} else {
    4
};

// ----------------------------------------------------------------------------- SIMD quantize helpers

/// Quantise rows `[a, b)` of `x` (stride `xs`, width `k`) into `xq` (stride `kp`, zero-point `Z7 = 64`) and `sx`.
fn quantize7_rows(x: &[f32], xs: usize, k: usize, kp: usize, a: usize, b: usize, xq: &mut [u8], sx: &mut [f32]) {
    let _ng = kp / G7;
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { quantize7_rows_neon(x, xs, k, kp, a, b, xq, sx) };
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        unsafe { quantize7_rows_avx2(x, xs, k, kp, a, b, xq, sx) };
        return;
    }
    #[allow(unreachable_code)]
    for r in a..b {
        let row = &x[r * xs..r * xs + k];
        let dst = &mut xq[(r - a) * kp..(r - a + 1) * kp];
        dst.fill(Z7 as u8);
        let sr = &mut sx[(r - a) * _ng..(r - a + 1) * _ng];
        for g in 0.._ng {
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

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn quantize7_rows_avx2(x: &[f32], xs: usize, k: usize, kp: usize, a: usize, b: usize, xq: &mut [u8],
                              sx: &mut [f32]) {
    use std::arch::x86_64::*;
    let ng = kp / G7;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let v_z = _mm256_set1_epi32(Z7);
    let v_zero = _mm256_setzero_si256();
    let v_127 = _mm256_set1_epi32(127);

    for r in a..b {
        let row = &x[r * xs..r * xs + k];
        let dst = &mut xq[(r - a) * kp..(r - a + 1) * kp];
        let sr = &mut sx[(r - a) * ng..(r - a + 1) * ng];
        for g in 0..ng {
            let (lo, hi) = (g * G7, ((g + 1) * G7).min(k));
            if lo >= hi {
                sr[g] = 0.0;
                dst[g * G7..(g + 1) * G7].fill(Z7 as u8);
                continue;
            }
            let mut vmax = _mm256_setzero_ps();
            let mut i = lo;
            while i + 8 <= hi {
                let v = _mm256_and_ps(_mm256_loadu_ps(row.as_ptr().add(i)), abs_mask);
                vmax = _mm256_max_ps(vmax, v);
                i += 8;
            }
            let mut mx_arr = [0f32; 8];
            _mm256_storeu_ps(mx_arr.as_mut_ptr(), vmax);
            let mut mx = mx_arr.iter().copied().fold(0f32, f32::max);
            while i < hi {
                mx = mx.max(row[i].abs());
                i += 1;
            }
            if mx == 0.0 || !mx.is_finite() {
                sr[g] = if mx.is_finite() { 0.0 } else { f32::NAN };
                dst[g * G7..(g + 1) * G7].fill(Z7 as u8);
                continue;
            }
            let inv = 63.0 / mx;
            let v_inv = _mm256_set1_ps(inv);
            let mut j = lo;
            while j + 16 <= hi {
                let q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(row.as_ptr().add(j)), v_inv)), v_z), v_zero), v_127);
                let q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(row.as_ptr().add(j + 8)), v_inv)), v_z), v_zero), v_127);
                let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(q0, q1));
                let p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256::<1>(p16));
                _mm_storeu_si128(dst.as_mut_ptr().add(j) as *mut __m128i, p8);
                j += 16;
            }
            while j < hi {
                dst[j] = ((row[j] * inv).round() as i32 + Z7).clamp(0, 127) as u8;
                j += 1;
            }
            if hi < (g + 1) * G7 {
                dst[hi..(g + 1) * G7].fill(Z7 as u8);
            }
            sr[g] = mx / 63.0;
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn quantize7_rows_neon(x: &[f32], xs: usize, k: usize, kp: usize, a: usize, b: usize, xq: &mut [u8],
                              sx: &mut [f32]) {
    use std::arch::aarch64::*;
    let ng = kp / G7;
    let vz = vdupq_n_s32(Z7);
    let vlo = vdupq_n_s32(0);
    let vhi = vdupq_n_s32(127);

    for r in a..b {
        let row = &x[r * xs..r * xs + k];
        let dst = &mut xq[(r - a) * kp..(r - a + 1) * kp];
        let sr = &mut sx[(r - a) * ng..(r - a + 1) * ng];
        for g in 0..ng {
            let (lo, hi) = (g * G7, ((g + 1) * G7).min(k));
            if lo >= hi {
                sr[g] = 0.0;
                dst[g * G7..(g + 1) * G7].fill(Z7 as u8);
                continue;
            }
            let mut m0 = vdupq_n_f32(0.0);
            let (mut m1, mut m2, mut m3) = (m0, m0, m0);
            let mut i = lo;
            while i + 16 <= hi {
                m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(row.as_ptr().add(i))));
                m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(row.as_ptr().add(i + 4))));
                m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(row.as_ptr().add(i + 8))));
                m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(row.as_ptr().add(i + 12))));
                i += 16;
            }
            let mut mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
            while i < hi {
                mx = mx.max(row[i].abs());
                i += 1;
            }
            if mx == 0.0 || !mx.is_finite() {
                sr[g] = if mx.is_finite() { 0.0 } else { f32::NAN };
                dst[g * G7..(g + 1) * G7].fill(Z7 as u8);
                continue;
            }
            let inv = 63.0 / mx;
            let vinv = vdupq_n_f32(inv);
            let mut j = lo;
            while j + 16 <= hi {
                let q0 = vqmovun_s32(vminq_s32(vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row.as_ptr().add(j)), vinv)), vz), vlo), vhi));
                let q1 = vqmovun_s32(vminq_s32(vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row.as_ptr().add(j + 4)), vinv)), vz), vlo), vhi));
                let q2 = vqmovun_s32(vminq_s32(vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row.as_ptr().add(j + 8)), vinv)), vz), vlo), vhi));
                let q3 = vqmovun_s32(vminq_s32(vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row.as_ptr().add(j + 12)), vinv)), vz), vlo), vhi));
                let lo8 = vqmovn_u16(vcombine_u16(q0, q1));
                let hi8 = vqmovn_u16(vcombine_u16(q2, q3));
                vst1q_u8(dst.as_mut_ptr().add(j), vcombine_u8(lo8, hi8));
                j += 16;
            }
            while j < hi {
                dst[j] = ((row[j] * inv).round() as i32 + Z7).clamp(0, 127) as u8;
                j += 1;
            }
            if hi < (g + 1) * G7 {
                dst[hi..(g + 1) * G7].fill(Z7 as u8);
            }
            sr[g] = mx / 63.0;
        }
    }
}

/// SIMD quantize a single short row `src[0..len]` (`len <= 64`) to signed `i8` with scalar `inv`; returns `sum(dst)`.
#[inline(always)]
fn quantize_i8_row_sum(src: &[f32], dst: &mut [i8], len: usize) -> (f32, i32) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut m0 = vdupq_n_f32(0.0);
        let (mut m1, mut m2, mut m3) = (m0, m0, m0);
        let mut i = 0;
        while i + 16 <= len {
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(src.as_ptr().add(i))));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(src.as_ptr().add(i + 4))));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(src.as_ptr().add(i + 8))));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(src.as_ptr().add(i + 12))));
            i += 16;
        }
        let mut mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        while i < len {
            mx = mx.max(src[i].abs());
            i += 1;
        }
        if mx == 0.0 || !mx.is_finite() {
            dst[..len].fill(0);
            return (0.0, 0);
        }
        let inv = 127.0 / mx;
        let vinv = vdupq_n_f32(inv);
        let vlo = vdupq_n_s32(-127);
        let vhi = vdupq_n_s32(127);
        let mut vsum = vdupq_n_s32(0);
        let mut j = 0;
        while j + 16 <= len {
            let q0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(j)), vinv)), vlo), vhi);
            let q1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(j + 4)), vinv)), vlo), vhi);
            let q2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(j + 8)), vinv)), vlo), vhi);
            let q3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(j + 12)), vinv)), vlo), vhi);
            vsum = vaddq_s32(vsum, vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3)));
            let lo8 = vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1)));
            let hi8 = vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)));
            vst1q_s8(dst.as_mut_ptr().add(j), vcombine_s8(lo8, hi8));
            j += 16;
        }
        let mut csum = vaddvq_s32(vsum);
        while j < len {
            let qi = (src[j] * inv).round().clamp(-127.0, 127.0) as i8;
            dst[j] = qi;
            csum += qi as i32;
            j += 1;
        }
        return (mx / 127.0, csum);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let mut vmax = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= len {
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(src.as_ptr().add(i)), abs_mask));
            i += 8;
        }
        let mut arr = [0f32; 8];
        _mm256_storeu_ps(arr.as_mut_ptr(), vmax);
        let mut mx = arr.iter().copied().fold(0f32, f32::max);
        while i < len {
            mx = mx.max(src[i].abs());
            i += 1;
        }
        if mx == 0.0 || !mx.is_finite() {
            dst[..len].fill(0);
            return (0.0, 0);
        }
        let inv = 127.0 / mx;
        let v_inv = _mm256_set1_ps(inv);
        let v_lo = _mm256_set1_epi32(-127);
        let v_hi = _mm256_set1_epi32(127);
        let mut vsum = _mm256_setzero_si256();
        let mut j = 0;
        while j + 16 <= len {
            let q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(j)), v_inv)), v_lo), v_hi);
            let q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(j + 8)), v_inv)), v_lo), v_hi);
            vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(q0, q1));
            let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q0, q1));
            let p8 = _mm_packs_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256::<1>(p16));
            _mm_storeu_si128(dst.as_mut_ptr().add(j) as *mut __m128i, p8);
            j += 16;
        }
        let mut sarr = [0i32; 8];
        _mm256_storeu_si256(sarr.as_mut_ptr() as *mut __m256i, vsum);
        let mut csum: i32 = sarr.iter().sum();
        while j < len {
            let qi = (src[j] * inv).round().clamp(-127.0, 127.0) as i8;
            dst[j] = qi;
            csum += qi as i32;
            j += 1;
        }
        return (mx / 127.0, csum);
    }
    #[allow(unreachable_code)]
    {
        let mut mx = 0f32;
        for &v in &src[..len] {
            mx = mx.max(v.abs());
        }
        if mx == 0.0 || !mx.is_finite() {
            dst[..len].fill(0);
            return (0.0, 0);
        }
        let inv = 127.0 / mx;
        let mut csum = 0i32;
        for j in 0..len {
            let qi = (src[j] * inv).round().clamp(-127.0, 127.0) as i8;
            dst[j] = qi;
            csum += qi as i32;
        }
        (mx / 127.0, csum)
    }
}

/// SIMD quantize a single short row `src[0..len]` to `u8` with `Z7 = 64`; returns `scale`.
#[inline(always)]
fn quantize_u8_row(src: &[f32], dst: &mut [u8], len: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut m0 = vdupq_n_f32(0.0);
        let (mut m1, mut m2, mut m3) = (m0, m0, m0);
        let mut i = 0;
        while i + 16 <= len {
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(src.as_ptr().add(i))));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(src.as_ptr().add(i + 4))));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(src.as_ptr().add(i + 8))));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(src.as_ptr().add(i + 12))));
            i += 16;
        }
        let mut mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        while i < len {
            mx = mx.max(src[i].abs());
            i += 1;
        }
        if mx == 0.0 || !mx.is_finite() {
            dst[..len].fill(Z7 as u8);
            return 0.0;
        }
        let inv = 63.0 / mx;
        let vinv = vdupq_n_f32(inv);
        let vz = vdupq_n_s32(Z7);
        let vlo = vdupq_n_s32(0);
        let vhi = vdupq_n_s32(127);
        let mut j = 0;
        while j + 16 <= len {
            let q0 = vqmovun_s32(vminq_s32(vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(j)), vinv)), vz), vlo), vhi));
            let q1 = vqmovun_s32(vminq_s32(vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(j + 4)), vinv)), vz), vlo), vhi));
            let q2 = vqmovun_s32(vminq_s32(vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(j + 8)), vinv)), vz), vlo), vhi));
            let q3 = vqmovun_s32(vminq_s32(vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(j + 12)), vinv)), vz), vlo), vhi));
            vst1q_u8(dst.as_mut_ptr().add(j), vcombine_u8(vqmovn_u16(vcombine_u16(q0, q1)), vqmovn_u16(vcombine_u16(q2, q3))));
            j += 16;
        }
        while j < len {
            dst[j] = ((src[j] * inv).round() as i32 + Z7).clamp(0, 127) as u8;
            j += 1;
        }
        return mx / 63.0;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let mut vmax = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= len {
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(src.as_ptr().add(i)), abs_mask));
            i += 8;
        }
        let mut arr = [0f32; 8];
        _mm256_storeu_ps(arr.as_mut_ptr(), vmax);
        let mut mx = arr.iter().copied().fold(0f32, f32::max);
        while i < len {
            mx = mx.max(src[i].abs());
            i += 1;
        }
        if mx == 0.0 || !mx.is_finite() {
            dst[..len].fill(Z7 as u8);
            return 0.0;
        }
        let inv = 63.0 / mx;
        let v_inv = _mm256_set1_ps(inv);
        let v_z = _mm256_set1_epi32(Z7);
        let v_zero = _mm256_setzero_si256();
        let v_127 = _mm256_set1_epi32(127);
        let mut j = 0;
        while j + 16 <= len {
            let q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(j)), v_inv)), v_z), v_zero), v_127);
            let q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(j + 8)), v_inv)), v_z), v_zero), v_127);
            let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(q0, q1));
            let p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256::<1>(p16));
            _mm_storeu_si128(dst.as_mut_ptr().add(j) as *mut __m128i, p8);
            j += 16;
        }
        while j < len {
            dst[j] = ((src[j] * inv).round() as i32 + Z7).clamp(0, 127) as u8;
            j += 1;
        }
        return mx / 63.0;
    }
    #[allow(unreachable_code)]
    {
        let mut mx = 0f32;
        for &v in &src[..len] {
            mx = mx.max(v.abs());
        }
        if mx == 0.0 || !mx.is_finite() {
            dst[..len].fill(Z7 as u8);
            return 0.0;
        }
        let inv = 63.0 / mx;
        for j in 0..len {
            dst[j] = ((src[j] * inv).round() as i32 + Z7).clamp(0, 127) as u8;
        }
        mx / 63.0
    }
}

/// SIMD quantize a single V row `src[0..len]` using per-column `inv[0..len]` into signed `i8`.
#[inline(always)]
fn quantize_i8_row_vec(src: &[f32], inv: &[f32], dst: &mut [i8], len: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let vlo = vdupq_n_s32(-127);
        let vhi = vdupq_n_s32(127);
        let mut j = 0;
        while j + 16 <= len {
            let q0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(j)), vld1q_f32(inv.as_ptr().add(j)))), vlo), vhi);
            let q1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(j + 4)), vld1q_f32(inv.as_ptr().add(j + 4)))), vlo), vhi);
            let q2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(j + 8)), vld1q_f32(inv.as_ptr().add(j + 8)))), vlo), vhi);
            let q3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(j + 12)), vld1q_f32(inv.as_ptr().add(j + 12)))), vlo), vhi);
            let lo8 = vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1)));
            let hi8 = vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)));
            vst1q_s8(dst.as_mut_ptr().add(j), vcombine_s8(lo8, hi8));
            j += 16;
        }
        while j < len {
            dst[j] = (src[j] * inv[j]).round().clamp(-127.0, 127.0) as i8;
            j += 1;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let v_lo = _mm256_set1_epi32(-127);
        let v_hi = _mm256_set1_epi32(127);
        let mut j = 0;
        while j + 16 <= len {
            let q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(j)), _mm256_loadu_ps(inv.as_ptr().add(j)))), v_lo), v_hi);
            let q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(j + 8)), _mm256_loadu_ps(inv.as_ptr().add(j + 8)))) , v_lo), v_hi);
            let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q0, q1));
            let p8 = _mm_packs_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256::<1>(p16));
            _mm_storeu_si128(dst.as_mut_ptr().add(j) as *mut __m128i, p8);
            j += 16;
        }
        while j < len {
            dst[j] = (src[j] * inv[j]).round().clamp(-127.0, 127.0) as i8;
            j += 1;
        }
        return;
    }
    #[allow(unreachable_code)]
    for j in 0..len {
        dst[j] = (src[j] * inv[j]).round().clamp(-127.0, 127.0) as i8;
    }
}

fn quantize7_par(x: &[f32], xs: usize, m: usize, k: usize, kp: usize, xq: &mut Vec<u8>, sx: &mut Vec<f32>, par: bool) {
    let ng = kp / G7;
    if xq.len() < m * kp {
        xq.resize(m * kp, 0);
    }
    if sx.len() < m * ng {
        sx.resize(m * ng, 0.0);
    }
    let t = if par { par::threads() } else { 1 };
    if t > 1 && m >= 32 {
        let step = m.div_ceil(3 * t).max(8);
        let (xp, sp) = (MutPtr(xq.as_mut_ptr()), MutPtr(sx.as_mut_ptr()));
        par::par_for(m.div_ceil(step), &|i| {
            let (a, b) = (i * step, ((i + 1) * step).min(m));
            let (xr, sr) = unsafe {
                (std::slice::from_raw_parts_mut(xp.get().add(a * kp), (b - a) * kp),
                 std::slice::from_raw_parts_mut(sp.get().add(a * ng), (b - a) * ng))
            };
            quantize7_rows(x, xs, k, kp, a, b, xr, sr);
        });
    } else {
        quantize7_rows(x, xs, k, kp, 0, m, &mut xq[..m * kp], &mut sx[..m * ng]);
    }
}

// ----------------------------------------------------------------------------- accumulate 1 or 2 panels over rows

/// Accumulate `xq[rows] @ pre[jp]` into `tile [mb, 16]` (f32, scaled by `sw`).
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn accum_panel_f32(xq: &[u8], x_off_bytes: usize, x_row_stride: usize, sx: &[f32], sx_off: usize,
                          sx_row_stride: usize, mb: usize, k: usize, pre: &Q7Packed, jp: usize, sw: &[f32],
                          tile: &mut [[f32; NR]], add_into: bool) {
    let qg = G7 / 4;
    if !add_into {
        for r in 0..mb {
            tile[r] = [0.0; NR];
        }
    }
    let mut k0 = 0;
    while k0 < k {
        let kc = KC.min(k - k0);
        let nq = kc.div_ceil(4);
        let q_off = (jp * pre.nq + k0 / 4) * 4 * NR;
        let c_off = jp * pre.ng + k0 / G7;
        let ng_blk = kc.div_ceil(G7);
        let w = &pre.quads[q_off..q_off + nq * 4 * NR];
        let cs = &pre.cs[c_off..c_off + ng_blk];

        macro_rules! run_chunk {
            ($R:expr, $i:expr) => {{
                let mut f = [[0f32; NR]; $R];
                let mut s = [[0i32; NR]; $R];
                let mut g = 0;
                while g * qg < nq {
                    let nqg = qg.min(nq - g * qg);
                    let xp = xq.as_ptr().add(x_off_bytes + $i * x_row_stride + k0 + g * G7);
                    let wp = w.as_ptr().add(g * qg * 4 * NR);
                    dot_u8i8::<$R>(xp, x_row_stride, nqg, wp, &mut s);
                    let gi = k0 / G7 + g;
                    let csg = &cs[g];
                    for r in 0..$R {
                        let sc = sx[sx_off + ($i + r) * sx_row_stride + gi];
                        for c in 0..NR {
                            f[r][c] += (s[r][c] - Z7 * csg[c]) as f32 * sc;
                        }
                    }
                    g += 1;
                }
                for r in 0..$R {
                    for c in 0..NR {
                        tile[$i + r][c] += f[r][c] * sw[c];
                    }
                }
            }};
        }

        let mut i = 0;
        #[cfg(target_arch = "aarch64")]
        if nq % 4 == 0 && std::arch::is_aarch64_feature_detected!("dotprod") {
            while i + 6 <= mb {
                let mut acc = NeonAcc6 { f: [[0f32; NR]; 6], cs: [0; NR], sx: [0.0; 8] };
                let mut g = 0;
                while g * qg < nq {
                    let nqg = qg.min(nq - g * qg);
                    let xp = xq.as_ptr().add(x_off_bytes + i * x_row_stride + k0 + g * G7);
                    let wp = w.as_ptr().add(g * qg * 4 * NR);
                    let gi = k0 / G7 + g;
                    acc.cs = cs[g];
                    for r in 0..6 {
                        acc.sx[r] = sx[sx_off + (i + r) * sx_row_stride + gi];
                    }
                    aarch64_sdot_group_r6(xp, x_row_stride, nqg, wp, &mut acc);
                    g += 1;
                }
                for r in 0..6 {
                    for c in 0..NR {
                        tile[i + r][c] += acc.f[r][c] * sw[c];
                    }
                }
                i += 6;
            }
        }
        #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
        if std::arch::is_x86_feature_detected!("avx512vnni") {
            while i + 12 <= mb {
                let mut acc = VnniAcc12 { f: [[0f32; NR]; 12], cs: [0; NR], sx: [0.0; 12] };
                let mut g = 0;
                while g * qg < nq {
                    let nqg = qg.min(nq - g * qg);
                    let xp = xq.as_ptr().add(x_off_bytes + i * x_row_stride + k0 + g * G7);
                    let wp = w.as_ptr().add(g * qg * 4 * NR);
                    let gi = k0 / G7 + g;
                    acc.cs = cs[g];
                    for r in 0..12 {
                        acc.sx[r] = sx[sx_off + (i + r) * sx_row_stride + gi];
                    }
                    vnni_group_r12(xp, x_row_stride, nqg, wp, &mut acc);
                    g += 1;
                }
                for r in 0..12 {
                    for c in 0..NR {
                        tile[i + r][c] += acc.f[r][c] * sw[c];
                    }
                }
                i += 12;
            }
        }
        while i + OPT_R <= mb {
            match OPT_R {
                12 => run_chunk!(12, i),
                6 => run_chunk!(6, i),
                5 => run_chunk!(5, i),
                _ => run_chunk!(4, i),
            }
            i += OPT_R;
        }
        while i + 4 <= mb {
            run_chunk!(4, i);
            i += 4;
        }
        while i < mb {
            run_chunk!(1, i);
            i += 1;
        }
        k0 += kc;
    }
}

/// Accumulate TWO adjacent panels `(jp, jp + 1)` simultaneously using 2-panel AVX-512 VNNI (`12 x 32`).
#[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn accum_panel2_f32(xq: &[u8], x_off_bytes: usize, x_row_stride: usize, sx: &[f32], sx_off: usize,
                           sx_row_stride: usize, mb: usize, k: usize, pre: &Q7Packed, jp: usize, sw0: &[f32],
                           sw1: &[f32], tile0: &mut [[f32; NR]], tile1: &mut [[f32; NR]], add_into: bool) {
    let qg = G7 / 4;
    if !add_into {
        for r in 0..mb {
            tile0[r] = [0.0; NR];
            tile1[r] = [0.0; NR];
        }
    }
    let w_panel_stride = pre.nq * 4 * NR;
    let mb12 = (mb / 12) * 12;
    let mut k0 = 0;
    while k0 < k {
        let kc = KC.min(k - k0);
        let nq = kc.div_ceil(4);
        let q_off0 = (jp * pre.nq + k0 / 4) * 4 * NR;
        let c_off0 = jp * pre.ng + k0 / G7;
        let c_off1 = (jp + 1) * pre.ng + k0 / G7;
        let ng_blk = kc.div_ceil(G7);
        let w0_base = pre.quads.as_ptr().add(q_off0);
        let cs0 = &pre.cs[c_off0..c_off0 + ng_blk];
        let cs1 = &pre.cs[c_off1..c_off1 + ng_blk];

        let mut i = 0;
        while i < mb12 {
            let mut acc = VnniAcc12x2 {
                f0: [[0f32; NR]; 12],
                f1: [[0f32; NR]; 12],
                cs0: [0; NR],
                cs1: [0; NR],
                sx: [0.0; 12],
            };
            let mut g = 0;
            while g * qg < nq {
                let nqg = qg.min(nq - g * qg);
                let xp = xq.as_ptr().add(x_off_bytes + i * x_row_stride + k0 + g * G7);
                let wp = w0_base.add(g * qg * 4 * NR);
                let gi = k0 / G7 + g;
                acc.cs0 = cs0[g];
                acc.cs1 = cs1[g];
                for r in 0..12 {
                    acc.sx[r] = sx[sx_off + (i + r) * sx_row_stride + gi];
                }
                vnni_group_r12_p2(xp, x_row_stride, nqg, wp, w_panel_stride, &mut acc);
                g += 1;
            }
            for r in 0..12 {
                for c in 0..NR {
                    tile0[i + r][c] += acc.f0[r][c] * sw0[c];
                    tile1[i + r][c] += acc.f1[r][c] * sw1[c];
                }
            }
            i += 12;
        }
        k0 += kc;
    }
    if mb12 < mb {
        accum_panel_f32(
            xq, x_off_bytes + mb12 * x_row_stride, x_row_stride, sx, sx_off + mb12 * sx_row_stride, sx_row_stride,
            mb - mb12, k, pre, jp, sw0, &mut tile0[mb12..mb], true,
        );
        accum_panel_f32(
            xq, x_off_bytes + mb12 * x_row_stride, x_row_stride, sx, sx_off + mb12 * sx_row_stride, sx_row_stride,
            mb - mb12, k, pre, jp + 1, sw1, &mut tile1[mb12..mb], true,
        );
    }
}

/// Run 2D `(row_tile, panel_pair)` 7-bit GEMM from already-quantized `(xq, sx)`.
#[allow(clippy::too_many_arguments)]
fn forward7_from_q7(xq: &[u8], sx: &[f32], m: usize, k: usize, n: usize, pre: &Q7Packed, scale: &[f32], bias: &[f32],
                    y: &mut [f32], ys: usize, acc: bool, par: bool) {
    let kp = k.div_ceil(G7) * G7;
    let ng = kp / G7;
    let np = n.div_ceil(NR);
    let t = if par { par::threads() } else { 1 };
    let use_p2 = has_avx512_vnni() && np >= 2;
    let p_units = if use_p2 { np.div_ceil(2) } else { np };
    // Exact multiples of 12 (`96` or `192`) so `12`-row VNNI strips have zero tail!
    let mb_step = if t > 1 && p_units < 2 * t { 96 } else { 192 };
    let r_tiles = m.div_ceil(mb_step);
    let total = r_tiles * p_units;
    let yp = SyncPtr::new(y);

    let run_tile = |idx: usize| {
        let rt = idx / p_units;
        let pu = idx % p_units;
        let r0 = rt * mb_step;
        let mb = mb_step.min(m - r0);
        #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
        if use_p2 && 2 * pu + 1 < np {
            let jp = 2 * pu;
            let j0 = jp * NR;
            let nc1 = (n - (jp + 1) * NR).min(NR);
            let sw0 = &scale[jp * NR..jp * NR + NR];
            let sw1 = &scale[(jp + 1) * NR..(jp + 2) * NR];
            let b0 = if !bias.is_empty() { Some(&bias[jp * NR..jp * NR + NR]) } else { None };
            let b1 = if !bias.is_empty() { Some(&bias[(jp + 1) * NR..(jp + 2) * NR]) } else { None };
            let mut tile0 = [[0f32; NR]; 192];
            let mut tile1 = [[0f32; NR]; 192];
            unsafe {
                accum_panel2_f32(
                    xq, r0 * kp, kp, sx, r0 * ng, ng, mb, k, pre, jp, sw0, sw1,
                    &mut tile0[..mb], &mut tile1[..mb], false,
                );
                for r in 0..mb {
                    let row0 = std::slice::from_raw_parts_mut(yp.ptr().add((r0 + r) * ys + j0), NR);
                    for c in 0..NR {
                        let v = tile0[r][c] + b0.map_or(0.0, |bb| bb[c]);
                        if acc { row0[c] += v; } else { row0[c] = v; }
                    }
                    let row1 = std::slice::from_raw_parts_mut(yp.ptr().add((r0 + r) * ys + j0 + NR), nc1);
                    for c in 0..nc1 {
                        let v = tile1[r][c] + b1.map_or(0.0, |bb| bb[c]);
                        if acc { row1[c] += v; } else { row1[c] = v; }
                    }
                }
            }
            return;
        }
        let jp = if use_p2 { 2 * pu } else { pu };
        let (j0, nc) = (jp * NR, (n - jp * NR).min(NR));
        let sw = &scale[jp * NR..jp * NR + NR];
        let b = if !bias.is_empty() { Some(&bias[jp * NR..jp * NR + NR]) } else { None };
        let mut tile = [[0f32; NR]; 192];
        unsafe {
            accum_panel_f32(xq, r0 * kp, kp, sx, r0 * ng, ng, mb, k, pre, jp, sw, &mut tile[..mb], false);
            for r in 0..mb {
                let row = std::slice::from_raw_parts_mut(yp.ptr().add((r0 + r) * ys + j0), nc);
                for c in 0..nc {
                    let v = tile[r][c] + b.map_or(0.0, |bb| bb[c]);
                    if acc { row[c] += v; } else { row[c] = v; }
                }
            }
        }
    };

    if t > 1 && total > 1 {
        par::par_for(total, &run_tile);
    } else {
        for idx in 0..total {
            run_tile(idx);
        }
    }
}

/// 2D `(row_tile, panel_pair)` parallel 7-bit GEMM using prepacked `Q7Packed` and 2-panel AVX-512 VNNI.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward7_fast(x: &[f32], xs: usize, m: usize, k: usize, n: usize, pre: &Q7Packed, scale: &[f32], bias: &[f32],
                            y: &mut [f32], ys: usize, acc: bool, par: bool) {
    let kp = k.div_ceil(G7) * G7;
    let ng = kp / G7;
    Q7_ACT.with(|cell| {
        let mut g = cell.borrow_mut();
        let (xq, sx) = &mut *g;
        quantize7_par(x, xs, m, k, kp, xq, sx, par);
        forward7_from_q7(&xq[..m * kp], &sx[..m * ng], m, k, n, pre, scale, bias, y, ys, acc, par);
    });
}

/// Fused `RMSNorm(x, wt, eps) -> quantize7 -> Linear(i8)` without materializing the intermediate `hn` f32 tensor!
#[allow(clippy::too_many_arguments)]
pub fn forward_rms_q7(lin: &Linear, x: &[f32], m: usize, wt: &[f32], eps: f32, y: &mut [f32], ys: usize, acc: bool) -> bool {
    if !crate::qgemm::dot7() || lin.k > 2048 {
        return false;
    }
    let Weights::I8 { q, scale } = &lin.w else {
        return false;
    };
    let (k, n) = (lin.k, lin.n);
    let pre = lin.q7.get_or_init(q, k, n);
    let kp = k.div_ceil(G7) * G7;
    let ng = kp / G7;
    Q7_ACT.with(|cell| {
        let mut g = cell.borrow_mut();
        let (xq, sx) = &mut *g;
        if xq.len() < m * kp { xq.resize(m * kp, 0); }
        if sx.len() < m * ng { sx.resize(m * ng, 0.0); }
        let t = par::threads();
        let run_rows = |a: usize, b: usize, xr: &mut [u8], sr: &mut [f32]| {
            let mut tmp = [0f32; 2048];
            let tr = &mut tmp[..k];
            for r in a..b {
                kernels::rms_norm_row(&x[r * k..(r + 1) * k], tr, wt, eps);
                quantize7_rows(tr, k, k, kp, 0, 1, &mut xr[(r - a) * kp..(r - a + 1) * kp], &mut sr[(r - a) * ng..(r - a + 1) * ng]);
            }
        };
        if t > 1 && m >= 32 {
            let step = m.div_ceil(3 * t).max(8);
            let (xp, sp) = (MutPtr(xq.as_mut_ptr()), MutPtr(sx.as_mut_ptr()));
            par::par_for(m.div_ceil(step), &|i| {
                let (a, b) = (i * step, ((i + 1) * step).min(m));
                let (xr, sr) = unsafe {
                    (std::slice::from_raw_parts_mut(xp.get().add(a * kp), (b - a) * kp),
                     std::slice::from_raw_parts_mut(sp.get().add(a * ng), (b - a) * ng))
                };
                run_rows(a, b, xr, sr);
            });
        } else {
            run_rows(0, m, &mut xq[..m * kp], &mut sx[..m * ng]);
        }
        forward7_from_q7(&xq[..m * kp], &sx[..m * ng], m, k, n, pre, scale, &lin.b, y, ys, acc, true);
    });
    true
}

/// Fused `SiLU-gate(ag) -> quantize7 -> Linear(i8)` without materializing the intermediate `gated` f32 tensor!
#[allow(clippy::too_many_arguments)]
pub fn forward_silu_gate_q7(lin: &Linear, ag: &[f32], m: usize, y: &mut [f32], ys: usize, acc: bool) -> bool {
    if !crate::qgemm::dot7() || lin.k > 4096 {
        return false;
    }
    let Weights::I8 { q, scale } = &lin.w else {
        return false;
    };
    let (k, n) = (lin.k, lin.n);
    let pre = lin.q7.get_or_init(q, k, n);
    let kp = k.div_ceil(G7) * G7;
    let ng = kp / G7;
    Q7_ACT.with(|cell| {
        let mut g = cell.borrow_mut();
        let (xq, sx) = &mut *g;
        if xq.len() < m * kp { xq.resize(m * kp, 0); }
        if sx.len() < m * ng { sx.resize(m * ng, 0.0); }
        let t = par::threads();
        let run_rows = |a: usize, b: usize, xr: &mut [u8], sr: &mut [f32]| {
            let mut tmp = [0f32; 4096];
            let tr = &mut tmp[..k];
            for r in a..b {
                kernels::silu_gate(&ag[r * 2 * k..(r + 1) * 2 * k], k, tr);
                quantize7_rows(tr, k, k, kp, 0, 1, &mut xr[(r - a) * kp..(r - a + 1) * kp], &mut sr[(r - a) * ng..(r - a + 1) * ng]);
            }
        };
        if t > 1 && m >= 32 {
            let step = m.div_ceil(3 * t).max(8);
            let (xp, sp) = (MutPtr(xq.as_mut_ptr()), MutPtr(sx.as_mut_ptr()));
            par::par_for(m.div_ceil(step), &|i| {
                let (a, b) = (i * step, ((i + 1) * step).min(m));
                let (xr, sr) = unsafe {
                    (std::slice::from_raw_parts_mut(xp.get().add(a * kp), (b - a) * kp),
                     std::slice::from_raw_parts_mut(sp.get().add(a * ng), (b - a) * ng))
                };
                run_rows(a, b, xr, sr);
            });
        } else {
            run_rows(0, m, &mut xq[..m * kp], &mut sx[..m * ng]);
        }
        forward7_from_q7(&xq[..m * kp], &sx[..m * ng], m, k, n, pre, scale, &lin.b, y, ys, acc, true);
    });
    true
}

/// Fused `[C, T+4, D] -> [T, C, D] + PE + RMSNorm -> quantize7 -> SpatialAttn.qkv` (zero `u_tcd` DRAM traffic!).
#[allow(clippy::too_many_arguments)]
pub fn forward_spatial_qkv_q7(h: &[f32], c: usize, t: usize, d: usize, pad_sep: usize, pe: &[f32], norm: &[f32],
                              eps: f32, qkv: &Linear, out: &mut [f32]) -> bool {
    if !crate::qgemm::dot7() || d > 2048 {
        return false;
    }
    let Weights::I8 { q, scale } = &qkv.w else {
        return false;
    };
    let pre = qkv.q7.get_or_init(q, qkv.k, qkv.n);
    let m = t * c;
    let stride = t + pad_sep;
    let kp = d.div_ceil(G7) * G7;
    let ng = kp / G7;
    Q7_ACT.with(|cell| {
        let mut g = cell.borrow_mut();
        let (xq, sx) = &mut *g;
        if xq.len() < m * kp { xq.resize(m * kp, 0); }
        if sx.len() < m * ng { sx.resize(m * ng, 0.0); }
        let (xp, sp) = (MutPtr(xq.as_mut_ptr()), MutPtr(sx.as_mut_ptr()));
        let pieces = (4 * par::threads()).min(t).max(1);
        par::par_for(pieces, &|pi| {
            let (t0, t1) = (pi * t / pieces, (pi + 1) * t / pieces);
            let mut tmp = [0f32; 2048];
            let tr = &mut tmp[..d];
            for ti in t0..t1 {
                for ci in 0..c {
                    let pr = &pe[ci * d..(ci + 1) * d];
                    let h_off = (pad_sep + ci * stride + ti) * d;
                    let src = &h[h_off..h_off + d];
                    let mut ss = 0f32;
                    for k in 0..d {
                        let v = src[k] + pr[k];
                        tr[k] = v;
                        ss += v * v;
                    }
                    let inv = 1.0 / (ss / d as f32 + eps).sqrt();
                    for k in 0..d {
                        tr[k] = tr[k] * inv * norm[k];
                    }
                    let row_idx = ti * c + ci;
                    let (xr, sr) = unsafe {
                        (std::slice::from_raw_parts_mut(xp.get().add(row_idx * kp), kp),
                         std::slice::from_raw_parts_mut(sp.get().add(row_idx * ng), ng))
                    };
                    quantize7_rows(tr, d, d, kp, 0, 1, xr, sr);
                }
            }
        });
        forward7_from_q7(&xq[..m * kp], &sx[..m * ng], m, d, 3 * d, pre, scale, &qkv.b, out, 3 * d, false, true);
    });
    true
}

// ----------------------------------------------------------------------------- Fused single-quantize Conv1d & Down

/// Run 7-tap 2-panel VNNI `Conv1d(k=7, s=1, p=3)` from already-quantized padded `(xq, sx)`.
#[allow(clippy::too_many_arguments)]
fn run_conv_k7_from_q7(xq: &[u8], sx: &[f32], c: usize, t: usize, d: usize, pad_sep: usize,
                       pres: &[(&Q7Packed, &[f32])], bias0: &[f32], y: &mut [f32], acc_out: bool) {
    let kp = d.div_ceil(G7) * G7;
    let ng = kp / G7;
    let m_tot = c * (t + pad_sep) - pad_sep;
    let np = d.div_ceil(NR);
    let use_p2 = has_avx512_vnni() && np >= 2;
    let p_units = if use_p2 { np.div_ceil(2) } else { np };
    let mb_step = 96usize;
    let r_tiles = m_tot.div_ceil(mb_step);
    let total = r_tiles * p_units;
    let yp = SyncPtr::new(y);

    par::par_for(total, &|idx| {
        let rt = idx / p_units;
        let pu = idx % p_units;
        let r0 = rt * mb_step;
        let mb = mb_step.min(m_tot - r0);
        #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
        if use_p2 && 2 * pu + 1 < np {
            let jp = 2 * pu;
            let j0 = jp * NR;
            let nc1 = (d - (jp + 1) * NR).min(NR);
            let b0 = if !bias0.is_empty() { Some(&bias0[jp * NR..jp * NR + NR]) } else { None };
            let b1 = if !bias0.is_empty() { Some(&bias0[(jp + 1) * NR..(jp + 2) * NR]) } else { None };
            let mut tile0 = [[0f32; NR]; 96];
            let mut tile1 = [[0f32; NR]; 96];
            for (kk, &(pre, scale)) in pres.iter().enumerate() {
                let sw0 = &scale[jp * NR..jp * NR + NR];
                let sw1 = &scale[(jp + 1) * NR..(jp + 2) * NR];
                let row_start = 1 + kk + r0;
                unsafe {
                    accum_panel2_f32(
                        xq, row_start * kp, kp, sx, row_start * ng, ng, mb, d, pre, jp, sw0, sw1,
                        &mut tile0[..mb], &mut tile1[..mb], kk > 0,
                    );
                }
            }
            unsafe {
                for r in 0..mb {
                    let row0 = std::slice::from_raw_parts_mut(yp.ptr().add((pad_sep + r0 + r) * d + j0), NR);
                    for cc in 0..NR {
                        let v = tile0[r][cc] + b0.map_or(0.0, |bb| bb[cc]);
                        if acc_out { row0[cc] += v; } else { row0[cc] = v; }
                    }
                    let row1 = std::slice::from_raw_parts_mut(yp.ptr().add((pad_sep + r0 + r) * d + j0 + NR), nc1);
                    for cc in 0..nc1 {
                        let v = tile1[r][cc] + b1.map_or(0.0, |bb| bb[cc]);
                        if acc_out { row1[cc] += v; } else { row1[cc] = v; }
                    }
                }
            }
            return;
        }
        let jp = if use_p2 { 2 * pu } else { pu };
        let (j0, nc) = (jp * NR, (d - jp * NR).min(NR));
        let b = if !bias0.is_empty() { Some(&bias0[jp * NR..jp * NR + NR]) } else { None };
        let mut tile = [[0f32; NR]; 96];
        for (kk, &(pre, scale)) in pres.iter().enumerate() {
            let sw = &scale[jp * NR..jp * NR + NR];
            let row_start = 1 + kk + r0;
            unsafe {
                accum_panel_f32(
                    xq, row_start * kp, kp, sx, row_start * ng, ng, mb, d, pre, jp, sw, &mut tile[..mb], kk > 0,
                );
            }
        }
        unsafe {
            for r in 0..mb {
                let row = std::slice::from_raw_parts_mut(yp.ptr().add((pad_sep + r0 + r) * d + j0), nc);
                for cc in 0..nc {
                    let v = tile[r][cc] + b.map_or(0.0, |bb| bb[cc]);
                    if acc_out { row[cc] += v; } else { row[cc] = v; }
                }
            }
        }
    });
}

/// Fused single-quantize `Conv1d(d -> d, k=7, s=1, p=3)` on padded layout `[C, T + 4, d]`:
/// quantizes `x` ONCE, accumulates all 7 taps in L1 `[96][32]` 2-panel tiles across a single 2D `par_for`.
#[allow(clippy::too_many_arguments)]
pub fn forward_conv_k7_q7(x: &[f32], c: usize, t: usize, d: usize, pad_sep: usize, taps: &[Linear], y: &mut [f32],
                          acc_out: bool) -> bool {
    debug_assert_eq!(taps.len(), 7);
    let mut pres: Vec<(&Q7Packed, &[f32])> = Vec::with_capacity(7);
    for tap in taps {
        let Weights::I8 { q, scale } = &tap.w else {
            return false;
        };
        let pre = tap.q7.get_or_init(q, tap.k, tap.n);
        pres.push((pre, scale.as_slice()));
    }
    let m_in = pad_sep + c * (t + pad_sep);
    let kp = d.div_ceil(G7) * G7;
    let ng = kp / G7;
    Q7_ACT.with(|cell| {
        let mut g = cell.borrow_mut();
        let (xq, sx) = &mut *g;
        quantize7_par(x, d, m_in, d, kp, xq, sx, true);
        run_conv_k7_from_q7(&xq[..m_in * kp], &sx[..m_in * ng], c, t, d, pad_sep, &pres, &taps[0].b, y, acc_out);
    });
    true
}

/// Fused single-pass `GroupNorm + SiLU -> quantize7 -> Conv1d(k=7, s=1, p=3)` on padded `[C, T+4, D]`!
/// Completely eliminates the intermediate `w.u` f32 buffer (saves ~384 MB DRAM traffic per window!).
#[allow(clippy::too_many_arguments)]
pub fn forward_gn_silu_conv_k7_q7(x: &[f32], c: usize, t: usize, d: usize, pad_sep: usize, groups: usize,
                                  gn_w: &[f32], gn_b: &[f32], gn_eps: f32, taps: &[Linear], y: &mut [f32],
                                  acc_out: bool) -> bool {
    if !crate::qgemm::dot7() || d > 2048 || groups > 8 {
        return false;
    }
    debug_assert_eq!(taps.len(), 7);
    let mut pres: Vec<(&Q7Packed, &[f32])> = Vec::with_capacity(7);
    for tap in taps {
        let Weights::I8 { q, scale } = &tap.w else {
            return false;
        };
        let pre = tap.q7.get_or_init(q, tap.k, tap.n);
        pres.push((pre, scale.as_slice()));
    }
    let stride = t + pad_sep;
    let m_in = pad_sep + c * stride;
    let kp = d.div_ceil(G7) * G7;
    let ng = kp / G7;
    let cg = d / groups;
    let cnt = (t * cg) as f64;
    Q7_ACT.with(|cell| {
        let mut g = cell.borrow_mut();
        let (xq, sx) = &mut *g;
        if xq.len() < m_in * kp { xq.resize(m_in * kp, Z7 as u8); }
        if sx.len() < m_in * ng { sx.resize(m_in * ng, 0.0); }
        let (xp, sp) = (MutPtr(xq.as_mut_ptr()), MutPtr(sx.as_mut_ptr()));
        par::par_for(c, &|ci| {
            let sep_row = ci * stride;
            let valid_row = pad_sep + sep_row;
            // Zero separator rows before channel ci in quantized space (xq = Z7, sx = 0)
            unsafe {
                std::slice::from_raw_parts_mut(xp.get().add(sep_row * kp), pad_sep * kp).fill(Z7 as u8);
                std::slice::from_raw_parts_mut(sp.get().add(sep_row * ng), pad_sep * ng).fill(0.0);
            }
            let xr = &x[valid_row * d..(valid_row + t) * d];
            // Single-pass f64 (sum, sumsq) -> exact GroupNorm mean & variance in half the memory reads!
            let mut sums = [0f64; 8];
            let mut sumsq = [0f64; 8];
            for ti in 0..t {
                let row = &xr[ti * d..(ti + 1) * d];
                for gi in 0..groups {
                    let base = gi * cg;
                    let (mut s, mut q2) = (0f32, 0f32);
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
            for gi in 0..groups {
                let mu = sums[gi] / cnt;
                let var = (sumsq[gi] / cnt - mu * mu).max(0.0);
                let inv = (1.0 / (var + gn_eps as f64).sqrt()) as f32;
                let mu32 = mu as f32;
                let base = gi * cg;
                for k in 0..cg {
                    let idx = base + k;
                    let a = inv * gn_w[idx];
                    alpha[idx] = a;
                    beta[idx] = gn_b[idx] - mu32 * a;
                }
            }
            let mut tmp = [0f32; 2048];
            let tr = &mut tmp[..d];
            for ti in 0..t {
                let srow = &xr[ti * d..(ti + 1) * d];
                for k in 0..d {
                    tr[k] = srow[k] * alpha[k] + beta[k];
                }
                kernels::silu_slice(tr);
                let (dst_q, dst_s) = unsafe {
                    (std::slice::from_raw_parts_mut(xp.get().add((valid_row + ti) * kp), kp),
                     std::slice::from_raw_parts_mut(sp.get().add((valid_row + ti) * ng), ng))
                };
                quantize7_rows(tr, d, d, kp, 0, 1, dst_q, dst_s);
            }
        });
        // Zero trailing separator rows after last channel
        let tail_row = c * stride;
        xq[tail_row * kp..(tail_row + pad_sep) * kp].fill(Z7 as u8);
        sx[tail_row * ng..(tail_row + pad_sep) * ng].fill(0.0);

        run_conv_k7_from_q7(&xq[..m_in * kp], &sx[..m_in * ng], c, t, d, pad_sep, &pres, &taps[0].b, y, acc_out);
    });
    true
}

/// Fused single-quantize `Conv1d(d_in -> d_out, k=4, s=2, p=1)` directly from padded `[C, T_in + 4, d_in]` into
/// padded `[C, T_out + 4, d_out]` with 2-panel AVX-512 VNNI.
#[allow(clippy::too_many_arguments)]
pub fn forward_down_k4_q7(x: &[f32], c: usize, t_in: usize, d_in: usize, d_out: usize, pad_sep: usize,
                          taps: &[Linear], y: &mut [f32]) -> bool {
    debug_assert_eq!(taps.len(), 4);
    let mut pres: Vec<(&Q7Packed, &[f32])> = Vec::with_capacity(4);
    for tap in taps {
        let Weights::I8 { q, scale } = &tap.w else {
            return false;
        };
        let pre = tap.q7.get_or_init(q, tap.k, tap.n);
        pres.push((pre, scale.as_slice()));
    }
    let m_in = pad_sep + c * (t_in + pad_sep);
    let kp = d_in.div_ceil(G7) * G7;
    let ng = kp / G7;
    Q7_ACT.with(|cell| {
        let mut g = cell.borrow_mut();
        let (xq, sx) = &mut *g;
        quantize7_par(x, d_in, m_in, d_in, kp, xq, sx, true);
        let (xq, sx) = (&xq[..m_in * kp], &sx[..m_in * ng]);

        let t_out = t_in / 2;
        let stride_in = t_in + pad_sep;
        let stride_out = t_out + pad_sep;
        let np = d_out.div_ceil(NR);
        let use_p2 = has_avx512_vnni() && np >= 2;
        let p_units = if use_p2 { np.div_ceil(2) } else { np };
        let mb_step = 96usize;
        let t_tiles = t_out.div_ceil(mb_step);
        let total = c * t_tiles * p_units;
        let bias0 = &taps[0].b;
        let yp = SyncPtr::new(y);

        par::par_for(total, &|idx| {
            let pu = idx % p_units;
            let rem = idx / p_units;
            let tt = rem % t_tiles;
            let ci = rem / t_tiles;
            let to0 = tt * mb_step;
            let mb = mb_step.min(t_out - to0);
            let in_base_row = ci * stride_in + 3 + 2 * to0;
            let out_base_row = pad_sep + ci * stride_out + to0;
            #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
            if use_p2 && 2 * pu + 1 < np {
                let jp = 2 * pu;
                let j0 = jp * NR;
                let nc1 = (d_out - (jp + 1) * NR).min(NR);
                let b0 = if !bias0.is_empty() { Some(&bias0[jp * NR..jp * NR + NR]) } else { None };
                let b1 = if !bias0.is_empty() { Some(&bias0[(jp + 1) * NR..(jp + 2) * NR]) } else { None };
                let mut tile0 = [[0f32; NR]; 96];
                let mut tile1 = [[0f32; NR]; 96];
                for (kk, &(pre, scale)) in pres.iter().enumerate() {
                    let sw0 = &scale[jp * NR..jp * NR + NR];
                    let sw1 = &scale[(jp + 1) * NR..(jp + 2) * NR];
                    let r_in = in_base_row + kk;
                    unsafe {
                        accum_panel2_f32(
                            xq, r_in * kp, 2 * kp, sx, r_in * ng, 2 * ng, mb, d_in, pre, jp, sw0, sw1,
                            &mut tile0[..mb], &mut tile1[..mb], kk > 0,
                        );
                    }
                }
                unsafe {
                    for r in 0..mb {
                        let row0 = std::slice::from_raw_parts_mut(yp.ptr().add((out_base_row + r) * d_out + j0), NR);
                        for cc in 0..NR {
                            row0[cc] = tile0[r][cc] + b0.map_or(0.0, |bb| bb[cc]);
                        }
                        let row1 = std::slice::from_raw_parts_mut(yp.ptr().add((out_base_row + r) * d_out + j0 + NR), nc1);
                        for cc in 0..nc1 {
                            row1[cc] = tile1[r][cc] + b1.map_or(0.0, |bb| bb[cc]);
                        }
                    }
                }
                return;
            }
            let jp = if use_p2 { 2 * pu } else { pu };
            let (j0, nc) = (jp * NR, (d_out - jp * NR).min(NR));
            let b = if !bias0.is_empty() { Some(&bias0[jp * NR..jp * NR + NR]) } else { None };
            let mut tile = [[0f32; NR]; 96];
            for (kk, &(pre, scale)) in pres.iter().enumerate() {
                let sw = &scale[jp * NR..jp * NR + NR];
                let r_in = in_base_row + kk;
                unsafe {
                    accum_panel_f32(
                        xq, r_in * kp, 2 * kp, sx, r_in * ng, 2 * ng, mb, d_in, pre, jp, sw, &mut tile[..mb], kk > 0,
                    );
                }
            }
            unsafe {
                for r in 0..mb {
                    let row = std::slice::from_raw_parts_mut(yp.ptr().add((out_base_row + r) * d_out + j0), nc);
                    for cc in 0..nc {
                        row[cc] = tile[r][cc] + b.map_or(0.0, |bb| bb[cc]);
                    }
                }
            }
        });
        for ci in 0..=c {
            let off = ci * stride_out * d_out;
            y[off..off + pad_sep * d_out].fill(0.0);
        }
    });
    true
}

// ----------------------------------------------------------------------------- INT8 VNNI / AVX2 Quantized Attention

/// High-throughput cache-resident INT8 quantized multi-head grouped attention:
/// - Parallel SIMD row-major Q/K/V packing (zero single-threaded memset, zero strided scalar V scans)
/// - 12-row L2-resident strips (`228 KB` scores + `57 KB` P_u8) with 2-panel AVX-512 VNNI `QK^T`
/// - Single-pass AVX-512 `exp16 + sum + vpmovusdb` softmax-to-u8 (never writes `exp` to RAM)
/// - Fused 4-panel (`6 x 64`) AVX-512 VNNI `P_u8 @ V_i8` with `Z = 0` and 1x `p_u8` read!
pub fn attention_q8_par(qkv: &[f32], n: usize, g: usize, d: usize, heads: usize, att: &mut [f32]) {
    let dh = d / heads;
    debug_assert!(dh <= G7);
    let groups = n / g;
    let gh = groups * heads;
    let w3 = 3 * d;

    let dh_p = dh.div_ceil(16) * 16;
    let nq_d = dh_p / 4;
    let g_p = g.div_ceil(16) * 16;
    let g_s = g.div_ceil(32) * 32;
    let nq_g = g_p / 4;
    let np_g = g.div_ceil(NR);
    let np_d = dh.div_ceil(NR);

    let vnni = has_avx512_vnni();
    let v_interleaved = vnni && dh == 64;

    let q_stride = g * dh_p;
    let k_stride = np_g * nq_d * 4 * NR;
    let v_stride = np_d * nq_g * 4 * NR;
    let sk_stride = np_g * NR;
    let sv_stride = np_d * NR;

    // Single-barrier L2-resident fast path for short groups (e.g. channel attention: g = 250, gh = 190 -> ~65 KB/head!).
    if g <= 512 && (gh >= 2 * par::threads() || par::threads() <= 1) {
        let ap = SyncPtr::new(att);
        let run_head = |i: usize| {
            let (gi, h) = (i / heads, i % heads);
            let base = &qkv[gi * g * w3..(gi + 1) * g * w3];
            let (qo, ko, vo) = (h * dh, d + h * dh, 2 * d + h * dh);
            ATT_LOCAL.with(|lcell| {
                let mut lg = lcell.borrow_mut();
                let b = &mut *lg;
                if b.qq.len() < q_stride { b.qq.resize(q_stride, Z7 as u8); }
                if b.sq.len() < g { b.sq.resize(g, 0.0); }
                if b.kq.len() < k_stride { b.kq.resize(k_stride, 0); }
                if b.cs_k.len() < np_g { b.cs_k.resize(np_g, [0; NR]); }
                if b.sk.len() < sk_stride { b.sk.resize(sk_stride, 0.0); }
                if b.vq.len() < v_stride { b.vq.resize(v_stride, 0); }
                if b.sv.len() < sv_stride { b.sv.resize(sv_stride, 0.0); }
                if b.inv_v.len() < dh { b.inv_v.resize(dh, 0.0); }
                if b.s_blk.len() < 12 * g_s { b.s_blk.resize(12 * g_s, 0.0); }
                if b.p_u8.len() < 12 * g_p { b.p_u8.resize(12 * g_p, 0); }

                let q_head = &mut b.qq[..q_stride];
                let sq_head = &mut b.sq[..g];
                let k_head = &mut b.kq[..k_stride];
                let csk_head = &mut b.cs_k[..np_g];
                let sk_head = &mut b.sk[..sk_stride];
                let v_head = &mut b.vq[..v_stride];
                let sv_head = &mut b.sv[..sv_stride];
                let inv_v = &mut b.inv_v[..dh];
                let s_blk = &mut b.s_blk[..12 * g_s];
                let p_u8 = &mut b.p_u8[..12 * g_p];

                // Pack Q
                for r in 0..g {
                    let dst = &mut q_head[r * dh_p..(r + 1) * dh_p];
                    sq_head[r] = quantize_u8_row(&base[r * w3 + qo..r * w3 + qo + dh], dst, dh);
                    if dh < dh_p { dst[dh..dh_p].fill(Z7 as u8); }
                }
                // Pack K
                let mut k_tmp = [0i8; G7];
                for jp in 0..np_g {
                    let nc = (g - jp * NR).min(NR);
                    let mut csum = [0i32; NR];
                    let panel_base = jp * nq_d * 4 * NR;
                    for c in 0..nc {
                        let key_row = &base[(jp * NR + c) * w3 + ko..(jp * NR + c) * w3 + ko + dh];
                        let (sc, cs) = quantize_i8_row_sum(key_row, &mut k_tmp, dh);
                        if dh < dh_p { k_tmp[dh..dh_p].fill(0); }
                        sk_head[jp * NR + c] = sc;
                        csum[c] = cs;
                        unsafe {
                            for q in 0..nq_d {
                                let o = panel_base + (q * NR + c) * 4;
                                let word = std::ptr::read_unaligned(k_tmp.as_ptr().add(4 * q) as *const u32);
                                std::ptr::write_unaligned(k_head.as_mut_ptr().add(o) as *mut u32, word);
                            }
                        }
                    }
                    for c in nc..NR {
                        sk_head[jp * NR + c] = 0.0;
                        unsafe {
                            for q in 0..nq_d {
                                let o = panel_base + (q * NR + c) * 4;
                                std::ptr::write_unaligned(k_head.as_mut_ptr().add(o) as *mut u32, 0);
                            }
                        }
                    }
                    csk_head[jp] = csum;
                }
                // Pack V (2 contiguous passes)
                let mut lmax = [0f32; G7];
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                unsafe {
                    use std::arch::x86_64::*;
                    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
                    let n8 = dh / 8;
                    for j in 0..g {
                        let vrow = base.as_ptr().add(j * w3 + vo);
                        for k8 in 0..n8 {
                            let cur = _mm256_loadu_ps(lmax.as_ptr().add(k8 * 8));
                            let v = _mm256_and_ps(_mm256_loadu_ps(vrow.add(k8 * 8)), abs_mask);
                            _mm256_storeu_ps(lmax.as_mut_ptr().add(k8 * 8), _mm256_max_ps(cur, v));
                        }
                        for dd in n8 * 8..dh {
                            lmax[dd] = lmax[dd].max((*vrow.add(dd)).abs());
                        }
                    }
                }
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    use std::arch::aarch64::*;
                    let n4 = dh / 4;
                    for j in 0..g {
                        let vrow = base.as_ptr().add(j * w3 + vo);
                        for k4 in 0..n4 {
                            let cur = vld1q_f32(lmax.as_ptr().add(k4 * 4));
                            let v = vabsq_f32(vld1q_f32(vrow.add(k4 * 4)));
                            vst1q_f32(lmax.as_mut_ptr().add(k4 * 4), vmaxq_f32(cur, v));
                        }
                        for dd in n4 * 4..dh {
                            lmax[dd] = lmax[dd].max((*vrow.add(dd)).abs());
                        }
                    }
                }
                #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
                for j in 0..g {
                    let vrow = &base[j * w3 + vo..j * w3 + vo + dh];
                    for dd in 0..dh { lmax[dd] = lmax[dd].max(vrow[dd].abs()); }
                }
                sv_head[dh..].fill(0.0);
                for dd in 0..dh {
                    let mx = lmax[dd];
                    if mx > 0.0 && mx.is_finite() {
                        sv_head[dd] = mx / 127.0;
                        inv_v[dd] = 127.0 / mx;
                    } else {
                        sv_head[dd] = 0.0;
                        inv_v[dd] = 0.0;
                    }
                }
                let mut rows_q = [[0i8; G7]; 4];
                for q in 0..nq_g {
                    let j_base = 4 * q;
                    for e in 0..4 {
                        let jj = j_base + e;
                        if jj < g {
                            quantize_i8_row_vec(&base[jj * w3 + vo..jj * w3 + vo + dh], inv_v, &mut rows_q[e], dh);
                        } else {
                            rows_q[e][..dh].fill(0);
                        }
                    }
                    if v_interleaved {
                        unsafe {
                            let dst_q = v_head.as_mut_ptr().add(q * 256);
                            for dd in 0..64 {
                                let o = dd * 4;
                                *dst_q.add(o) = rows_q[0][dd];
                                *dst_q.add(o + 1) = rows_q[1][dd];
                                *dst_q.add(o + 2) = rows_q[2][dd];
                                *dst_q.add(o + 3) = rows_q[3][dd];
                            }
                        }
                    } else {
                        for jp in 0..np_d {
                            let nc = (dh - jp * NR).min(NR);
                            let base_o = (jp * nq_g + q) * 4 * NR;
                            for c in 0..nc {
                                let dd = jp * NR + c;
                                let o = base_o + c * 4;
                                v_head[o] = rows_q[0][dd];
                                v_head[o + 1] = rows_q[1][dd];
                                v_head[o + 2] = rows_q[2][dd];
                                v_head[o + 3] = rows_q[3][dd];
                            }
                            for c in nc..NR {
                                unsafe { std::ptr::write_unaligned(v_head.as_mut_ptr().add(base_o + c * 4) as *mut u32, 0); }
                            }
                        }
                    }
                }

                // Compute all 12-row strips while Q/K/V stay hot in private L2 cache!
                let mut i0 = 0;
                while i0 < g {
                    let sb = 12usize.min(g - i0);
                    let mut sp = [0f32; 12];
                    #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
                    let did_qk_fast = if vnni && sb == 12 {
                        let k_panel_stride = nq_d * 4 * NR;
                        let mut ctx = VnniQk12x2 {
                            cs0: [0; NR], cs1: [0; NR], sk0: [0.0; NR], sk1: [0.0; NR],
                            sq: [0.0; 12], s_dst: s_blk.as_mut_ptr(), s_stride: g_s * 4,
                        };
                        ctx.sq.copy_from_slice(&sq_head[i0..i0 + 12]);
                        let q_ptr = unsafe { q_head.as_ptr().add(i0 * dh_p) };
                        let np_even = np_g & !1;
                        let mut jp = 0;
                        while jp < np_even {
                            ctx.cs0 = csk_head[jp];
                            ctx.cs1 = csk_head[jp + 1];
                            ctx.sk0.copy_from_slice(&sk_head[jp * NR..jp * NR + NR]);
                            ctx.sk1.copy_from_slice(&sk_head[(jp + 1) * NR..(jp + 2) * NR]);
                            ctx.s_dst = unsafe { s_blk.as_mut_ptr().add(jp * NR) };
                            unsafe { vnni_qk_r12_p2(q_ptr, dh_p, nq_d, k_head.as_ptr().add(jp * k_panel_stride), k_panel_stride, &ctx); }
                            jp += 2;
                        }
                        if np_even < np_g {
                            let j0 = np_even * NR;
                            let nc = (g - j0).min(NR);
                            let mut acc = [[0i32; NR]; 12];
                            unsafe { vnni_r12(q_ptr, dh_p, nq_d, k_head.as_ptr().add(np_even * k_panel_stride), acc.as_mut_ptr()); }
                            let csg = &csk_head[np_even];
                            let skp = &sk_head[np_even * NR..np_even * NR + NR];
                            for u in 0..12 {
                                let scq = sq_head[i0 + u];
                                let dst = &mut s_blk[u * g_s + j0..u * g_s + j0 + nc];
                                for c in 0..nc { dst[c] = (acc[u][c] - Z7 * csg[c]) as f32 * scq * skp[c]; }
                            }
                        }
                        true
                    } else { false };
                    #[cfg(target_arch = "aarch64")]
                    let did_qk_fast = if sb == 12 && nq_d % 4 == 0 && std::arch::is_aarch64_feature_detected!("dotprod") {
                        let k_panel_stride = nq_d * 4 * NR;
                        let mut sq0 = [0f32; 8];
                        let mut sq1 = [0f32; 8];
                        sq0[..6].copy_from_slice(&sq_head[i0..i0 + 6]);
                        sq1[..6].copy_from_slice(&sq_head[i0 + 6..i0 + 12]);
                        let mut ctx = NeonQk6 {
                            cs: [0; NR], sk: [0.0; NR], sq: sq0,
                            s_dst: std::ptr::null_mut(), s_stride: g_s * 4,
                        };
                        let q_ptr0 = unsafe { q_head.as_ptr().add(i0 * dh_p) };
                        let q_ptr1 = unsafe { q_head.as_ptr().add((i0 + 6) * dh_p) };
                        for jp in 0..np_g {
                            let kp = unsafe { k_head.as_ptr().add(jp * k_panel_stride) };
                            ctx.cs = csk_head[jp];
                            ctx.sk.copy_from_slice(&sk_head[jp * NR..jp * NR + NR]);
                            ctx.sq = sq0;
                            ctx.s_dst = unsafe { s_blk.as_mut_ptr().add(jp * NR) };
                            unsafe { aarch64_sdot_qk_r6(q_ptr0, dh_p, nq_d, kp, &ctx); }
                            ctx.sq = sq1;
                            ctx.s_dst = unsafe { s_blk.as_mut_ptr().add(6 * g_s + jp * NR) };
                            unsafe { aarch64_sdot_qk_r6(q_ptr1, dh_p, nq_d, kp, &ctx); }
                        }
                        true
                    } else { false };
                    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))))]
                    let did_qk_fast = false;

                    if !did_qk_fast {
                        for jp in 0..np_g {
                            let (j0, nc) = (jp * NR, (g - jp * NR).min(NR));
                            let wp = k_head[jp * nq_d * 4 * NR..].as_ptr();
                            let csg = &csk_head[jp];
                            let skp = &sk_head[jp * NR..jp * NR + NR];
                            macro_rules! qk_c {
                                ($R:expr, $r:expr) => {{
                                    let mut acc = [[0i32; NR]; $R];
                                    unsafe { dot_u8i8::<$R>(q_head.as_ptr().add((i0 + $r) * dh_p), dh_p, nq_d, wp, &mut acc) };
                                    for u in 0..$R {
                                        let scq = sq_head[i0 + $r + u];
                                        let dst = &mut s_blk[($r + u) * g_s + j0..($r + u) * g_s + j0 + nc];
                                        for c in 0..nc { dst[c] = (acc[u][c] - Z7 * csg[c]) as f32 * scq * skp[c]; }
                                    }
                                }};
                            }
                            let mut r = 0;
                            while r + OPT_R <= sb {
                                match OPT_R { 12 => qk_c!(12, r), 6 => qk_c!(6, r), 5 => qk_c!(5, r), _ => qk_c!(4, r) }
                                r += OPT_R;
                            }
                            while r + 4 <= sb { qk_c!(4, r); r += 4; }
                            while r < sb { qk_c!(1, r); r += 1; }
                        }
                    }

                    for r in 0..sb {
                        let s_row = &mut s_blk[r * g_s..r * g_s + g];
                        let pd = &mut p_u8[r * g_p..(r + 1) * g_p];
                        #[cfg(target_arch = "aarch64")]
                        {
                            let sum = unsafe { kernels::neon_elem::softmax_row_to_u8_neon(s_row.as_ptr(), g, pd.as_mut_ptr()) };
                            sp[r] = 1.0 / (127.0 * sum);
                            pd[g..].fill(0);
                            continue;
                        }
                        #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512f", feature = "avx512")))]
                        if vnni {
                            let sum = unsafe { kernels::avx512_elem::softmax_row_to_u8_avx512(s_row.as_ptr(), g, pd.as_mut_ptr()) };
                            sp[r] = 1.0 / (127.0 * sum);
                            pd[g..].fill(0);
                            continue;
                        }
                        #[allow(unreachable_code)]
                        {
                        let mut mx = f32::NEG_INFINITY;
                        for &v in s_row.iter() { mx = mx.max(v); }
                        for v in s_row.iter_mut() { *v -= mx; }
                        kernels::exp_slice(s_row);
                        let sum = kernels::sum16(s_row);
                        sp[r] = 1.0 / (127.0 * sum);
                        for j in 0..g { pd[j] = (s_row[j] * 127.0 + 0.5) as u8; }
                        pd[g..].fill(0);
                        }
                    }

                    #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
                    if v_interleaved {
                        let mut ctx = VnniPv6 { sv: [0.0; 64], sp: [0.0; 6], out_dst: std::ptr::null_mut(), out_stride: d * 4 };
                        ctx.sv.copy_from_slice(&sv_head[..64]);
                        let mut r = 0;
                        while r + 6 <= sb {
                            ctx.sp.copy_from_slice(&sp[r..r + 6]);
                            ctx.out_dst = unsafe { ap.ptr().add((gi * g + i0 + r) * d + qo) };
                            ctx.out_stride = d * 4;
                            unsafe { vnni_pv_r6_d64(p_u8.as_ptr().add(r * g_p), g_p, nq_g, v_head.as_ptr(), &ctx); }
                            r += 6;
                        }
                        if r < sb {
                            let rem = sb - r;
                            let mut tmp_out = [[0f32; 64]; 6];
                            ctx.sp = [0.0; 6];
                            ctx.sp[..rem].copy_from_slice(&sp[r..sb]);
                            ctx.out_dst = tmp_out.as_mut_ptr() as *mut f32;
                            ctx.out_stride = 64 * 4;
                            unsafe {
                                vnni_pv_r6_d64(p_u8.as_ptr().add(r * g_p), g_p, nq_g, v_head.as_ptr(), &ctx);
                                for u in 0..rem {
                                    std::slice::from_raw_parts_mut(ap.ptr().add((gi * g + i0 + r + u) * d + qo), 64)
                                        .copy_from_slice(&tmp_out[u]);
                                }
                            }
                        }
                        i0 += sb;
                        continue;
                    }

                    #[cfg(target_arch = "aarch64")]
                    if sb == 12 && dh % NR == 0 && nq_g % 4 == 0 && std::arch::is_aarch64_feature_detected!("dotprod") {
                        let v_panel_stride = nq_g * 4 * NR;
                        let mut sp0 = [0f32; 8];
                        let mut sp1 = [0f32; 8];
                        sp0[..6].copy_from_slice(&sp[0..6]);
                        sp1[..6].copy_from_slice(&sp[6..12]);
                        let mut ctx = NeonPv6 { sv: [0.0; NR], sp: sp0, out_dst: std::ptr::null_mut(), out_stride: d * 4 };
                        let p_ptr0 = p_u8.as_ptr();
                        let p_ptr1 = unsafe { p_u8.as_ptr().add(6 * g_p) };
                        for jp in 0..np_d {
                            let j0 = jp * NR;
                            let vp = unsafe { v_head.as_ptr().add(jp * v_panel_stride) };
                            ctx.sv.copy_from_slice(&sv_head[j0..j0 + NR]);
                            ctx.sp = sp0;
                            ctx.out_dst = unsafe { ap.ptr().add((gi * g + i0) * d + qo + j0) };
                            unsafe { aarch64_sdot_pv_r6(p_ptr0, g_p, nq_g, vp, &ctx); }
                            ctx.sp = sp1;
                            ctx.out_dst = unsafe { ap.ptr().add((gi * g + i0 + 6) * d + qo + j0) };
                            unsafe { aarch64_sdot_pv_r6(p_ptr1, g_p, nq_g, vp, &ctx); }
                        }
                        i0 += sb;
                        continue;
                    }

                    for jp in 0..np_d {
                        let (j0, nc) = (jp * NR, (dh - jp * NR).min(NR));
                        let wp = v_head[jp * nq_g * 4 * NR..].as_ptr();
                        let svp = &sv_head[jp * NR..jp * NR + NR];
                        macro_rules! pv_c {
                            ($R:expr, $r:expr) => {{
                                let mut acc = [[0i32; NR]; $R];
                                unsafe { dot_u8i8::<$R>(p_u8.as_ptr().add($r * g_p), g_p, nq_g, wp, &mut acc) };
                                for u in 0..$R {
                                    let scp = sp[$r + u];
                                    let dst = unsafe { std::slice::from_raw_parts_mut(ap.ptr().add((gi * g + i0 + $r + u) * d + qo + j0), nc) };
                                    for c in 0..nc { dst[c] = acc[u][c] as f32 * scp * svp[c]; }
                                }
                            }};
                        }
                        let mut r = 0;
                        while r + OPT_R <= sb {
                            match OPT_R { 12 => pv_c!(12, r), 6 => pv_c!(6, r), 5 => pv_c!(5, r), _ => pv_c!(4, r) }
                            r += OPT_R;
                        }
                        while r + 4 <= sb { pv_c!(4, r); r += 4; }
                        while r < sb { pv_c!(1, r); r += 1; }
                    }
                    i0 += sb;
                }
            });
        };
        if par::threads() > 1 && gh > 1 {
            par::par_for(gh, &run_head);
        } else {
            for i in 0..gh {
                run_head(i);
            }
        }
        return;
    }

    ATT_PACK.with(|pcell| {
        let mut buf_guard = pcell.borrow_mut();
        let buf = &mut *buf_guard;
        if buf.qq.len() < gh * q_stride { buf.qq.resize(gh * q_stride, Z7 as u8); }
        if buf.sq.len() < gh * g { buf.sq.resize(gh * g, 0.0); }
        if buf.kq.len() < gh * k_stride { buf.kq.resize(gh * k_stride, 0); }
        if buf.cs_k.len() < gh * np_g { buf.cs_k.resize(gh * np_g, [0; NR]); }
        if buf.sk.len() < gh * sk_stride { buf.sk.resize(gh * sk_stride, 0.0); }
        if buf.vq.len() < gh * v_stride { buf.vq.resize(gh * v_stride, 0); }
        if buf.sv.len() < gh * sv_stride { buf.sv.resize(gh * sv_stride, 0.0); }

        let p_chunks = if gh < 2 * par::threads() { 4usize.min(g.max(1)) } else { 1usize };
        if buf.v_max_part.len() < gh * p_chunks * dh { buf.v_max_part.resize(gh * p_chunks * dh, 0.0); }
        if buf.inv_v.len() < gh * dh { buf.inv_v.resize(gh * dh, 0.0); }

        let (p_qq, p_sq) = (MutPtr(buf.qq.as_mut_ptr()), MutPtr(buf.sq.as_mut_ptr()));
        let (p_kq, p_csk, p_sk) = (MutPtr(buf.kq.as_mut_ptr()), MutPtr(buf.cs_k.as_mut_ptr()), MutPtr(buf.sk.as_mut_ptr()));
        let p_vq = MutPtr(buf.vq.as_mut_ptr());
        let (p_vmax, p_invv) = (MutPtr(buf.v_max_part.as_mut_ptr()), MutPtr(buf.inv_v.as_mut_ptr()));

        // Stage 1: Parallel SIMD Q packing + K packing + contiguous row-major V partial column abs-maxes!
        let pack_tasks = gh * p_chunks;
        par::par_for(pack_tasks, &|task| {
            let ci_p = task % p_chunks;
            let i = task / p_chunks;
            let (gi, h) = (i / heads, i % heads);
            let base = &qkv[gi * g * w3..(gi + 1) * g * w3];
            let (qo, ko, vo) = (h * dh, d + h * dh, 2 * d + h * dh);
            unsafe {
                let q_dst = std::slice::from_raw_parts_mut(p_qq.get().add(i * q_stride), q_stride);
                let sq_dst = std::slice::from_raw_parts_mut(p_sq.get().add(i * g), g);
                let k_dst = std::slice::from_raw_parts_mut(p_kq.get().add(i * k_stride), k_stride);
                let cs_dst = std::slice::from_raw_parts_mut(p_csk.get().add(i * np_g), np_g);
                let sk_dst = std::slice::from_raw_parts_mut(p_sk.get().add(i * sk_stride), sk_stride);
                let vm_dst = std::slice::from_raw_parts_mut(p_vmax.get().add((i * p_chunks + ci_p) * dh), dh);

                // Q rows [r0..r1)
                let (r0, r1) = (ci_p * g / p_chunks, (ci_p + 1) * g / p_chunks);
                for r in r0..r1 {
                    let row = &base[r * w3 + qo..r * w3 + qo + dh];
                    let dst = &mut q_dst[r * dh_p..(r + 1) * dh_p];
                    sq_dst[r] = quantize_u8_row(row, dst, dh);
                    if dh < dh_p {
                        dst[dh..dh_p].fill(Z7 as u8);
                    }
                }

                // K panels [kp0..kp1) using SIMD quantize + L1 quad scatter
                let (kp0, kp1) = (ci_p * np_g / p_chunks, (ci_p + 1) * np_g / p_chunks);
                let mut k_tmp = [0i8; G7];
                for jp in kp0..kp1 {
                    let nc = (g - jp * NR).min(NR);
                    let mut csum = [0i32; NR];
                    let panel_base = jp * nq_d * 4 * NR;
                    for c in 0..nc {
                        let key_row = &base[(jp * NR + c) * w3 + ko..(jp * NR + c) * w3 + ko + dh];
                        let (sc, cs) = quantize_i8_row_sum(key_row, &mut k_tmp, dh);
                        if dh < dh_p {
                            k_tmp[dh..dh_p].fill(0);
                        }
                        sk_dst[jp * NR + c] = sc;
                        csum[c] = cs;
                        for q in 0..nq_d {
                            let o = panel_base + (q * NR + c) * 4;
                            let word = std::ptr::read_unaligned(k_tmp.as_ptr().add(4 * q) as *const u32);
                            std::ptr::write_unaligned(k_dst.as_mut_ptr().add(o) as *mut u32, word);
                        }
                    }
                    if nc < NR {
                        for c in nc..NR {
                            sk_dst[jp * NR + c] = 0.0;
                            for q in 0..nq_d {
                                let o = panel_base + (q * NR + c) * 4;
                                std::ptr::write_unaligned(k_dst.as_mut_ptr().add(o) as *mut u32, 0);
                            }
                        }
                    }
                    cs_dst[jp] = csum;
                }

                // V pass 1: contiguous row-major partial column abs-max across rows [r0..r1)
                let mut lmax = [0f32; G7];
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                {
                    use std::arch::x86_64::*;
                    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
                    let n8 = dh / 8;
                    for j in r0..r1 {
                        let vrow = base.as_ptr().add(j * w3 + vo);
                        for k8 in 0..n8 {
                            let cur = _mm256_loadu_ps(lmax.as_ptr().add(k8 * 8));
                            let v = _mm256_and_ps(_mm256_loadu_ps(vrow.add(k8 * 8)), abs_mask);
                            _mm256_storeu_ps(lmax.as_mut_ptr().add(k8 * 8), _mm256_max_ps(cur, v));
                        }
                        for dd in n8 * 8..dh {
                            lmax[dd] = lmax[dd].max((*vrow.add(dd)).abs());
                        }
                    }
                }
                #[cfg(target_arch = "aarch64")]
                {
                    use std::arch::aarch64::*;
                    let n4 = dh / 4;
                    for j in r0..r1 {
                        let vrow = base.as_ptr().add(j * w3 + vo);
                        for k4 in 0..n4 {
                            let cur = vld1q_f32(lmax.as_ptr().add(k4 * 4));
                            let v = vabsq_f32(vld1q_f32(vrow.add(k4 * 4)));
                            vst1q_f32(lmax.as_mut_ptr().add(k4 * 4), vmaxq_f32(cur, v));
                        }
                        for dd in n4 * 4..dh {
                            lmax[dd] = lmax[dd].max((*vrow.add(dd)).abs());
                        }
                    }
                }
                #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
                for j in r0..r1 {
                    let vrow = &base[j * w3 + vo..j * w3 + vo + dh];
                    for dd in 0..dh {
                        lmax[dd] = lmax[dd].max(vrow[dd].abs());
                    }
                }
                vm_dst.copy_from_slice(&lmax[..dh]);
            }
        });

        // Merge tiny partial V column maxes -> sv & inv_v
        for i in 0..gh {
            let sv_dst = &mut buf.sv[i * sv_stride..(i + 1) * sv_stride];
            let inv_dst = &mut buf.inv_v[i * dh..(i + 1) * dh];
            sv_dst[dh..].fill(0.0);
            for dd in 0..dh {
                let mut mx = 0f32;
                for ck in 0..p_chunks {
                    mx = mx.max(buf.v_max_part[(i * p_chunks + ck) * dh + dd]);
                }
                if mx > 0.0 && mx.is_finite() {
                    sv_dst[dd] = mx / 127.0;
                    inv_dst[dd] = 127.0 / mx;
                } else {
                    sv_dst[dd] = 0.0;
                    inv_dst[dd] = 0.0;
                }
            }
        }

        // Stage 2: Parallel contiguous row-major V quantization + quad packing (4 rows at a time!)
        par::par_for(pack_tasks, &|task| {
            let ci_p = task % p_chunks;
            let i = task / p_chunks;
            let (gi, h) = (i / heads, i % heads);
            let base = &qkv[gi * g * w3..(gi + 1) * g * w3];
            let vo = 2 * d + h * dh;
            let (q0, q1) = (ci_p * nq_g / p_chunks, (ci_p + 1) * nq_g / p_chunks);
            unsafe {
                let v_dst = std::slice::from_raw_parts_mut(p_vq.get().add(i * v_stride), v_stride);
                let inv_v = std::slice::from_raw_parts(p_invv.get().add(i * dh), dh);
                let mut rows_q = [[0i8; G7]; 4];
                for q in q0..q1 {
                    let j_base = 4 * q;
                    for e in 0..4 {
                        let jj = j_base + e;
                        if jj < g {
                            let src = &base[jj * w3 + vo..jj * w3 + vo + dh];
                            quantize_i8_row_vec(src, inv_v, &mut rows_q[e], dh);
                        } else {
                            rows_q[e][..dh].fill(0);
                        }
                    }
                    if v_interleaved {
                        // Interleaved `[nq_g, 4, 16, 4]` (256 contiguous bytes per q step) for `vnni_pv_r6_d64`!
                        let dst_q = v_dst.as_mut_ptr().add(q * 256);
                        for dd in 0..64 {
                            let o = dd * 4;
                            *dst_q.add(o) = rows_q[0][dd];
                            *dst_q.add(o + 1) = rows_q[1][dd];
                            *dst_q.add(o + 2) = rows_q[2][dd];
                            *dst_q.add(o + 3) = rows_q[3][dd];
                        }
                    } else {
                        for jp in 0..np_d {
                            let nc = (dh - jp * NR).min(NR);
                            let base_o = (jp * nq_g + q) * 4 * NR;
                            for c in 0..nc {
                                let dd = jp * NR + c;
                                let o = base_o + c * 4;
                                v_dst[o] = rows_q[0][dd];
                                v_dst[o + 1] = rows_q[1][dd];
                                v_dst[o + 2] = rows_q[2][dd];
                                v_dst[o + 3] = rows_q[3][dd];
                            }
                            for c in nc..NR {
                                let o = base_o + c * 4;
                                std::ptr::write_unaligned(v_dst.as_mut_ptr().add(o) as *mut u32, 0);
                            }
                        }
                    }
                }
            }
        });

        let (qq, sq, kq, cs_k, sk, vq, sv) = (
            &buf.qq[..gh * q_stride], &buf.sq[..gh * g], &buf.kq[..gh * k_stride], &buf.cs_k[..gh * np_g],
            &buf.sk[..gh * sk_stride], &buf.vq[..gh * v_stride], &buf.sv[..gh * sv_stride],
        );
        // Each task processes 24 rows in 12-row L2-resident strips (s_blk = 12 * g_s * 4 = 228 KB, p_u8 = 57 KB!)
        let qb_step = if vnni { 24usize } else { 48usize };
        let strip_max = 12usize;
        let n_qblks = g.div_ceil(qb_step);
        let total_tasks = gh * n_qblks;
        let ap = SyncPtr::new(att);

        par::par_for(total_tasks, &|task| {
            let blk = task % n_qblks;
            let i = task / n_qblks;
            let (gi, h) = (i / heads, i % heads);
            let i0_blk = blk * qb_step;
            let qb_blk = qb_step.min(g - i0_blk);
            let q_head = &qq[i * q_stride..(i + 1) * q_stride];
            let sq_head = &sq[i * g..(i + 1) * g];
            let k_head = &kq[i * k_stride..(i + 1) * k_stride];
            let csk_head = &cs_k[i * np_g..(i + 1) * np_g];
            let sk_head = &sk[i * sk_stride..(i + 1) * sk_stride];
            let v_head = &vq[i * v_stride..(i + 1) * v_stride];
            let sv_head = &sv[i * sv_stride..(i + 1) * sv_stride];
            let qo = h * dh;

            ATT_BLK.with(|bcell| {
                let mut bg = bcell.borrow_mut();
                let (s_vec, p_vec) = &mut *bg;
                if s_vec.len() < strip_max * g_s { s_vec.resize(strip_max * g_s, 0.0); }
                if p_vec.len() < strip_max * g_p { p_vec.resize(strip_max * g_p, 0); }
                let s_blk = &mut s_vec[..strip_max * g_s];
                let p_u8 = &mut p_vec[..strip_max * g_p];

                let mut sr = 0;
                while sr < qb_blk {
                    let i0 = i0_blk + sr;
                    let sb = strip_max.min(qb_blk - sr);
                    let mut sp = [0f32; 12];

                    // --- 1. Q @ K^T -> s_blk [sb, g_s] ---
                    #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
                    let did_qk_fast = if vnni && sb == 12 {
                        let k_panel_stride = nq_d * 4 * NR;
                        let mut ctx = VnniQk12x2 {
                            cs0: [0; NR],
                            cs1: [0; NR],
                            sk0: [0.0; NR],
                            sk1: [0.0; NR],
                            sq: [0.0; 12],
                            s_dst: s_blk.as_mut_ptr(),
                            s_stride: g_s * 4,
                        };
                        ctx.sq.copy_from_slice(&sq_head[i0..i0 + 12]);
                        let q_ptr = unsafe { q_head.as_ptr().add(i0 * dh_p) };
                        let np_even = np_g & !1;
                        let mut jp = 0;
                        while jp < np_even {
                            let j0 = jp * NR;
                            ctx.cs0 = csk_head[jp];
                            ctx.cs1 = csk_head[jp + 1];
                            ctx.sk0.copy_from_slice(&sk_head[jp * NR..jp * NR + NR]);
                            ctx.sk1.copy_from_slice(&sk_head[(jp + 1) * NR..(jp + 2) * NR]);
                            ctx.s_dst = unsafe { s_blk.as_mut_ptr().add(j0) };
                            unsafe {
                                vnni_qk_r12_p2(q_ptr, dh_p, nq_d, k_head.as_ptr().add(jp * k_panel_stride), k_panel_stride, &ctx);
                            }
                            jp += 2;
                        }
                        if np_even < np_g {
                            let j0 = np_even * NR;
                            let nc = (g - j0).min(NR);
                            let mut acc = [[0i32; NR]; 12];
                            unsafe {
                                vnni_r12(q_ptr, dh_p, nq_d, k_head.as_ptr().add(np_even * k_panel_stride), acc.as_mut_ptr());
                            }
                            let csg = &csk_head[np_even];
                            let skp = &sk_head[np_even * NR..np_even * NR + NR];
                            for u in 0..12 {
                                let scq = sq_head[i0 + u];
                                let dst = &mut s_blk[u * g_s + j0..u * g_s + j0 + nc];
                                for c in 0..nc {
                                    dst[c] = (acc[u][c] - Z7 * csg[c]) as f32 * scq * skp[c];
                                }
                            }
                        }
                        true
                    } else {
                        false
                    };
                    #[cfg(target_arch = "aarch64")]
                    let did_qk_fast = if sb == 12 && nq_d % 4 == 0 && std::arch::is_aarch64_feature_detected!("dotprod") {
                        let k_panel_stride = nq_d * 4 * NR;
                        let mut sq0 = [0f32; 8];
                        let mut sq1 = [0f32; 8];
                        sq0[..6].copy_from_slice(&sq_head[i0..i0 + 6]);
                        sq1[..6].copy_from_slice(&sq_head[i0 + 6..i0 + 12]);
                        let mut ctx = NeonQk6 {
                            cs: [0; NR], sk: [0.0; NR], sq: sq0,
                            s_dst: std::ptr::null_mut(), s_stride: g_s * 4,
                        };
                        let q_ptr0 = unsafe { q_head.as_ptr().add(i0 * dh_p) };
                        let q_ptr1 = unsafe { q_head.as_ptr().add((i0 + 6) * dh_p) };
                        for jp in 0..np_g {
                            let kp = unsafe { k_head.as_ptr().add(jp * k_panel_stride) };
                            ctx.cs = csk_head[jp];
                            ctx.sk.copy_from_slice(&sk_head[jp * NR..jp * NR + NR]);
                            ctx.sq = sq0;
                            ctx.s_dst = unsafe { s_blk.as_mut_ptr().add(jp * NR) };
                            unsafe { aarch64_sdot_qk_r6(q_ptr0, dh_p, nq_d, kp, &ctx); }
                            ctx.sq = sq1;
                            ctx.s_dst = unsafe { s_blk.as_mut_ptr().add(6 * g_s + jp * NR) };
                            unsafe { aarch64_sdot_qk_r6(q_ptr1, dh_p, nq_d, kp, &ctx); }
                        }
                        true
                    } else { false };
                    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))))]
                    let did_qk_fast = false;

                    if !did_qk_fast {
                        for jp in 0..np_g {
                            let (j0, nc) = (jp * NR, (g - jp * NR).min(NR));
                            let wp = k_head[jp * nq_d * 4 * NR..].as_ptr();
                            let csg = &csk_head[jp];
                            let skp = &sk_head[jp * NR..jp * NR + NR];
                            macro_rules! qk_chunk {
                                ($R:expr, $r:expr) => {{
                                    let mut acc = [[0i32; NR]; $R];
                                    unsafe { dot_u8i8::<$R>(q_head.as_ptr().add((i0 + $r) * dh_p), dh_p, nq_d, wp, &mut acc) };
                                    for u in 0..$R {
                                        let scq = sq_head[i0 + $r + u];
                                        let dst = &mut s_blk[($r + u) * g_s + j0..($r + u) * g_s + j0 + nc];
                                        for c in 0..nc {
                                            dst[c] = (acc[u][c] - Z7 * csg[c]) as f32 * scq * skp[c];
                                        }
                                    }
                                }};
                            }
                            let mut r = 0;
                            while r + OPT_R <= sb {
                                match OPT_R {
                                    12 => qk_chunk!(12, r),
                                    6 => qk_chunk!(6, r),
                                    5 => qk_chunk!(5, r),
                                    _ => qk_chunk!(4, r),
                                }
                                r += OPT_R;
                            }
                            while r + 4 <= sb {
                                qk_chunk!(4, r);
                                r += 4;
                            }
                            while r < sb {
                                qk_chunk!(1, r);
                                r += 1;
                            }
                        }
                    }

                    // --- 2. Single-pass Softmax -> P_u8 [sb, g_p] ---
                    for r in 0..sb {
                        let s_row = &mut s_blk[r * g_s..r * g_s + g];
                        let pd = &mut p_u8[r * g_p..(r + 1) * g_p];
                        #[cfg(target_arch = "aarch64")]
                        {
                            let sum = unsafe {
                                kernels::neon_elem::softmax_row_to_u8_neon(s_row.as_ptr(), g, pd.as_mut_ptr())
                            };
                            sp[r] = 1.0 / (127.0 * sum);
                            pd[g..].fill(0);
                            continue;
                        }
                        #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512f", feature = "avx512")))]
                        if vnni {
                            let sum = unsafe {
                                kernels::avx512_elem::softmax_row_to_u8_avx512(s_row.as_ptr(), g, pd.as_mut_ptr())
                            };
                            sp[r] = 1.0 / (127.0 * sum);
                            pd[g..].fill(0);
                            continue;
                        }
                        #[allow(unreachable_code)]
                        {
                        let mut mx = f32::NEG_INFINITY;
                        for &v in s_row.iter() {
                            mx = mx.max(v);
                        }
                        for v in s_row.iter_mut() {
                            *v -= mx;
                        }
                        kernels::exp_slice(s_row);
                        let sum = kernels::sum16(s_row);
                        sp[r] = 1.0 / (127.0 * sum);
                        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                        unsafe {
                            use std::arch::x86_64::*;
                            let scale127 = _mm256_set1_ps(127.0);
                            let mut j = 0;
                            while j + 16 <= g {
                                let q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(s_row.as_ptr().add(j)), scale127));
                                let q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(s_row.as_ptr().add(j + 8)), scale127));
                                let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(q0, q1));
                                let p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256::<1>(p16));
                                _mm_storeu_si128(pd.as_mut_ptr().add(j) as *mut __m128i, p8);
                                j += 16;
                            }
                            while j < g {
                                pd[j] = (s_row[j] * 127.0 + 0.5) as u8;
                                j += 1;
                            }
                        }
                        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                        for j in 0..g {
                            pd[j] = (s_row[j] * 127.0 + 0.5) as u8;
                        }
                        pd[g..].fill(0);
                        }
                    }

                    // --- 3. P_u8 @ V_i8 -> att [sb, dh] ---
                    #[cfg(all(target_arch = "x86_64", any(target_feature = "avx512vnni", feature = "avx512")))]
                    if v_interleaved {
                        let mut ctx = VnniPv6 {
                            sv: [0.0; 64],
                            sp: [0.0; 6],
                            out_dst: std::ptr::null_mut(),
                            out_stride: d * 4,
                        };
                        ctx.sv.copy_from_slice(&sv_head[..64]);
                        let mut r = 0;
                        while r + 6 <= sb {
                            ctx.sp.copy_from_slice(&sp[r..r + 6]);
                            ctx.out_dst = unsafe { ap.ptr().add((gi * g + i0 + r) * d + qo) };
                            ctx.out_stride = d * 4;
                            unsafe {
                                vnni_pv_r6_d64(p_u8.as_ptr().add(r * g_p), g_p, nq_g, v_head.as_ptr(), &ctx);
                            }
                            r += 6;
                        }
                        if r < sb {
                            let rem = sb - r;
                            // `p_u8` has 12 rows allocated, so `r..r+6` is in-bounds when `r <= 6`!
                            let mut tmp_out = [[0f32; 64]; 6];
                            ctx.sp = [0.0; 6];
                            ctx.sp[..rem].copy_from_slice(&sp[r..sb]);
                            ctx.out_dst = tmp_out.as_mut_ptr() as *mut f32;
                            ctx.out_stride = 64 * 4;
                            unsafe {
                                vnni_pv_r6_d64(p_u8.as_ptr().add(r * g_p), g_p, nq_g, v_head.as_ptr(), &ctx);
                                for u in 0..rem {
                                    let dst = std::slice::from_raw_parts_mut(
                                        ap.ptr().add((gi * g + i0 + r + u) * d + qo), 64,
                                    );
                                    dst.copy_from_slice(&tmp_out[u]);
                                }
                            }
                        }
                        sr += sb;
                        continue;
                    }

                    #[cfg(target_arch = "aarch64")]
                    if sb == 12 && dh % NR == 0 && nq_g % 4 == 0 && std::arch::is_aarch64_feature_detected!("dotprod") {
                        let v_panel_stride = nq_g * 4 * NR;
                        let mut sp0 = [0f32; 8];
                        let mut sp1 = [0f32; 8];
                        sp0[..6].copy_from_slice(&sp[0..6]);
                        sp1[..6].copy_from_slice(&sp[6..12]);
                        let mut ctx = NeonPv6 { sv: [0.0; NR], sp: sp0, out_dst: std::ptr::null_mut(), out_stride: d * 4 };
                        let p_ptr0 = p_u8.as_ptr();
                        let p_ptr1 = unsafe { p_u8.as_ptr().add(6 * g_p) };
                        for jp in 0..np_d {
                            let j0 = jp * NR;
                            let vp = unsafe { v_head.as_ptr().add(jp * v_panel_stride) };
                            ctx.sv.copy_from_slice(&sv_head[j0..j0 + NR]);
                            ctx.sp = sp0;
                            ctx.out_dst = unsafe { ap.ptr().add((gi * g + i0) * d + qo + j0) };
                            unsafe { aarch64_sdot_pv_r6(p_ptr0, g_p, nq_g, vp, &ctx); }
                            ctx.sp = sp1;
                            ctx.out_dst = unsafe { ap.ptr().add((gi * g + i0 + 6) * d + qo + j0) };
                            unsafe { aarch64_sdot_pv_r6(p_ptr1, g_p, nq_g, vp, &ctx); }
                        }
                        sr += sb;
                        continue;
                    }

                    for jp in 0..np_d {
                        let (j0, nc) = (jp * NR, (dh - jp * NR).min(NR));
                        let wp = v_head[jp * nq_g * 4 * NR..].as_ptr();
                        let svp = &sv_head[jp * NR..jp * NR + NR];
                        macro_rules! pv_chunk {
                            ($R:expr, $r:expr) => {{
                                let mut acc = [[0i32; NR]; $R];
                                unsafe { dot_u8i8::<$R>(p_u8.as_ptr().add($r * g_p), g_p, nq_g, wp, &mut acc) };
                                for u in 0..$R {
                                    let scp = sp[$r + u];
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(ap.ptr().add((gi * g + i0 + $r + u) * d + qo + j0), nc)
                                    };
                                    for c in 0..nc {
                                        dst[c] = acc[u][c] as f32 * scp * svp[c];
                                    }
                                }
                            }};
                        }
                        let mut r = 0;
                        while r + OPT_R <= sb {
                            match OPT_R {
                                12 => pv_chunk!(12, r),
                                6 => pv_chunk!(6, r),
                                5 => pv_chunk!(5, r),
                                _ => pv_chunk!(4, r),
                            }
                            r += OPT_R;
                        }
                        while r + 4 <= sb {
                            pv_chunk!(4, r);
                            r += 4;
                        }
                        while r < sb {
                            pv_chunk!(1, r);
                            r += 1;
                        }
                    }

                    sr += sb;
                }
            });
        });
    });
}
