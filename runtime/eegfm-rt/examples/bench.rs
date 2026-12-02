//! Per-window time of the encoder (either architecture), one thread unless threads=n.
//!   cargo run --release -p eegfm-rt --example bench -- BUNDLE.npz [n=5] [c=19] [t=2000] [f16_to_f32=1] [threads=1] [profile=1] [int8=1]
use std::time::Instant;

use eegfm_rt::{LoadOptions, Model};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str, d: usize| -> usize {
        a.iter().find_map(|s| s.strip_prefix(&format!("{k}=")).and_then(|v| v.parse().ok())).unwrap_or(d)
    };
    let (n, c, t) = (opt("n", 5), opt("c", 19), opt("t", 2000));
    let opts = LoadOptions { f16_to_f32: opt("f16_to_f32", 0) == 1 };
    eegfm_rt::par::set_threads(opt("threads", 1));
    eegfm_rt::qgemm::set_enabled(opt("int8", 0) == 1);
    let t0 = Instant::now();
    let bytes = std::fs::read(&a[1]).unwrap();
    let mut enc = Model::from_npz(&bytes, opts).unwrap();
    drop(bytes);
    let load = t0.elapsed().as_secs_f64() * 1e3;
    let mut x = vec![0f32; c * t];
    let mut s = 12345u64;
    for (i, v) in x.iter_mut().enumerate() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let ti = (i % t) as f32 / 200.0;
        *v = 0.3 * (2.0 * std::f32::consts::PI * 10.0 * ti).sin() + 0.2 * ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5);
    }
    let ch: Vec<u32> = (1..=c as u32).map(|v| v % enc.vocab().len() as u32).collect();
    let mut out = vec![0f32; (c + 1) * enc.d_model()];
    enc.embed(&x, &ch, t, &mut out).unwrap();
    let t1 = Instant::now();
    for _ in 0..n {
        enc.embed(&x, &ch, t, &mut out).unwrap();
    }
    let ms = t1.elapsed().as_secs_f64() * 1e3 / n as f64;
    if opt("profile", 0) == 1 {
        eegfm_rt::model_v2::set_profile(true);
        enc.embed(&x, &ch, t, &mut out).unwrap();
        eegfm_rt::model_v2::set_profile(false);
        for (k, v) in eegfm_rt::model_v2::take_profile() {
            println!("  {k:32} {:8.1} ms", v * 1e3);
        }
    }
    let gf = enc.flops(c, t) / 1e9;
    println!("{} ({}{}, {} threads): {c} x {t}: {ms:.1} ms/window, {gf:.1} GFLOP -> {:.1} GFLOP/s; load {load:.0} ms, weights {:.1} MB, work {:.1} MB",
             a[1].rsplit('/').next().unwrap(), enc.format(), if opts.f16_to_f32 { "->f32" } else { "" }, eegfm_rt::par::threads(),
             gf / ms * 1e3, enc.weight_bytes() as f64 / 1e6, enc.work_bytes() as f64 / 1e6);
}
