//! Per-window time of the encoder (any architecture), one thread unless threads=n.
//!   cargo run --release -p eegfm-rt --example bench -- BUNDLE.npz [n=5] [c=19] [t=2000] [f16_to_f32=1] [threads=1] [profile=1] [int8=1] [dot7=1]
use std::time::Instant;

use eegfm_rt::{LoadOptions, Model};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let opt = |k: &str, d: usize| -> usize {
        a.iter().find_map(|s| s.strip_prefix(&format!("{k}=")).and_then(|v| v.parse().ok())).unwrap_or(d)
    };
    let (n, c, t) = (opt("n", 5), opt("c", 19), opt("t", 2000));
    let workers = opt("workers", 1);
    let opts = LoadOptions { f16_to_f32: opt("f16_to_f32", 0) == 1 };
    eegfm_rt::par::set_threads(opt("threads", 1));
    eegfm_rt::qgemm::set_enabled(opt("int8", 0) == 1);
    eegfm_rt::qgemm::set_dot7(opt("dot7", 0) == 1);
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
    if workers > 1 {
        // Multi-window concurrent throughput sharing ONE immutable EncoderFlow across `workers` OS threads!
        if let Model::Flow(ref ef, _) = enc {
            let dm = ef.meta.d_main;
            let gf = ef.flops(c, t) / 1e9;
            let t1 = Instant::now();
            std::thread::scope(|sc| {
                for _ in 0..workers {
                    sc.spawn(|| {
                        let mut wk = eegfm_rt::WorkFlow::default();
                        let mut o = vec![0f32; (c + 1) * dm];
                        for _ in 0..n {
                            ef.embed(&x, &ch, t, &mut wk, &mut o).unwrap();
                        }
                    });
                }
            });
            let total_wins = (workers * n) as f64;
            let ms = t1.elapsed().as_secs_f64() * 1e3 / total_wins;
            println!("{} [peeg_flow] ({}{}{}, {} workers x {} th): {c} x {t}: {ms:.1} ms/window (eff), {gf:.1} GFLOP -> {:.1} GFLOP/s; weights {:.1} MB",
                     a[1].rsplit('/').next().unwrap(), enc.format(),
                     if opts.f16_to_f32 { "->f32" } else { "" },
                     if eegfm_rt::qgemm::dot7() { "+dot7" } else if eegfm_rt::qgemm::int16_enabled() { "+i16" } else { "" },
                     workers, eegfm_rt::par::threads(), gf / ms * 1e3, enc.weight_bytes() as f64 / 1e6);
            return;
        }
    }
    let t1 = Instant::now();
    for _ in 0..n {
        enc.embed(&x, &ch, t, &mut out).unwrap();
    }
    let ms = t1.elapsed().as_secs_f64() * 1e3 / n as f64;
    if opt("profile", 0) == 1 {
        eegfm_rt::model_v2::set_profile(true);
        eegfm_rt::model_flow::set_profile(true);
        enc.embed(&x, &ch, t, &mut out).unwrap();
        eegfm_rt::model_v2::set_profile(false);
        eegfm_rt::model_flow::set_profile(false);
        for (k, v) in eegfm_rt::model_v2::take_profile().into_iter().chain(eegfm_rt::model_flow::take_profile()) {
            println!("  {k:32} {:8.1} ms", v * 1e3);
        }
    }
    let gf = enc.flops(c, t) / 1e9;
    println!("{} [{}] ({}{}{}, {} threads): {c} x {t}: {ms:.1} ms/window, {gf:.1} GFLOP -> {:.1} GFLOP/s; load {load:.0} ms, weights {:.1} MB, work {:.1} MB",
             a[1].rsplit('/').next().unwrap(), enc.arch(), enc.format(),
             if opts.f16_to_f32 { "->f32" } else { "" },
             if eegfm_rt::qgemm::dot7() { "+dot7" } else if eegfm_rt::qgemm::int16_enabled() { "+i16" } else { "" },
             eegfm_rt::par::threads(),
             gf / ms * 1e3, enc.weight_bytes() as f64 / 1e6, enc.work_bytes() as f64 / 1e6);
}
