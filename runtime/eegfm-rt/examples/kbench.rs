//! The matrix multiply alone (one thread): GFLOP/s for the Transformer's shapes, each weight format.
//!   cargo run --release -p eegfm-rt --example kbench [m=608]
use std::time::Instant;

use eegfm_rt::kernels::Linear;

fn main() {
    let m: usize = std::env::args().find_map(|s| s.strip_prefix("m=").and_then(|v| v.parse().ok())).unwrap_or(608);
    for &(k, n, name) in &[(768usize, 2304usize, "qkv"), (768, 768, "proj"), (768, 4096, "mlp.up"), (2048, 768, "mlp.down")] {
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 500.0).collect();
        let q: Vec<i8> = (0..n * k).map(|i| ((i * 37 % 101) as i32 - 50) as i8).collect();
        let h: Vec<u16> = vec![0x2e66; n * k];
        let sc = vec![0.01f32; n];
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 13 % 29) as f32 - 14.0) / 7.0).collect();
        let mut y = vec![0f32; m * n];
        let mut tmp = Vec::new();
        let mut line = format!("{name:9} m={m} k={k} n={n}:");
        for (fmt, lin) in [("f32", Linear::from_f32(&w, None, n, k)), ("f16", Linear::from_f16(&h, None, n, k)),
                           ("i8", Linear::from_i8(&q, &sc, None, n, k))] {
            lin.forward(&x, k, m, &mut y, n, false, &mut tmp);
            let reps = 5;
            let t = Instant::now();
            for _ in 0..reps {
                lin.forward(&x, k, m, &mut y, n, false, &mut tmp);
            }
            let s = t.elapsed().as_secs_f64() / reps as f64;
            line += &format!("  {fmt} {:.1} GFLOP/s", 2.0 * (m * n * k) as f64 / s / 1e9);
        }
        println!("{line}");
    }
}
