//! The preprocessing port against the Python reference (MNE and SciPy filters). The fixture is not in the repository:
//! `preprocess.npz` in the directory $EEGFM_FIXTURES; without it the test prints SKIPPED and passes, unless
//! EEGFM_REQUIRE_FIXTURES=1.

use std::path::PathBuf;

use eegfm_rt::npz::read_npz;
use eegfm_rt::preprocess::condition;

/// A fixture file under $EEGFM_FIXTURES, or None (with a printed note) when the variable is unset or the file is
/// missing; EEGFM_REQUIRE_FIXTURES=1 makes a missing fixture a failure instead.
fn fixture(name: &str) -> Option<Vec<u8>> {
    let require = std::env::var("EEGFM_REQUIRE_FIXTURES").as_deref() == Ok("1");
    let Some(dir) = std::env::var_os("EEGFM_FIXTURES") else {
        if require {
            panic!("EEGFM_FIXTURES is not set");
        }
        eprintln!("SKIPPED: EEGFM_FIXTURES is not set (needs {name})");
        return None;
    };
    let p = PathBuf::from(dir).join(name);
    match std::fs::read(&p) {
        Ok(b) => Some(b),
        Err(_) => {
            if require {
                panic!("{} missing", p.display());
            }
            eprintln!("SKIPPED: {} not found", p.display());
            None
        }
    }
}

#[test]
fn condition_matches_python() {
    let Some(b) = fixture("preprocess.npz") else { return };
    let fx = read_npz(&b).unwrap();
    let n = fx["n_pre"].to_i64().unwrap()[0] as usize;
    let mut worst = 0f64;
    for k in 0..n {
        let raw = &fx[&format!("raw_{k}")];
        let (c, t) = (raw.shape[0], raw.shape[1]);
        let sf = fx[&format!("sf_{k}")].to_f32().unwrap()[0] as f64;
        let notch = fx[&format!("notch_{k}")].to_f32().unwrap()[0] as f64;
        let want = &fx[&format!("out_{k}")];
        let t0 = std::time::Instant::now();
        let (got, t2) = condition(&raw.to_f32().unwrap(), c, t, sf, notch).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(t2, want.shape[1], "case {k}: output length");
        let w = want.to_f32().unwrap();
        let (mut mx, mut ss) = (0f64, 0f64);
        for (a, b) in got.iter().zip(&w) {
            mx = mx.max((*a as f64 - *b as f64).abs());
            ss += (*b as f64).powi(2);
        }
        let rms = (ss / w.len() as f64).sqrt();
        println!("preprocess case {k}: {c} x {t} at {sf} Hz (notch {notch}) -> {t2}: max |diff| {mx:.2e} (signal rms {rms:.3}), {ms:.0} ms");
        worst = worst.max(mx);
    }
    assert!(worst < 1e-5, "preprocessing differs from Python by {worst:.3e}");
}
