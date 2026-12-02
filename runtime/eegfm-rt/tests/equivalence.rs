//! V1 (`EEGHNet.embed`) against a Python reference on the same windows.
//!
//! The fixtures are not in the repository (they come from the separate exporter). They are read from the directory
//! $EEGFM_FIXTURES: `v1_fixture.npz` (reference inputs and outputs) and the bundles `v1_{f32,f16,i8}.npz`. Without
//! them each test prints SKIPPED and passes, unless EEGFM_REQUIRE_FIXTURES=1. Run with
//! `cargo test --release -p eegfm-rt -- --nocapture` to see the table of differences.

use std::path::PathBuf;

use eegfm_rt::npz::read_npz;
use eegfm_rt::{Encoder, LoadOptions, Trace, Work};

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

fn bundle(fmt: &str) -> Option<Vec<u8>> {
    fixture(&format!("v1_{fmt}.npz"))
}

/// (max |a - b|, max |a - b| / rms(b), cosine of the flattened arrays)
fn diff(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    assert_eq!(a.len(), b.len());
    let (mut mx, mut ss, mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        assert!(x.is_finite(), "non-finite output");
        let (x, y) = (x as f64, y as f64);
        mx = mx.max((x - y).abs());
        ss += y * y;
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    let rms = (ss / b.len() as f64).sqrt();
    (mx, mx / rms, ab / (aa.sqrt() * bb.sqrt()))
}

struct Case {
    x: Vec<f32>,
    ch: Vec<u32>,
    c: usize,
    t: usize,
}

fn run_format(fmt: &str, opts: LoadOptions, fx: &std::collections::HashMap<String, eegfm_rt::npz::View>,
              cases: &[Case]) -> (f64, f64) {
    let Some(b) = bundle(fmt) else { return (0.0, 0.0) };
    let t0 = std::time::Instant::now();
    let enc = Encoder::from_npz(&b, opts).unwrap();
    drop(b);
    let label = if opts.f16_to_f32 { format!("{fmt}->f32") } else { fmt.to_string() };
    println!("\n[{label}] loaded in {:.0} ms, weights {:.1} MB, {} params", t0.elapsed().as_secs_f64() * 1e3,
             enc.weight_bytes() as f64 / 1e6, enc.meta.n_params);
    let dm = enc.meta.d_main;
    let mut work = Work::default();
    let (mut worst_own, mut worst_f32) = (0f64, 0f64);
    for (k, cs) in cases.iter().enumerate() {
        let mut out = vec![0f32; (cs.c + 1) * dm];
        let mut tr = Trace::default();
        enc.embed_trace(&cs.x, &cs.ch, cs.t, &mut work, &mut out, Some(&mut tr)).unwrap();
        let (per, pooled) = out.split_at(cs.c * dm);
        let g = |key: &str| fx[&format!("{key}_{k}")].to_f32().unwrap();
        let mut line = format!("case {k} ({:2} x {:4}):", cs.c, cs.t);
        let refs: Vec<(&str, String)> = if fmt == "f32" {
            vec![("vs py-f32", String::new())]
        } else {
            vec![("vs py-f32", String::new()), ("vs py-deq", format!("_{fmt}"))]
        };
        for (name, tag) in refs {
            let (pm, pr, pc) = diff(pooled, &g(&format!("pooled{tag}")));
            let (cm, cr, cc) = diff(per, &g(&format!("per_channel{tag}")));
            line += &format!("  {name}: pooled max {pm:.2e} (rel {pr:.1e}, cos {pc:.7}) per_ch max {cm:.2e} (rel {cr:.1e}, cos {cc:.7})");
            if tag.is_empty() {
                worst_f32 = worst_f32.max(pm).max(cm);
            }
            if fmt == "f32" || !tag.is_empty() {
                worst_own = worst_own.max(pm).max(cm);
            }
        }
        if fmt == "f32" {
            let (e, _, _) = diff(&tr.enc, &g("enc"));
            let (t, _, _) = diff(&tr.tok, &g("tok"));
            let (b0, _, _) = diff(&tr.blk0, &g("blk0"));
            line += &format!("  [enc {e:.1e}, tok {t:.1e}, blk0 {b0:.1e}]");
        }
        println!("{line}");
    }
    println!("[{label}] worst max abs diff: against its own Python weights {worst_own:.2e}, against Python f32 {worst_f32:.2e}");
    (worst_own, worst_f32)
}

#[test]
fn embed_matches_python() {
    let Some(fb) = fixture("v1_fixture.npz") else { return };
    let fx = read_npz(&fb).unwrap();
    let n = fx["n_cases"].to_i64().unwrap()[0] as usize;
    let cases: Vec<Case> = (0..n)
        .map(|k| {
            let xv = &fx[&format!("x_{k}")];
            Case {
                x: xv.to_f32().unwrap(),
                ch: fx[&format!("ch_{k}")].to_i64().unwrap().iter().map(|&v| v as u32).collect(),
                c: xv.shape[0],
                t: xv.shape[1],
            }
        })
        .collect();
    let (own, _) = run_format("f32", LoadOptions::default(), &fx, &cases);
    assert!(own <= 1e-3, "f32: max abs diff {own:.3e} > 1e-3");
    for (fmt, o) in [("f16", false), ("f16", true), ("i8", false)] {
        let (own, _) = run_format(fmt, LoadOptions { f16_to_f32: o }, &fx, &cases);
        assert!(own <= 1e-3, "{fmt}: max abs diff against the dequantised-weight Python reference {own:.3e} > 1e-3");
    }
}

#[test]
fn reuses_work_across_shapes() {
    // shape changes and repeats give identical results (buffers resized and reused)
    let Some(b) = bundle("i8") else { return };
    let enc = Encoder::from_npz(&b, LoadOptions::default()).unwrap();
    let dm = enc.meta.d_main;
    let mut work = Work::default();
    let mk = |c: usize, t: usize| -> Vec<f32> { (0..c * t).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.3).collect() };
    let (xa, xb) = (mk(3, 400), mk(5, 130));
    let (cha, chb): (Vec<u32>, Vec<u32>) = ((1..4).collect(), (5..10).collect());
    let mut a1 = vec![0f32; 4 * dm];
    let mut a2 = a1.clone();
    let mut b1 = vec![0f32; 6 * dm];
    enc.embed(&xa, &cha, 400, &mut work, &mut a1).unwrap();
    enc.embed(&xb, &chb, 130, &mut work, &mut b1).unwrap();
    enc.embed(&xa, &cha, 400, &mut work, &mut a2).unwrap();
    assert_eq!(a1, a2);
    assert!(enc.embed(&xa, &cha, 3, &mut work, &mut a1).is_err());
    assert!(enc.embed(&xa, &[1, 2, 999], 400, &mut work, &mut a1).is_err());
}

#[test]
fn threads_are_bit_identical() {
    // the thread pool splits output panels, heads, channels and rows: every element is computed as on one thread
    let Some(b) = bundle("i8") else { return };
    let enc = Encoder::from_npz(&b, LoadOptions::default()).unwrap();
    let dm = enc.meta.d_main;
    let (c, t) = (7, 1000);
    let x: Vec<f32> = (0..c * t).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.3).collect();
    let ch: Vec<u32> = (1..=c as u32).collect();
    let mut one = vec![0f32; (c + 1) * dm];
    let mut many = one.clone();
    eegfm_rt::par::set_threads(1);
    enc.embed(&x, &ch, t, &mut Work::default(), &mut one).unwrap();
    eegfm_rt::par::set_threads(4);
    enc.embed(&x, &ch, t, &mut Work::default(), &mut many).unwrap();
    eegfm_rt::par::set_threads(1);
    assert_eq!(one, many);
}
