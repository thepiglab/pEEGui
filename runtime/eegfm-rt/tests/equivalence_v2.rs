//! V2 (`EEGV2.embed`) against a Python reference (a tiny random V2 model) on the same windows.
//!
//! The fixtures are not in the repository (they come from the separate exporter). They are read from the directory
//! $EEGFM_FIXTURES: `v2_fixture.npz` (reference inputs, outputs and intermediates), the bundles
//! `v2_{f32,f16,i8}.npz` and, for the V1 streaming test, `v1_i8.npz`. Without them each test prints SKIPPED and
//! passes, unless EEGFM_REQUIRE_FIXTURES=1.
//!   cargo test --release -p eegfm-rt --test equivalence_v2 -- --nocapture

use std::path::PathBuf;

use eegfm_rt::load::StreamLoader;
use eegfm_rt::npz::read_npz;
use eegfm_rt::{EncoderV2, LoadOptions, Model, TraceV2, WorkV2};

/// The integer-path and thread-count switches are process-wide: tests that run windows take this lock.
static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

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
    fixture(&format!("v2_{fmt}.npz"))
}

/// (max |a - b|, max |a - b| / rms(b), cosine)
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
    (mx, mx / (ss / b.len() as f64).sqrt(), ab / (aa.sqrt() * bb.sqrt()).max(1e-30))
}

struct Case {
    x: Vec<f32>,
    ch: Vec<u32>,
    coords: Option<Vec<f32>>,
    c: usize,
    t: usize,
}

fn stream_load(b: &[u8], opts: LoadOptions, chunk: usize) -> Model {
    let mut s = StreamLoader::new(opts);
    for c in b.chunks(chunk) {
        s.push(c).unwrap();
    }
    Model::from_stream(s, opts).unwrap()
}

struct Worst {
    own_rel: f64,
    cos_min: f64,
}

fn run_format(fmt: &str, opts: LoadOptions, fx: &std::collections::HashMap<String, eegfm_rt::npz::View>,
              cases: &[Case]) -> Option<Worst> {
    let b = bundle(fmt)?;
    let enc = match Model::from_npz(&b, opts).unwrap() {
        Model::V2(e, _) => e,
        _ => panic!("not a v2 bundle"),
    };
    let label = if opts.f16_to_f32 { format!("{fmt}->f32") } else { fmt.to_string() };
    println!("\n[{label}] weights {:.2} MB, {} params, d {}", enc.weight_bytes() as f64 / 1e6, enc.meta.n_params,
             enc.meta.d_main);
    let dm = enc.meta.d_main;
    let mut work = WorkV2::default();
    let mut worst = Worst { own_rel: 0.0, cos_min: 1.0 };
    for (k, cs) in cases.iter().enumerate() {
        let mut out = vec![0f32; (cs.c + 1) * dm];
        let mut tr = TraceV2::default();
        let ch = cs.ch.clone();
        enc.embed_trace(&cs.x, &ch, cs.coords.as_deref(), cs.t, &mut work, &mut out, Some(&mut tr)).unwrap();
        let (per, pooled) = out.split_at(cs.c * dm);
        let g = |key: &str| fx[&format!("{key}_{k}")].to_f32().unwrap();
        let tag = if fmt == "f32" { String::new() } else { format!("_{fmt}") };
        let (pm, pr, _) = diff(pooled, &g(&format!("pooled{tag}")));
        let (cm, cr, _) = diff(per, &g(&format!("per_channel{tag}")));
        let (_, _, cos32) = diff(pooled, &g("pooled"));
        let (fm, _, _) = diff(pooled, &g("pooled"));
        // a constant (DC-only) channel has rFFT bins of pure rounding noise, whose phase features (Re / (|X| + 1e-6))
        // differ between any two FFT implementations: such cases are only held to the cosine bound
        let ill = fx.contains_key(&format!("ill_{k}"));
        if !ill {
            worst.own_rel = worst.own_rel.max(pr).max(cr);
        }
        worst.cos_min = worst.cos_min.min(cos32);
        let mut line = format!("case {k:2} ({:2} x {:4}{}): same weights pooled max {pm:.2e} (rel {pr:.1e}) per_ch max \
                                {cm:.2e} (rel {cr:.1e}); vs f32 max {fm:.2e}, cos {cos32:.7}",
                               cs.c, cs.t, if cs.coords.is_some() { ", coords" } else if ill { ", constant ch" } else { "" });
        if fmt == "f32" {
            let parts: Vec<String> = [("stem", &tr.stem), ("tok", &tr.tok), ("blk0", &tr.blk0), ("blk1", &tr.blk1),
                                      ("z", &tr.z)]
                .iter()
                .filter(|(_, v)| !v.is_empty())
                .map(|(n, v)| format!("{n} {:.1e}", diff(v, &g(n)).1))
                .collect();
            line += &format!("  [rel {}]", parts.join(", "));
        }
        println!("{line}");
    }
    println!("[{label}] worst relative max diff vs Python with the same weights {:.2e}; min cos(pooled, Python f32) {:.7}",
             worst.own_rel, worst.cos_min);
    Some(worst)
}

fn cases(fx: &std::collections::HashMap<String, eegfm_rt::npz::View>) -> Vec<Case> {
    let n = fx["n_cases"].to_i64().unwrap()[0] as usize;
    (0..n)
        .map(|k| {
            let xv = &fx[&format!("x_{k}")];
            Case {
                x: xv.to_f32().unwrap(),
                ch: fx[&format!("ch_{k}")].to_i64().unwrap().iter().map(|&v| v as u32).collect(),
                coords: fx.get(&format!("coords_{k}")).map(|v| v.to_f32().unwrap()),
                c: xv.shape[0],
                t: xv.shape[1],
            }
        })
        .collect()
}

#[test]
fn v2_embed_matches_python() {
    let _g = lock();
    let Some(fb) = fixture("v2_fixture.npz") else { return };
    let fx = read_npz(&fb).unwrap();
    let cs = cases(&fx);
    if let Some(w) = run_format("f32", LoadOptions::default(), &fx, &cs) {
        assert!(w.own_rel <= 1e-4, "f32: relative max diff {:.3e} > 1e-4", w.own_rel);
    }
    for (fmt, o, cos) in [("f16", false, 0.999), ("f16", true, 0.999), ("i8", false, 0.99)] {
        if let Some(w) = run_format(fmt, LoadOptions { f16_to_f32: o }, &fx, &cs) {
            assert!(w.own_rel <= 1e-3, "{fmt}: relative max diff vs same-weight Python {:.3e} > 1e-3", w.own_rel);
            assert!(w.cos_min > cos, "{fmt}: cos(pooled, f32 Python) {:.6} <= {cos}", w.cos_min);
        }
    }
}

#[test]
fn v2_stream_load_is_identical() {
    let _g = lock();
    // streamed (odd chunk sizes, matrices packed on arrival) and whole-file loads give the same bits, every format
    for fmt in ["f32", "f16", "i8"] {
        let Some(b) = bundle(fmt) else { return };
        let mut a = Model::from_npz(&b, LoadOptions::default()).unwrap();
        let mut s = stream_load(&b, LoadOptions::default(), 7919);
        assert_eq!(a.arch(), "v2");
        let (c, t) = (5, 730);
        let x: Vec<f32> = (0..c * t).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.3).collect();
        let ch: Vec<u32> = (1..=c as u32).collect();
        let mut o1 = vec![0f32; (c + 1) * a.d_model()];
        let mut o2 = o1.clone();
        a.embed(&x, &ch, t, &mut o1).unwrap();
        s.embed(&x, &ch, t, &mut o2).unwrap();
        assert_eq!(o1, o2, "{fmt}");
        assert!(a.embed(&x, &ch, t + 1, &mut o1).is_err());
    }
}

#[test]
fn v2_stream_rejects_truncation() {
    let _g = lock();
    let Some(b) = bundle("i8") else { return };
    let mut s = StreamLoader::new(LoadOptions::default());
    s.push(&b[..b.len() / 2]).unwrap();
    assert!(Model::from_stream(s, LoadOptions::default()).is_err());
}

#[test]
fn v2_threads_are_bit_identical() {
    let _g = lock();
    let Some(b) = bundle("i8") else { return };
    let enc: Box<EncoderV2> = match Model::from_npz(&b, LoadOptions::default()).unwrap() {
        Model::V2(e, _) => e,
        _ => unreachable!(),
    };
    let dm = enc.meta.d_main;
    let (c, t) = (7, 1000);
    let x: Vec<f32> = (0..c * t).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.3).collect();
    let ch: Vec<u32> = (1..=c as u32).collect();
    let mut one = vec![0f32; (c + 1) * dm];
    let mut many = one.clone();
    eegfm_rt::par::set_threads(1);
    enc.embed(&x, &ch, t, &mut WorkV2::default(), &mut one).unwrap();
    eegfm_rt::par::set_threads(4);
    enc.embed(&x, &ch, t, &mut WorkV2::default(), &mut many).unwrap();
    eegfm_rt::par::set_threads(1);
    assert_eq!(one, many);
}

#[test]
fn v1_stream_load_matches_whole_file() {
    let _g = lock();
    // the V1 bundles (meta last, no matrix list) also stream
    let Some(b) = fixture("v1_i8.npz") else { return };
    let mut a = Model::from_npz(&b, LoadOptions::default()).unwrap();
    let mut s = stream_load(&b, LoadOptions::default(), 1 << 20);
    assert_eq!(s.arch(), "hnet");
    let (c, t) = (4, 400);
    let x: Vec<f32> = (0..c * t).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.3).collect();
    let ch: Vec<u32> = (1..=c as u32).collect();
    let mut o1 = vec![0f32; (c + 1) * a.d_model()];
    let mut o2 = o1.clone();
    a.embed(&x, &ch, t, &mut o1).unwrap();
    s.embed(&x, &ch, t, &mut o2).unwrap();
    assert_eq!(o1, o2);
}

#[test]
fn v2_int_path_matches_python() {
    let _g = lock();
    // the integer path (int8 weights x int16 activations; default in wasm SIMD builds) run natively by its scalar
    // kernel, against Python with the same (dequantised) weights
    let Some(fb) = fixture("v2_fixture.npz") else { return };
    let fx = read_npz(&fb).unwrap();
    let cs = cases(&fx);
    eegfm_rt::qgemm::set_enabled(true);
    let w = run_format("i8", LoadOptions::default(), &fx, &cs);
    eegfm_rt::qgemm::set_enabled(false);
    if let Some(w) = w {
        assert!(w.own_rel <= 1e-3, "int path: relative max diff vs same-weight Python {:.3e} > 1e-3", w.own_rel);
        assert!(w.cos_min > 0.99, "int path: cos {:.6}", w.cos_min);
    }
}

#[test]
fn v2_dot7_path_accuracy() {
    let _g = lock();
    // the 7-bit-activation int8 dot path (relaxed SIMD) emulated natively: how far it moves the features
    let Some(fb) = fixture("v2_fixture.npz") else { return };
    let fx = read_npz(&fb).unwrap();
    let cs = cases(&fx);
    eegfm_rt::qgemm::set_dot7(true);
    let w = run_format("i8", LoadOptions::default(), &fx, &cs);
    eegfm_rt::qgemm::set_dot7(false);
    if let Some(w) = w {
        println!("dot7: relative max diff vs same-weight Python {:.3e}, min cos to f32 {:.6}", w.own_rel, w.cos_min);
        assert!(w.cos_min > 0.99, "dot7 path: cos {:.6}", w.cos_min);
    }
}
