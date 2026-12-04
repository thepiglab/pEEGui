//! pEEG-Flow (`PEEGFlow.embed`) against a Python reference on the same windows.
//!
//! The fixtures are not in the repository (they come from the separate exporter). They are read from the directory
//! $EEGFM_FIXTURES: `flow_fixture.npz` (reference inputs and outputs) and the bundles `flow_{f32,f16,i8}.npz`.
//! Without them each test prints SKIPPED and passes, unless EEGFM_REQUIRE_FIXTURES=1.
//!   cargo test --release -p eegfm-rt --test equivalence_flow -- --nocapture

use std::path::PathBuf;

use eegfm_rt::load::StreamLoader;
use eegfm_rt::npz::read_npz;
use eegfm_rt::{LoadOptions, Model, TraceFlow, WorkFlow};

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
    fixture(&format!("flow_{fmt}.npz"))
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
    (mx, mx / (ss / b.len() as f64).sqrt().max(1e-12), ab / (aa.sqrt() * bb.sqrt()).max(1e-30))
}

struct Case {
    x: Vec<f32>,
    ch: Vec<u32>,
    coords: Option<Vec<f32>>,
    c: usize,
    t: usize,
}

fn parse_cases(fx: &std::collections::HashMap<String, eegfm_rt::npz::View>) -> Vec<Case> {
    let mut cases = Vec::new();
    let mut k = 0;
    while let Some(xv) = fx.get(&format!("x_{k}")) {
        let (c, t) = (xv.shape[0], xv.shape[1]);
        let chv = &fx[&format!("ch_{k}")];
        let ch: Vec<u32> = chv.to_f32().unwrap().into_iter().map(|v| v as u32).collect();
        let coords = fx.get(&format!("coords_{k}")).map(|v| v.to_f32().unwrap());
        cases.push(Case { x: xv.to_f32().unwrap(), ch, coords, c, t });
        k += 1;
    }
    cases
}

fn stream_load(b: &[u8], opts: LoadOptions, chunk: usize) -> Model {
    let mut s = StreamLoader::new(opts);
    for c in b.chunks(chunk) {
        s.push(c).unwrap();
    }
    Model::from_stream(s, opts).unwrap()
}

#[test]
fn flow_embed_matches_python() {
    let _g = lock();
    eegfm_rt::par::set_threads(4);
    eegfm_rt::qgemm::set_enabled(false);
    eegfm_rt::qgemm::set_dot7(false);

    let Some(fx_bytes) = fixture("flow_fixture.npz") else {
        return;
    };
    let fx = read_npz(&fx_bytes).unwrap();
    let cases = parse_cases(&fx);
    assert!(!cases.is_empty(), "fixture has no cases");

    for (fmt, opts, dot7, max_rel_lim, min_cos_lim) in [
        ("f32", LoadOptions { f16_to_f32: false }, false, 5e-4, 0.999999),
        ("f16", LoadOptions { f16_to_f32: false }, false, 5e-3, 0.99995),
        ("f16", LoadOptions { f16_to_f32: true }, false, 5e-3, 0.99995),
        ("i8", LoadOptions { f16_to_f32: false }, false, 5e-2, 0.997),
        ("i8", LoadOptions { f16_to_f32: false }, true, 8e-2, 0.995),
    ] {
        let Some(b) = bundle(fmt) else {
            continue;
        };
        eegfm_rt::qgemm::set_enabled(dot7);
        eegfm_rt::qgemm::set_dot7(dot7);
        let enc = match Model::from_npz(&b, opts).unwrap() {
            Model::Flow(e, _) => e,
            _ => panic!("expected peeg_flow bundle"),
        };
        let label = format!("{fmt}{}{}", if opts.f16_to_f32 { "->f32" } else { "" }, if dot7 { "+dot7" } else { "" });
        println!("\n[{label}] weights {:.2} MB, {} params, d {}", enc.weight_bytes() as f64 / 1e6,
                 enc.meta.n_params, enc.meta.d_main);
        let dm = enc.meta.d_main;
        let mut work = WorkFlow::default();
        for (k, cs) in cases.iter().enumerate() {
            let mut out = vec![0f32; (cs.c + 1) * dm];
            let mut tr = TraceFlow::default();
            enc.embed_trace(&cs.x, &cs.ch, cs.coords.as_deref(), cs.t, &mut work, &mut out, Some(&mut tr)).unwrap();
            let (per, pooled) = out.split_at(cs.c * dm);
            let ref_pool = fx[&format!("pooled_{k}")].to_f32().unwrap();
            let ref_per = fx[&format!("per_channel_{k}")].to_f32().unwrap();
            let (pm, pr, pcos) = diff(pooled, &ref_pool);
            let (cm, cr, ccos) = diff(per, &ref_per);
            println!("  case {k} ({:2} x {:4}{}): pooled max {pm:.2e} (rel {pr:.2e}, cos {pcos:.7}) | per_ch max {cm:.2e} (rel {cr:.2e}, cos {ccos:.7})",
                     cs.c, cs.t, if cs.coords.is_some() { ", coords" } else { "" });
            assert!(pcos >= min_cos_lim && ccos >= min_cos_lim,
                    "[{label}] case {k} cosine too low: pooled={pcos}, per_ch={ccos}");
            if fmt == "f32" {
                assert!(pr <= max_rel_lim && cr <= max_rel_lim,
                        "[{label}] case {k} rel err too high: pooled={pr}, per_ch={cr}");
            }
        }
    }
    eegfm_rt::qgemm::set_enabled(false);
    eegfm_rt::qgemm::set_dot7(false);
}

#[test]
fn flow_threads_and_stream_are_identical() {
    let _g = lock();
    eegfm_rt::qgemm::set_enabled(false);
    eegfm_rt::qgemm::set_dot7(false);
    let Some(b) = bundle("f32") else {
        return;
    };
    let mut m1 = Model::from_npz(&b, LoadOptions::default()).unwrap();
    let mut ms = stream_load(&b, LoadOptions::default(), 65536);
    let (c, t) = (6, 253);
    let x: Vec<f32> = (0..c * t).map(|i| ((i as f32) * 0.037).sin() * 0.4).collect();
    let ch: Vec<u32> = (1..=c as u32).collect();
    let dm = m1.d_model();
    let mut out1 = vec![0f32; (c + 1) * dm];
    let mut out4 = vec![0f32; (c + 1) * dm];
    let mut outs = vec![0f32; (c + 1) * dm];

    eegfm_rt::par::set_threads(1);
    m1.embed(&x, &ch, t, &mut out1).unwrap();
    eegfm_rt::par::set_threads(4);
    m1.embed(&x, &ch, t, &mut out4).unwrap();
    ms.embed(&x, &ch, t, &mut outs).unwrap();

    let (m_th, _, cos_th) = diff(&out1, &out4);
    let (m_st, _, cos_st) = diff(&out4, &outs);
    println!("threads max diff {m_th:.2e} (cos {cos_th:.7}), stream max diff {m_st:.2e} (cos {cos_st:.7})");
    assert!(m_th < 1e-5, "multi-thread drift {m_th}");
    assert_eq!(out4, outs, "stream load must match whole-file load bit-for-bit");
}
