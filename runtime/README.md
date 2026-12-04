# EEG encoder runtime (Rust, WebAssembly)

A dependency-free Rust runtime for the lab's EEG foundation-model encoders, for native use and for the browser: V1
(`EEGHNet.embed` with fixed chunks, bundle meta `arch` "hnet" or absent) and V2 (`EEGV2.embed`, multi-scale tri-input
stem, coordinate PE, `alt_full` attention; meta `arch` "v2"). `eegfm_rt::Model` (and the WebAssembly `Encoder`) read
the architecture from the bundle, so callers need not know which one it is. No Python at run time. pEEGui's Model tab
runs it in the browser; the built files are committed in `../eegview/web/runtime/`.

| Crate | What |
|---|---|
| `eegfm-rt` | library: bundle reader (whole file or streamed), the V1 and V2 forwards, the preprocessing port, kernels |
| `eegfm-wasm` | `wasm-bindgen` bindings for the browser (builds `simd`, `base`, `relaxed` and the multi-threaded `mt`, `mt-relaxed`) |

| Not here | Where |
|---|---|
| Bundles (`.npz` weights) | made from training checkpoints by a separate exporter; published on Hugging Face with each encoder |
| Reference outputs for the equivalence tests | made by the same exporter; read from `$EEGFM_FIXTURES` (below) |

## pEEG-Flow

- **What** (`model_flow.rs`, meta `arch` "peeg_flow"): a 4-stage time-only U-Net over the raw waveform (200 -> 25 Hz)
  that keeps the electrode axis, spatial attention over electrodes from their 6D coordinates, then a Transformer at
  25 Hz; pooled to 4 Hz tokens, per channel and overall. Convolutions run as contiguous matrix taps (no im2col).
- **Native only** (`qgemm_opt.rs`): fused 7-bit integer kernels (NEON `sdot`; AVX-512 VNNI with `--features avx512`).
  The WebAssembly builds do not include them and run pEEG-Flow on the shared float and integer kernels.
- **Numerics** (the 6M encoder, 3 windows; WebAssembly `simd` / `base` / `relaxed` against Python): pooled and
  per-channel cosine 1.0000000 (f32), 0.9999999 (f16), 0.99996 (int8), 0.9999 (int8 + 7-bit path).

## V2 (EEGV2)

- **Bundles**: the exporter refuses any V2 configuration the runtime does not implement. V2 bundles hold every `stem.*` tensor, `ch_pe.fc1/fc2/unk`, the Transformer and its
  final norm, plus torch-computed tables: the two normalised Hann windows, the PE frequencies, `coord_table` [V, 6]
  (`channel_coords()`), `pe_table` [V, D] (the PE of every vocabulary channel) and `rope_inv`. `meta` (written first,
  so a stream knows the layout before the weights) has `arch: "v2"`, every dimension and flag the forward reads
  (patch / sub-patch samples, input mode and clip, tri / dual input and knee, conv kernel / stride / padding, group
  norm groups and eps, LayerNorm eps, FFT bins, amplitude scale and phase eps, z-score eps and clip, attention
  pattern, RoPE base, token time scale and offset, PE frequencies and hidden width, RMSNorm eps), the channel
  vocabulary, parameter counts and the list of matrices. Only `multiscale_stem=true`, `quadtok=false`, `attn=mha`,
  `norm=pre`, `main_loops=1`, SwiGLU with QK-norm are implemented; the exporter refuses anything else. Matrices
  reduced in f16 / i8: the Transformer's qkv, proj, up, down (99 % of the weights); the stem and PE stay float32.
- **Forward** (`model_v2.rs`): what the reference PyTorch model's `EEGV2.embed(x, ch)["pooled"]` returns (no
  `ch_coords`: the coordinates are `coord_table[ch]`). Clamp to +-`input_clip`; T < P zero-padded to one patch, otherwise samples past
  the last whole 100-sample patch dropped; per macro patch the coarse branch (Hann rFFT features, LayerNorm, Linear,
  GELU, Linear, + slow-wave Linear of [mean, mean, std, std] of the halves); per 50-sample half the fine branch
  ([x, 0.3 asinh(x / 0.3), clamp(z-score, +-6)] -> conv k9 s2 p4 -> GroupNorm(8) -> GELU -> conv k5 s2 p2 -> GroupNorm
  -> GELU -> adaptive avg / max pool to 4 -> Linear; Hann rFFT features -> LayerNorm -> Linear -> GELU -> Linear;
  fine_fuse + GELU); fuse([fine | coarse]) + RMSNorm -> 2 tokens per patch, channel-major; + `pe_table[ch]`; pre-norm
  blocks with QK-norm and RoPE at token-centre times (s + 0.5) * 5 (50-ms units), layer i attending within the
  token's channel when i is even and over all tokens when odd (`alt_full`); final RMSNorm; mean over each channel's
  tokens, then over channels. The rFFT is a direct DFT in f64 (41 and 21 bins of 100- and 50-sample windows; ~0.1 %
  of the work); convolutions are im2col + the matrix kernel; GELU is the exact (erf) one. `embed_coords` takes explicit
  [C, 6] coordinates through the PE network instead (for montages outside the vocabulary).
- **Numerics** (tiny random V2 with the V2.9-XL flags, d 128, 4 layers; 11 cases: 19 x 2000 x 3, 16 x 2000, 4 x 6000,
  64 x 800, 19 x 1000, 19 x 999, 1 x 64, 3 x 250 with an all-zero and a constant channel, 19 x 1000 with explicit
  coordinates): max |Rust - Python| / rms 6.4e-6 (f32, f16, i8 against Python with the same weights; native, wasm
  simd / base / relaxed / mt identical within 1e-5, mt bit-identical to its single-thread build); intermediates
  (stem, PE'd tokens, blocks 0 and 1, final norm) within 5e-5 relative. One exception, flagged in the fixture: a
  constant non-zero channel, whose rFFT bins are rounding noise; the phase features Re / (|X| + 1e-6) of noise differ
  between any two FFT implementations (3.6e-3 relative on that case, pooled cosine 0.999999). The integer path
  (below) adds 1e-4.
- **Streamed loading** (`load.rs`, `npz::StreamReader`, `sha256.rs`): the bundle is pushed chunk by chunk as it
  downloads; each `.npy` member is parsed as soon as it is complete, matrices listed in the meta are packed into
  kernel panels on arrival and their bytes freed, and SHA-256 is computed on the way. Wasm memory then peaks at about
  the packed weights plus one member (V2-XL int8 ~370 MB, f16 ~650 MB with 8 threads) instead of archive + weights.
  V1 bundles stream too (meta last: packed at the end, still without a second copy of the archive in JavaScript).
- **Integer path for int8 weights** (`qgemm.rs`): each input row quantised to int16 (15 bits, per-row scale), int8
  panels widened to int16 pairs one slice at a time, `i32x4.dot_i16x8_s` with int32 sums per 512-deep block (no
  overflow), then scaled to f32. Default in the plain `simd` / `mt` builds, off in the relaxed builds;
  `set_int8_path(on)` switches it. Which is faster depends on the CPU: in V8 on x86 (`pmaddwd`) the int16 path was
  ~2.5x the float kernel; on ARM (V8 lowers the dot to three NEON instructions) the float kernel, with FMA, wins. The
  page's worker therefore races them at load (`bench_gemm`, ~0.2 s) together with the register-tile rows (2 to 4;
  `set_tile_rows`), and keeps the faster.
- **7-bit int8 dot path** (`qgemm.rs`, `set_dot7(true)`, opt-in per bundle with `"dot7": true` in the page's
  registry, `eegview/web/js/predict-registry.js`): activations quantised to 7 bits, unsigned with zero point 64, one scale per 64 depths (so an outlier
  dimension coarsens only its own group); int8 weights repacked in groups of 4 depths; `i32x4.relaxed_dot_i8x16_i7x16_add_s`
  (relaxed SIMD; one `sdot` per 16 multiply-adds on ARM; deterministic since the 7-bit operand is never negative);
  per group the zero point is removed with the weights' column sums and the int32 sums are scaled into float32
  accumulators. `set_dot7_roles(mask)` limits it to some matrices (1 qkv, 2 proj, 4 MLP up, 8 MLP down). It moves the
  features more than the other paths (tiny V2: pooled cosine to f32 0.99993 vs 0.99998 for int8 weights alone), so
  each encoder's bundle is marked only after its features on example windows, with dot7 on, match the Python
  reference.
- **Relaxed-SIMD builds** (`relaxed`, `mt-relaxed`): the float kernel uses `f32x4.relaxed_madd` (one fused
  multiply-add where the CPU has it: ARM, x86 with FMA). The page validates a tiny relaxed-SIMD module and falls back
  to `simd` / `mt` (Safari without relaxed SIMD).

- **Speed** (one 19 x 2000 window = 760 tokens; V2.9-XL 446 GFLOP, 110M 143 GFLOP; random weights at the real sizes,
  int8 bundle unless noted; ms per window):

| Runtime | XL 1 thread | XL 4 / 8 / 16 threads | 110M 1 thread | 110M 4 / 8 / 16 threads |
|---|---|---|---|---|
| Native NEON, Apple M1 Max (loaded laptop) | 6565 | – / 1220 / – | 2078 | – / 376 / – |
| Native AVX2 + FMA, a 32-core x86 server CPU | 4611 | 1650 / 1486 / 1547 | 1543 | 845 / 818 / 580 |
| wasm `simd` / `mt` float kernel (before), M1, Node 25 | 13312 | – / 2264 / – | 4805 | – / 801 / – |
| wasm `relaxed` / `mt-relaxed` FMA, M1 | 9762 | 2501 / 1870 / – | 3535 | 1064 / 878 / – |
| wasm 7-bit int8 dot (`dot7`), M1 | 5632 | 1485 / 1096 / – | 2433 | 907 / 546 / – |
| wasm `simd` / `mt` float kernel, a 64-core x86 server CPU, Node 22 | 22910 | 7007 / 4140 / 2327 | 9249 | 2736 / 1535 / 979 |
| wasm int16 dot path, the same 64-core CPU | 12952 | 3936 / 2439 / 1416 | 4630 | 1361 / 802 / 545 |
| wasm `mt-relaxed` FMA, the same 64-core CPU | 19546 | 10462 / 5704 / 3229 | 6356 | 3459 / 1877 / 1138 |

  The M1 numbers were taken on a busy laptop (load average 11 to 16), so they are pessimistic; the f16 bundles run as
  fast as int8 on the float kernels. Memory (wasm, streamed load, 8 threads): XL int8 ~370 MB, f16 ~650 MB; 110M int8
  ~150 MB, f16 ~240 MB.

## What is implemented (V1)

- **Bundles** (from the exporter): only the tensors `embed` reads with fixed chunks (stem, conv encoder and
  its norm, `to_main`, `ch_main`, the 12 Transformer blocks, the final norm), in torch names and layouts, plus
  `dur_table` (the duration embedding `dur(fourier(log L))` for chunk lengths 1..16, computed by torch), `rope_inv`
  (RoPE inverse frequencies, computed by torch) and a JSON `meta` (dimensions, norm eps, channel vocabulary, parameter
  counts, weight format, list of quantised tensors). Not exported: `mask_emb`, `ch_enc` (`router_channel_emb` is
  false), router, predictor, decoder side, head. Formats:
  - `f32`: everything float32.
  - `f16`: the matrices float16.
  - `i8`: the matrices int8, symmetric per output row (scale = max |w| / 127, float32 scales `<name>.scale`).
  - Matrices (reduced in f16 / i8): `encoder.blocks.*.{up,down}.weight`, `to_main.weight`,
    `main.blocks.*.attn.{qkv,proj}.weight`, `main.blocks.*.mlp.{up,down}.weight`. Always float32: `stem.weight`
    (4 inputs), depthwise conv weights, all biases, all RMSNorm weights (including the q / k norms), `ch_main.weight`
    (embedding), `dur_table`, `rope_inv`.
- **Bundle reader** (`npz.rs`): stored zip members with zip64 extras, `.npy` float32 / float16 / int8 / int64 and the
  JSON string; weights are packed straight from the archive bytes, which can be dropped after loading.
- **Forward** (`model.rs`), as the reference PyTorch model computes it in float32 on CPU: asinh(x / 0.1),
  frames of 4 samples (trailing samples dropped), stem, four ConvNeXt blocks (dilations 1, 2, 4, 1; depthwise
  'same' conv as a sum of shifted copies, RMSNorm, gated SiLU MLP, residual), RMSNorm, chunks of 16 frames (the last
  one shorter) mean-pooled through a cumulative sum accumulated in float64 (as torch's CPU cumsum), `to_main` +
  channel embedding + duration embedding, tokens of all channels (channel-major), 12 pre-norm blocks (RMSNorm, qkv,
  RMSNorm on q and k per head, RoPE on chunk centres in frames, full softmax attention, proj; RMSNorm, SwiGLU MLP),
  final RMSNorm, mean over each channel's chunks, mean over channels. RMSNorm eps is `torch.finfo(float32).eps`
  (`nn.RMSNorm(eps=None)`). Any C (1 to 64 and beyond; channel ids index the 95-name vocabulary) and any T >= 4.
  Working buffers live in a `Work`, allocated on the first window of a (C, T) shape and reused; nothing is
  allocated per window while the shape stays (the MLP runs in blocks of 384 rows, attention in blocks of 120
  queries, so memory grows linearly in tokens except the 120 x tokens score block).
- **Kernels** (`kernels.rs`): weights packed once into 16-column panels; the multiply walks blocks of 384 rows x 512
  depths and keeps 5 x 16 (aarch64, NEON fused multiply-add) or 4 x 16 (wasm32 SIMD128 mul + add; scalar
  elsewhere) sums in registers. float16 and int8 weights keep that layout in their own type (2 and 1 bytes per
  weight in memory) and are converted to f32 one panel slice (<= 512 x 16) at a time, just before the slice is used
  for up to 384 rows, so the conversion costs well under 1 % (the int8 per-row scale is folded into that conversion).
  `LoadOptions { f16_to_f32: true }` converts f16 matrices at load instead (twice the memory, same speed within 2 %).
  Attention is per head: K^T and V packed into panels, then for each block of 120 queries S = Q K^T, row softmax,
  O = P V with the same kernel. Optional `accelerate` feature (macOS): float32 matrix multiplies and attention through
  Apple Accelerate's `cblas_sgemm` (the AMX matrix unit); f16-kept and int8 weights still use the NEON kernel.
- **Preprocessing** (`preprocess.rs`), a port of the reference Python conditioning: MNE's notch FIR (band-stop at the
  mains frequency and harmonics below sfreq / 2 - 1, widths f / 200, 0.5 Hz transitions), MNE's `filter_data`
  0.3-75 Hz FIR (high-pass only when 75 >= sfreq / 2 - 1), both designed exactly as MNE's `_firwin_design` with
  scipy's `firwin` (Hamming), zero phase with `reflect_limited` padding; `scipy.signal.resample_poly` to 200 Hz with
  `Fraction(200 / sfreq).limit_denominator(1000)` (Kaiser beta 5 design, scipy's padding and trimming); / 100, clip
  +-20. Everything in float64; MNE's overlap-add FFT filtering is done as a direct convolution of the same padded
  signal (same result up to float64 rounding).

### Numerics

Max |Rust - Python| over the 9 fixture cases (19 x 2000 x 3, 16 x 2000 bipolar, 4 x 6000, 64 x 800, 19 x 1000,
19 x 999, 1 x 64), pooled and per-channel features (typical magnitude, rms, ~0.7 to 1.3):

| Weights | vs Python, same weights | vs Python float32 | 1 - cos(pooled) vs float32 |
|---|---|---|---|
| f32 (NEON, wasm SIMD, wasm base) | 4.8e-6 native, 5.7e-6 wasm | same | < 1e-10 |
| f32, `accelerate` | 2.4e-5 | same | |
| f16 (kept or converted) | 4.8e-6 native, 6.7e-6 wasm | 2.2e-3 | max 1.2e-7 |
| i8 | 3.8e-6 native, 5.7e-6 wasm | 7.5e-2 | max 5.2e-5 (min per-channel cos 0.99994) |

"Same weights": Python run with the bundle's f16 / i8 weights dequantised back to float32 and loaded into the net,
so that column is implementation error alone; the next is quantisation error. Intermediates (encoder output,
Transformer input, first block output) agree to 3e-5, 4e-5 and 1.6e-4. Preprocessing matches `condition` to 0 (all
float32 outputs identical) at 256, 250 and 512 Hz and to 3.5e-15 at 200 Hz, natively and in wasm.

### Speed and memory (19 x 2000 window, 608 tokens, 124.5 GFLOP; Apple M1 Max)

| Runtime | f32 | f16 | i8 | Memory |
|---|---|---|---|---|
| PyTorch 2.15 CPU, 1 thread / 8 threads | 254 / 176 ms | | | (Accelerate / AMX) |
| Rust native, NEON kernels | 1492 ms (83 GFLOP/s) | 1520 ms kept f16, 1493 ms converted | 1593 ms | weights 342 / 171 / 86 MB, work 24 MB |
| Rust native, `accelerate` feature | 199 ms | 199 ms converted | 1412 ms (NEON) | |
| Rust native, NEON, 2 / 4 / 8 threads | | | 753 / 392 / 232 ms | |
| wasm SIMD128 (Node 25 / V8) | 3201 ms (39 GFLOP/s) | 3265 ms | 3293 ms | wasm memory 748 / 376 / 174 MB |
| wasm base (no SIMD) | 18.4 s | 18.4 s | 18.4 s | same |
| wasm mt, Node worker_threads, 1 / 2 / 4 / 8 threads | 3182 / 1605 / 824 / 480 ms | 3231 / 1641 / 840 / 497 ms | 3246 / 1640 / 842 / 482 ms | 763 / 391 / 189 MB (1 GiB cap) |
| wasm mt, Chromium (COOP / COEP headers), 1 / 2 / 4 / 8 threads | | 3164 / 1626 / 828 / 474 ms | 3182 / 1615 / 829 / 470 ms | 415 MB (f16 after i8) / 189 MB |

Rows without a thread count run on one thread. The mt build at 1 thread is as fast as `simd` and its outputs are
bit-identical to it at any thread count. With 8 threads it reaches 260 GFLOP/s, 6.7x one thread (the M1 Max has 8
performance cores; threads beyond them land on efficiency cores). PyTorch's 254 ms comes from Apple's AMX matrix unit,
which wasm cannot reach.

The matrix multiply alone reaches 85 to 91 GFLOP/s natively (about 85 % of one M1 performance core's NEON peak of
~103 GFLOP/s). wasm memory includes the copy of the bundle bytes JavaScript passes in (linear memory never shrinks),
so it is about bundle + packed weights. Preprocessing (direct convolution) takes 0.65 s for 19 x 30 s at 256 Hz,
natively and in wasm.

### Multi-threaded wasm (`mt` build)

- **Pool** (`eegfm-rt/src/par.rs`), hand-rolled instead of wasm-bindgen-rayon (no JS bundler glue, the same code under
  Node worker_threads and browser Web Workers, nothing allocated per job): `par_for(n, f)` publishes a job in one
  64-bit atomic word (generation | task count | next task); the calling thread and the pool threads claim tasks by
  compare-and-swap, so a thread that wakes late can never claim a task of a newer job. Pool threads spin briefly
  between jobs, then sleep in `memory.atomic.wait32`; the calling thread only spins, so it may also be a page's
  main thread (pEEGui calls from its own worker anyway). `set_threads(n)` limits the threads used (extra pool
  threads sleep through jobs).
- **What runs in parallel** (every task writes disjoint output, so results are bit-identical to one thread):
  every Transformer matrix multiply split over its 16-column output panels (about 3 tasks per thread, at least 2
  panels each; f16 / int8 panels converted in each thread's own buffer), attention over the 12 heads (each with its
  own K / V panels and score block), the conv encoder over channels (each channel's whole encoder in one task), the
  RMSNorms, q / k norm + RoPE and the SwiGLU gate over row blocks. Per-thread buffers live in thread-local
  `scratch` (grown once). Native builds use the same code with scoped std threads (`par::set_threads(n)`, the
  bench's `threads=n`), for tests: `threads_are_bit_identical` checks 1 vs 4 threads exactly.
- **Build**: nightly Rust pinned in `mt/rust-toolchain.toml` (nightly-2026-11-01, with rust-src; `build-wasm.sh` runs
  cargo from that directory for `mt` only), std rebuilt with `-Z build-std=panic_abort,std` and
  `+atomics,+bulk-memory,+mutable-globals,+simd128`, linked with an imported shared memory of at most 1 GiB
  (16384 pages). Why 1 GiB: f16 needs about 390 MB and f32 about 765 MB (bundle copy + packed weights + per-thread
  stacks and scratch), so 1 GiB holds every format; a shared memory reserves its maximum up front, and mobile
  Safari has refused large maxima (2 to 4 GB), so the cap stays as low as the f32 bundle allows. (With the
  streamed load the V2.9-XL encoders need ~370 MB as int8 and ~650 MB as f16 at 8 threads, so both fit; their f32
  bundle, 1.1 GB, does not, and is not offered.) `mt-relaxed` is the same build with relaxed SIMD. The pool's worker
  script is `eegfm-wasm/js/pool.js`, emitted by wasm-bindgen as a snippet of the package.
- **Requirements**: `crossOriginIsolated` (SharedArrayBuffer): COOP `same-origin` + COEP `require-corp` headers,
  which pEEGui's server sends on every reply. Module workers (all current browsers; nested workers when started from
  a worker: Chrome, Firefox, Safari 15.5+; pEEGui starts the pool's workers from the page for its worker).

## Build and test

Needs a Rust toolchain from rustup (the wasm build needs the `wasm32-unknown-unknown` target).

```bash
cd runtime && cargo test --release -- --nocapture
```

The unit tests run anywhere. The equivalence tests (`eegfm-rt/tests/equivalence.rs` for V1, `equivalence_v2.rs` for
V2, `equivalence_flow.rs` for pEEG-Flow, `preprocess.rs`) compare against Python reference outputs that are not in this repository: they read them from
the directory `$EEGFM_FIXTURES`, and without it each prints `SKIPPED` and passes (`EEGFM_REQUIRE_FIXTURES=1` makes
that a failure).

| File in `$EEGFM_FIXTURES` | Used by |
|---|---|
| `v1_fixture.npz`, `v1_{f32,f16,i8}.npz` | V1: every format (f16 kept and converted at load) against Python with the same weights, to 1e-3 (actual ~5e-6) |
| `v2_fixture.npz`, `v2_{f32,f16,i8}.npz` | V2 (a tiny random model): every format, streamed against whole-file loading, a truncated stream, 1 vs 4 threads, the integer and 7-bit paths |
| `flow_fixture.npz`, `flow_{f32,f16,i8}.npz` | pEEG-Flow: every format against Python, streamed against whole-file loading, 1 vs 4 threads |
| `preprocess.npz` | the preprocessing port against MNE and SciPy |

Benchmarks (one thread unless `threads=n`; any bundle, e.g. one downloaded from Hugging Face):

```bash
cargo run --release -p eegfm-rt --example bench -- BUNDLE.npz [n=5] [c=19] [t=2000] [f16_to_f32=1] [threads=n]
    [profile=1] [int8=1]                       # either architecture; profile=1: time per phase (V2)
cargo run --release -p eegfm-rt --example kbench [m=608]                # the matrix multiply alone
cargo run --release -p eegfm-rt --features accelerate --example bench -- BUNDLE.npz   # macOS, Apple Accelerate
```

WebAssembly: `build-wasm.sh` writes the five builds into `../eegview/web/runtime/<build>/` and the list of their
files with SHA-256 into `../eegview/web/runtime/SHA256SUMS`, which pEEGui's server checks before serving them. Needs
the `wasm-bindgen` CLI of the version pinned in `eegfm-wasm/Cargo.toml` (0.2.108; the script checks), rustup (`mt`
installs its pinned nightly from `mt/rust-toolchain.toml`) and `wasm-opt` (binaryen; without it the builds are
larger and differ from the committed ones). Source paths are remapped, so the output is byte-for-byte the same from
any checkout with the same toolchains.

```bash
./runtime/build-wasm.sh [simd] [base] [mt] [relaxed] [mt-relaxed]    # default: all five
```

## JavaScript API

```js
import init, { Encoder, Loader, preprocess, simd, wasm_memory_bytes } from "/runtime/simd/eegfm_wasm.js";
await init();
const enc = new Encoder(bundleBytes);          // Uint8Array of the .npz; Encoder.with_options(bytes, true) converts f16 to f32
// or streamed (what the page does): wasm memory ~ packed weights, SHA-256 on the way
const ld = new Loader(); for (const chunk of chunks) ld.push(chunk); ld.sha256(); const enc2 = ld.finish();
enc.arch;                                      // "hnet" (V1) or "v2"
enc.d_model; enc.depth;                        // 768, 12 (V1); 1280, 14 (V2.9-XL)
enc.n_params;                                  // parameters of the embedding path
enc.format;                                    // "f32" | "f16" | "i8"
enc.channel_names();                           // string[95]: the vocabulary, ids are indices ("<unk>" = 0, "FP1" = 1, ...)
const out = enc.embed(x, ch, T);               // x Float32Array C*T row-major (preprocessed), ch Int32Array C
// out: Float32Array (C + 1) * d_model: per-channel rows, then the pooled row
enc.embed_coords(x, coords, T);                // V2: explicit electrode coordinates Float32Array C*6 instead of ids
enc.memory_bytes();                            // packed weights + working buffers of the last shape
enc.flops(C, T); enc.meta_json(); enc.free();
const y = preprocess(rawMicrovolts, C, T, sfreq, 60);  // Float32Array C*T' at 200 Hz, units of 100 uV (T' = y.length / C)
simd(); relaxed(); wasm_memory_bytes();        // build uses SIMD / relaxed SIMD; linear memory size (only grows)
set_int8_path(on); int8_path();                // integer path for int8 matrices (default: on in simd / mt)
// multi-threaded builds (mt, mt-relaxed) only; present but inert in the others:
await initThreadPool(n);                       // start n pool workers (Promise); the calling thread is one more
thread_count(); set_threads(k); threaded();    // threads in use, limit to k, true in the mt build
```

## Use from Rust

```rust
use eegfm_rt::{Encoder, LoadOptions, Work};
let enc = Encoder::from_npz(&std::fs::read("bundle.npz")?, LoadOptions::default())?;
let mut work = Work::default();
let mut out = vec![0f32; (c + 1) * enc.meta.d_main];
enc.embed(&x, &ch, t, &mut work, &mut out)?;   // per_channel rows, then pooled
let (y, t2) = eegfm_rt::preprocess::condition(&raw_uv, c, t, sfreq, 60.0)?;
```

## In pEEGui

`eegview/web/js/predict-worker.js` picks the build: `mt-relaxed` when the page is cross-origin isolated and the
browser validates a relaxed-SIMD probe, `mt` without relaxed SIMD, `relaxed` / `simd` on one thread, `base` without
SIMD; a refused relaxed build or a failed thread pool falls back to the next. Workers of the pool load the build's
`eegfm_wasm.js` and its `snippets/` folder, so each build is served as a whole folder.
