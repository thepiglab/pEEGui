# Third-party notices: the EEG encoder runtime

The runtime's own code (`eegfm-rt`, `eegfm-wasm`, `eegfm-wasm/js/pool.js`, `build-wasm.sh`) is released under the
Unlicense, like the rest of pEEGui. The built WebAssembly in `eegview/web/runtime/` also contains code from the
projects below.

## Compiled into the built files

| Component | Licence | In the build |
|---|---|---|
| Rust standard library (`core`, `alloc`, `std`, with `dlmalloc`, `hashbrown`) | MIT OR Apache-2.0 | every build |
| `wasm-bindgen` 0.2.108 (crate and the CLI's generated `eegfm_wasm.js` glue) | MIT OR Apache-2.0 | every build |
| `cfg-if` 1.0.5, `once_cell` 1.21.4 (dependencies of `wasm-bindgen`) | MIT OR Apache-2.0 | every build |

## Used only at build time (`Cargo.lock`)

| Crate | Licence |
|---|---|
| `wasm-bindgen-macro`, `wasm-bindgen-macro-support`, `wasm-bindgen-shared` 0.2.108 | MIT OR Apache-2.0 |
| `proc-macro2` 1.0.107, `quote` 1.0.47, `syn` 2.0.119, `rustversion` 1.0.23, `bumpalo` 3.20.4 | MIT OR Apache-2.0 |
| `unicode-ident` 1.0.27 | (MIT OR Apache-2.0) AND Unicode-3.0 |

These crates are used under the MIT licence:

```
Copyright (c) 2014 Alex Crichton

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

(The copyright line is `wasm-bindgen`'s and `cfg-if`'s; the Rust standard library and the other crates carry the
same terms under their own authors' names, in their repositories.)

## Algorithms reimplemented from other projects

No source file was copied in. `eegfm-rt/src/preprocess.rs` reimplements, step by step in Rust, the filter designs of
SciPy (`signal.firwin`, `signal.get_window` for Hamming and Kaiser, `signal.resample_poly`) and MNE-Python
(`filter._firwin_design`, the defaults of `notch_filter` and `filter_data`, `reflect_limited` padding), so that its
output matches theirs. Both are BSD-3-Clause; their notices are kept here:

```
SciPy: Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers. All rights reserved.
MNE-Python: Copyright 2011-2025 MNE-Python authors

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
   disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
   following disclaimer in the documentation and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote
   products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Published formulas and standards

| Where | What |
|---|---|
| `eegfm-rt/src/kernels.rs` `erfc64` | the Chebyshev-fitted complementary error function with the coefficients published in *Numerical Recipes* (`erfcc`; fractional error below 1.2e-7), written anew |
| `eegfm-rt/src/sha256.rs` | SHA-256 as specified in FIPS 180-4 (its round constants) |
| `eegfm-rt/src/f16.rs` | IEEE 754 half-precision conversion |
| `eegfm-rt/src/npz.rs` | the NumPy `.npy` / `.npz` and zip (zip64) formats, read without a library |

The thread pool (`eegfm-rt/src/par.rs` and `eegfm-wasm/js/pool.js`) is the project's own; it does not use or copy
`wasm-bindgen-rayon`. The DFT in `model_v2.rs` is a direct transform, not a copied FFT.
