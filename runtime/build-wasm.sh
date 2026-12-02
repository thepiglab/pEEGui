#!/bin/bash
# Build the WebAssembly runtime into ../eegview/web/runtime/{simd,base,mt,relaxed,mt-relaxed}/ (the page's static
# folder, served at /runtime/<build>/) and write ../eegview/web/runtime/SHA256SUMS, the list the server checks:
#   simd        stable Rust, SIMD128, one thread
#   base        stable Rust, no SIMD, one thread
#   mt          nightly Rust (pinned in mt/rust-toolchain.toml; std rebuilt with atomics), SIMD128 + threads: shared
#               memory of at most 1 GiB, a pool of workers started by initThreadPool(n); needs a cross-origin-isolated page
#   relaxed     simd + relaxed SIMD (f32x4.relaxed_madd: fused multiply-add on CPUs that have it); the page loads it
#               only when WebAssembly.validate accepts a relaxed-SIMD probe, else simd
#   mt-relaxed  mt + relaxed SIMD
# Needs: rustup with the wasm32-unknown-unknown target (and, for mt, the pinned nightly with rust-src: rustup installs
# it from mt/rust-toolchain.toml on first use), the wasm-bindgen CLI matching the crate (0.2.108), optionally
# wasm-opt (binaryen). Usage: ./build-wasm.sh [simd] [base] [mt] [relaxed] [mt-relaxed]   (default: all five)
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
OUT=../eegview/web/runtime
VARIANTS=("$@")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(simd base mt relaxed mt-relaxed)
want=$(sed -n 's/^wasm-bindgen = "=\(.*\)"/\1/p' eegfm-wasm/Cargo.toml)
have=$(wasm-bindgen --version | awk '{print $2}')
[ "$want" = "$have" ] || { echo "wasm-bindgen CLI is $have, the crate pins $want"; exit 1; }
SIMD="+simd128,+bulk-memory,+nontrapping-fptoint"
RELAXED="$SIMD,+relaxed-simd"
# Source paths end up in panic messages: map them to fixed names, so the build does not depend on (or reveal) where
# it ran. The last matching prefix wins, so the more specific ones come after $HOME.
REMAP="--remap-path-prefix=$HOME=/home --remap-path-prefix=$HOME/.cargo/registry/src=/cargo"
REMAP="$REMAP --remap-path-prefix=$HOME/.rustup=/rustup --remap-path-prefix=$PWD=/eegfm-runtime"
# 1 GiB shared-memory cap: the ~300M-parameter V2 encoders need ~650 MB as f16 (streamed load) plus per-thread
# scratch, ~370 MB as int8; a shared memory reserves its maximum and phones have refused 2 to 4 GB, so it stays 1 GiB
MTMEM=1073741824
mtbuild() { # $1 target features, $2 variant
  (cd mt && RUSTFLAGS="$REMAP -C target-feature=$1,+atomics,+mutable-globals -C link-arg=--shared-memory \
    -C link-arg=--import-memory -C link-arg=--max-memory=$MTMEM -C link-arg=--export=__wasm_init_tls \
    -C link-arg=--export=__tls_size -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base \
    -C link-arg=--export=__heap_base" \
    cargo build --release --manifest-path ../Cargo.toml -p eegfm-wasm --target wasm32-unknown-unknown \
      --target-dir ../target/wasm-$2 -Z build-std=panic_abort,std)
}
for v in "${VARIANTS[@]}"; do
  case $v in
    simd) RUSTFLAGS="$REMAP -C target-feature=$SIMD" cargo build --release -p eegfm-wasm --target wasm32-unknown-unknown \
            --target-dir target/wasm-$v ;;
    base) RUSTFLAGS="$REMAP" cargo build --release -p eegfm-wasm --target wasm32-unknown-unknown --target-dir target/wasm-$v ;;
    relaxed) RUSTFLAGS="$REMAP -C target-feature=$RELAXED" cargo build --release -p eegfm-wasm \
            --target wasm32-unknown-unknown --target-dir target/wasm-$v ;;
    mt) mtbuild "$SIMD" mt ;;
    mt-relaxed) mtbuild "$RELAXED" mt-relaxed ;;
    *) echo "unknown variant $v (simd, base, mt, relaxed, mt-relaxed)"; exit 1 ;;
  esac
  rm -rf "${OUT:?}/$v"; mkdir -p "$OUT/$v"
  wasm-bindgen --target web --no-typescript --out-dir "$OUT/$v" target/wasm-$v/wasm32-unknown-unknown/release/eegfm_wasm.wasm
  if command -v wasm-opt >/dev/null; then
    case $v in
      simd) feat="--enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int" ;;
      mt) feat="--enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-threads" ;;
      relaxed) feat="--enable-simd --enable-relaxed-simd --enable-bulk-memory --enable-nontrapping-float-to-int" ;;
      mt-relaxed) feat="--enable-simd --enable-relaxed-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-threads" ;;
      *) feat="" ;;
    esac
    wasm-opt -O3 $feat --enable-mutable-globals --enable-sign-ext "$OUT/$v/eegfm_wasm_bg.wasm" -o "$OUT/$v/eegfm_wasm_bg.wasm"
  else
    echo "wasm-opt not found: $v is unoptimised (and differs from the committed build)"
  fi
  ls -l "$OUT/$v/eegfm_wasm_bg.wasm"
done
# The server serves only the files listed here, each checked against its SHA-256 (eegview/runtime.py)
if command -v sha256sum >/dev/null; then sum="sha256sum"; else sum="shasum -a 256"; fi
(cd "$OUT" && find . -type f ! -name SHA256SUMS | sed 's|^\./||' | LC_ALL=C sort | xargs $sum > SHA256SUMS)
cat "$OUT/SHA256SUMS"
