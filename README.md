# pEEGui

A browser viewer for EEG. Signal, annotations and quantitative measures side by side.
It reads only the stretch on screen, so recordings stay where they are: on this machine, or on a cluster over ssh.

![CHB-MIT recording at the onset of a seizure, with a model's seizure lane under the expert's label](docs/overview.png)

```bash
git clone https://github.com/thepiglab/pEEGui.git && cd pEEGui
uv run peegui --open            # or: pip install . && peegui --open
```

Opens `http://127.0.0.1:8772` with built-in synthetic and public sample recordings. Python ≥ 3.11, numpy.

---

## What you get

| | |
|---|---|
| **Traces** | coloured by side of the head · 5 montages · zero-phase filters · ½ s to a whole night |
| **Annotations** | seizures, events, channel-tied marks, expert votes, sleep stages as a hypnogram |
| **Measures** | scalp maps · alpha/delta by artery territory · asymmetry · spectrum, for the page on screen |
| **Trends** | spectrogram per hemisphere · alpha/delta · asymmetry, over the whole recording |
| **Measuring** | shift-drag: duration, frequency, peak-to-peak |
| **Remote data** | reads a slice at a time over an ssh connection you opened |
| **Predictions** | research EEG models in the browser: seizure, ICU patterns, sleep stage and more, as lanes under the expert's labels |
| **Model overlay** | optional: token boundaries of the lab's EEG models (needs their `eegfm` package and PyTorch; hidden otherwise) |

### Scroll, and the measures follow

![Scrolling into a seizure: traces, scalp map and numbers move together](docs/scroll.gif)

### Run a model, and its answers sit under the expert's

![Running the pEEG-Flow 6M encoder on a recording: the seizure lane fills in under the expert's label](docs/predict.gif)

The model runs in the browser, on a patient the seizure head was not trained on.

### Head: montage, band or ratio

![Choosing what the head shows](docs/head.gif)

### Shift-drag to measure

![Shift-dragging across a stretch of EEG](docs/measure.gif)

| Sleep: the hypnogram, and a model's stages under it | Dark theme, average reference, theta map |
|---|---|
| ![An hour of a night's sleep with the model's sleep stages](docs/sleep.png) | ![Siena recording in the dark theme](docs/dark.png) |

---

## Screen

```
┌ recording · montage · filters · sensitivity · page · trends ───────────────┐
├──────────────┬──────────────────────────────────────────┬──────────────────┤
│ datasets     │ annotation lanes   ▬▬ seizure ▬▬         │ Model            │
│              │ prediction lanes   ▁▁▁▇███████▇▁▁        │  encoder    5 MB │
│ recordings   │ FP1-F7  ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~  │  head [x] seizure│
│  · filter    │ F7-T7   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~  │  run on view     │
│  · groups    │ ...     traces (left blue, right red)    │  window · probs  │
│              ├──────────────────────────────────────────┤  agree 21 of 25  │
│              │ trends: spectrogram · α/δ · asymmetry    │                  │
│              │ predictions: one row per head  ▁▇█▇▁     │ Measures Events  │
│              │ navigator ░░▓░░░░░░░░░░░░░░░░░░░░░░░░░░░ │ Channels File    │
└──────────────┴──────────────────────────────────────────┴──────────────────┘
```

## Measures

| Measure | What it is |
|---|---|
| Band power | share of 1–45 Hz power: δ 1–4 · θ 4–8 · α 8–13 · β 13–30 · γ 30–45 Hz |
| Alpha/delta (ADR) | α power ÷ δ power; lower = slower EEG |
| Theta/beta, slow/fast | θ ÷ β, (δ + θ) ÷ (α + β) |
| Asymmetry | (L − R) ÷ (L + R) of ADR; < 0 = left slower |
| Territories | ACA, MCA, PCA groups of electrodes (approximate) |
| Symmetry index | pairwise brain symmetry index, 0 = same spectra on both sides |
| Posterior rhythm | dominant 4–13 Hz peak at O1/O2 |
| Spectral edge | frequency below which 95 % of 1–30 Hz power lies |
| Suppression | share of ½ s windows under 10 µV peak-to-peak |

Each electrode against the average of all scalp electrodes, unfiltered, Welch with 2 s windows, whatever montage is
on screen. Full definitions: [API.md](API.md#quantitative-eeg-definitions-apimeasures-apitrends).

## Montages

| Montage | Rows |
|---|---|
| As recorded | the file's own channels |
| Average reference | each electrode minus the mean of all scalp electrodes |
| Double banana | ACNS LB-18.1 longitudinal bipolar chains |
| Transverse | ACNS TB-18.1, front to back, left to right |
| TCP | the 22 temporal-central-parasagittal pairs used by the TUH corpora |

Built from referential electrodes or from recorded bipolar chains, whichever the file has.

## Predictions

The Model tab runs the lab's public EEG encoders in this browser. Research models. Not for clinical use.

| | |
|---|---|
| Encoders | pEEG-Flow 6M (default; small and fast) and pEEG-Flow 100M (largest; slow in a browser). They read the raw waveform. Downloaded once from Hugging Face (5 to 132 MB) and kept in this browser |
| Update | `python tools/make_registry.py` pins each encoder repo's current files and heads |
| Heads | seizure (ICU, Siena, CHB-MIT), ICU patterns, abnormal, sleep stage, NMT events, dementia, motor imagery |
| Runs | on the view, a selection or the whole recording (in the background, with Stop); results stream in window by window |
| Drawn as | lanes under the expert's labels and rows of the trend strip: filled colour is the model, an outline the expert, a dark line where they differ |
| Input | each head's own electrodes, as recorded, conditioned the model's way (notch, 0.3–75 Hz, 200 Hz), whatever the montage on screen |
| Privacy | the recording never leaves this computer; only the model files come from Hugging Face |

The encoders are released under the eegfm responsible-use licence (model card on each Hugging Face repo).

| Runtime | |
|---|---|
| What | the lab's Rust encoder runtime, compiled to WebAssembly (source in `runtime/`) |
| Shipped | built, in the package (`eegview/web/runtime/`, ~1.9 MB): no Rust toolchain needed |
| Served | from this server at `/runtime/<build>/`, each file checked against `SHA256SUMS` |
| Threads | the page is cross-origin isolated (COOP and COEP), so the runtime uses several |
| Builds | `mt-relaxed`, `mt` with threads; `relaxed`, `simd`, `base` on one thread |

### Model overlay

Optional, and separate from the predictions above: how the lab's own EEG models cut a window into tokens.

| | |
|---|---|
| Draws | the model's window grid, the token boundaries it places on each channel, and a change strip (how much each token differs from the one before) |
| Needs | the lab's `eegfm` package (installed, or `$EEGVIEW_EEGFM_SRC` naming a directory that contains `eegfm/`) and PyTorch |
| Enable | a `[[model]]` entry in the registry with `checkpoint` (or `config`): see `datasets.example.toml` and [API.md](API.md#apimodels) |
| Public installs | do not show it: without `eegfm`, PyTorch and a `[[model]]` entry the overlay stays hidden |

## Keys

| Key | | Key | |
|---|---|---|---|
| ← → | page | `f` | fit the recording |
| ↑ ↓ | sensitivity | `1`–`4` | span presets |
| `+` `-` | zoom | `[` `]` | previous / next annotation |
| drag, wheel | pan | shift-drag | measure |
| pinch, ctrl-wheel | zoom | `?` | colours and shortcuts |
| `.` `,` | next / previous marked window | `r` | run the model on the view |

---

## Your own data

A TOML registry, kept outside any repository. Looked up in this order:

| | |
|---|---|
| 1 | `--registry PATH` |
| 2 | `$EEGVIEW_REGISTRY` |
| 3 | `./datasets.toml` |
| 4 | `~/.config/eegview/datasets.toml` |

```toml
[[dataset]]
id = "chbmit"
name = "CHB-MIT"
root = "/data/eeg/chbmit"
format = "edf"
annotations = ["chbmit"]
line_freq = 60
```

| Field | Values |
|---|---|
| `format` | `edf` (EDF, EDF+, BDF, BDF+) · `zip-edf` · `store` · `hms` (parquet, needs pyarrow) |
| `annotations` | `chbmit` `siena` `helsinki` `hmc` `sleep-edf` `nmt-events` `hms` `tuh` `bids` `manifest` `csv` |
| `glob`, `exclude` | which files under `root` |
| `line_freq` | 50 or 60, for the notch filter |
| `host` | a `[[host]]` id, for data on another machine |

EDF+ annotations inside a file are always read. Anything else: a `<recording>.annotations.csv` with
`onset,duration,label[,channel][,track]`. Full example: [datasets.example.toml](datasets.example.toml).

## On a cluster, or any machine over ssh

```
 browser ──http──▶ peegui (this machine) ══ ssh (your open connection) ══▶ python worker (cluster)
   ▲                  │  tile cache                                         │ reads the slice
   └── traces, maps ──┘◀──────────── reduced tiles, a few 100 kB ───────────┘ montage + filters
```

| Step | |
|---|---|
| 1. open a shared connection | `ssh mycluster` with `ControlMaster auto` and `ControlPath` in `~/.ssh/config` |
| 2. register it | `[[host]]` with `ssh = "mycluster"` and the remote `python` (3.9+, numpy) |
| 3. point datasets at it | `host = "mycluster"`, `root = "/data/eeg/..."` on that machine |

```toml
[[host]]
id = "mycluster"
ssh = "mycluster"
python = "/path/to/venv/bin/python"

[[dataset]]
id = "remote-eeg"
host = "mycluster"
root = "/data/eeg/recordings"
```

| | |
|---|---|
| login | never: only `ssh -O check` on your open connection; offline otherwise |
| install on the remote | nothing: the reader's source goes over stdin |
| data copied | only the slice on screen, reduced to the screen's resolution |
| remote process | one, low priority, two threads, exits when idle 30 min |
| long listings | built once in the background, cached under `~/.cache/eegview/` |

---

## Sample recordings

| File | Source | Length | Licence |
|---|---|---|---|
| `chbmit-chb22_20.edf` | CHB-MIT Scalp EEG Database | 4 min, one seizure | [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) |
| `siena-PN10-1.edf` | Siena Scalp EEG Database | 2.5 min, one seizure | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `hmc-SN131.edf` | HMC Sleep Staging Database | 60 min, hypnogram | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `eegmmidb-S090R04.edf` | EEG Motor Movement/Imagery Dataset | 2 min, left/right fist imagery | [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) |
| `adftd-sub-007.edf`, `adftd-sub-060.edf` | OpenNeuro ds004504 (Alzheimer's, FTD, controls) | 3 min each, group label | [CC0](https://creativecommons.org/publicdomain/zero/1.0/) |
| `nmt-0000652.edf` | NMT-Events (Zenodo) | 4 min, 35 marked events | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Every sample comes from a subject in the test split of the prediction heads, so no head was fitted on it, and none of these datasets is in an encoder's pretraining data.

Excerpts; samples unchanged except the ADFTD files, converted from EEGLAB to 16-bit EDF. Sources, changes and citations:
[eegview/samples/SOURCES.md](eegview/samples/SOURCES.md).

## Layout

```
eegview/              the service: readers, montages, filters, tiles, measures, annotations, HTTP, remote worker
eegview/web/          the page: ES modules + Canvas 2D, no build step; outside requests only for the model files
eegview/web/runtime/  the built WebAssembly runtime and its SHA256SUMS (committed)
eegview/samples/      public sample recordings
runtime/              the runtime's Rust source (not in the wheel)
tests/                pytest · tests/web: node --test
API.md                HTTP interface and worker protocol
```

## Development

| Task | Command |
|---|---|
| Python tests | `uv run --extra test pytest` |
| Page tests | `node --test tests/web/*.mjs` |
| Runtime tests | `cd runtime && cargo test --release` |
| Rebuild the runtime | `runtime/build-wasm.sh` (all five builds and `SHA256SUMS`; see `runtime/README.md`) |

The rebuild needs stable Rust with the `wasm32-unknown-unknown` target, the nightly pinned in
`runtime/mt/rust-toolchain.toml`, the `wasm-bindgen` CLI 0.2.108 and `wasm-opt`. It is byte-reproducible.

## Licence

| | |
|---|---|
| Code | public domain ([Unlicense](LICENSE)) |
| WebAssembly runtime | public domain ([Unlicense](LICENSE)); third-party notices in [runtime/THIRD_PARTY.md](runtime/THIRD_PARTY.md) |
| Sample recordings | their datasets' licences (above) |
| Fonts | Katagami Sans and Mono, SIL Open Font License 1.1 |
