# Viewer data service: interface

The viewer is a static page (`eegview/web/`) talking to a small Python service (the `eegview` package). The same service
code runs in two places:

- **locally**, inside the HTTP server (`peegui`, or `python -m eegview`), for datasets on this machine;
- **remotely**, as a worker process on the machine that holds the data, reached through an existing ssh connection.
  The local server starts it with one `ssh` command, sends it the service source over stdin (nothing is installed or
  written on the remote machine), and then exchanges framed requests and replies over the same stdin/stdout.

Either way a request touches only the slice being viewed. No recording is ever copied whole.

Time is in seconds from the start of the recording, as float. Amplitudes are microvolts for EEG, EOG, ECG and EMG
channels and the file's own unit otherwise.

## HTTP API (all `GET`, on `127.0.0.1`)

Every `/api/` reply carries `Cache-Control: no-store` (the browser keeps no signal or annotation on disk); the page's
static files carry `no-cache`.

Every reply (page, `/api/`, `/runtime/`) also carries `Cross-Origin-Opener-Policy: same-origin`,
`Cross-Origin-Embedder-Policy: require-corp` and `Cross-Origin-Resource-Policy: same-origin`, so the page is
cross-origin isolated and the models' WebAssembly runtime can use threads (`SharedArrayBuffer`). Everything the page
loads is same-origin; its only outside requests are the model files it fetches from `huggingface.co` with CORS
(predictions, below).

Errors are `{"error": "<message>"}` with status 400 (bad request), 404 (unknown dataset or recording) or 503 (remote
host unreachable; the message says what to do, e.g. "ssh connection to <host> is not open: run `ssh <host>` in a
terminal"). Also possible: 503 when the remote worker died (the message has the end of its stderr), 504 when a
remote request timed out (120 s), 500 for an unexpected server error.

### `/api/datasets`

```json
{"datasets": [{"id": "chbmit", "name": "CHB-MIT", "where": "local" | "<host name>", "format": "edf",
               "annotations": ["chbmit"], "status": "ok" | "offline", "note": "", "line_freq": 60.0 | null,
               "restricted": false}],
 "registry": "<path of the registry file in use, or null when only built-ins are listed>"}
```

A built-in dataset `synthetic` (generated signals with every annotation kind) is always listed, so the page works
before anything is registered. The registry is the first of: `--registry PATH`, `$EEGVIEW_REGISTRY`,
`./datasets.toml` in the directory the server was started from, `~/.config/eegview/datasets.toml`.

### `/api/recordings?ds=ID&q=TEXT&offset=0&limit=200[&refresh=1]`

```json
{"total": 686, "offset": 0,
 "items": [{"id": "chb01/chb01_03.edf", "name": "chb01_03", "group": "chb01", "duration_s": 3600.0 | null,
            "has_annotations": true | null}],
 "listing": {"state": "ready", "age_s": 5021.3, "note": "..."}}
```

`id` is opaque to the page (a path relative to the dataset root, or a manifest key). `q` is a case-insensitive
filter on `id`: every whitespace-separated term must be a substring of it. Items are sorted by `id`, natural order. `duration_s` and `has_annotations` may be null when
finding them would mean opening every file.

While the listing is being made the reply comes at once and is

```json
{"total": null, "offset": 0, "items": [], "listing": {"state": "building", "elapsed_s": 45.2}}
```

and the page asks again (every second or two) until `listing.state` is `"ready"`; every request in the meantime gets
the same shape with a growing `elapsed_s`. A listing that fails ends the building state with an ordinary error reply
(e.g. 404 root not found, 503 offline) once; the next request starts again.

- Remote datasets: the complete listing (worker op `listing`, timeout `listing_timeout_s`, default 900 s) is kept on
  this machine in `$EEGVIEW_CACHE` (default `~/.cache/eegview/`), one `listing-<dataset>-<hash>.json.gz` per dataset,
  keyed by a hash of the entry's `root`, `glob`, `exclude`, `format` and `host`, and reused for `listing_ttl_days`
  (registry, default 14). Pages are cut locally; only the returned page's `duration_s` (and `has_annotations` where
  cheap) are asked of the worker (op `page_info`). `age_s` is how old the cached listing is. If the worker cannot be
  reached the page still comes back, with null durations and the reason in `listing.note`. With no cache and the
  host offline the reply is the usual 503. Nothing is written on the remote machine. A dataset with
  `restricted = true` keeps its listing in the server's memory only (never read from or written to that folder).
- Local datasets keep the listing in memory (`age_s` absent); the building reply appears only when the walk takes
  longer than 2 s.
- `refresh=1` forgets the cached listing (remote: on disk and in the worker) and builds it again, replying
  "building" until done.

### `/api/recording?ds=ID&rec=RID`

```json
{"id": "...", "name": "...", "duration_s": 3600.0, "start": "2076-11-06T11:42:54" | null,
 "fs": 256.0,
 "info": {"format": "EDF", "patient": "...", "equipment": "...", "notes": ["..."]},
 "montages": [
   {"id": "raw", "name": "As recorded", "available": true, "missing": [],
    "channels": [{"name": "FP1-F7", "kind": "eeg", "unit": "uV", "scale": 38.2}]},
   {"id": "avg", "name": "Average reference", "available": false, "missing": [], "why": "recording is bipolar",
    "channels": []},
   {"id": "banana", "name": "Double banana", ...}, {"id": "transverse", ...}, {"id": "tcp", ...}],
 "default_montage": "raw",
 "tile_bins": 1024, "max_level": 12, "n_samples": 921600, "line_freq": 60.0 | null,
 "measures": {"available": true, "why": "", "electrodes": 19}}
```

- `default_montage` is the registry's `montage` for the dataset when the recording can form it, else `raw`.
- `measures` says whether `/api/measures` and `/api/trends` can be computed (they need the `avg` montage and a
  sampling rate of at least 90 Hz); `why` is the reason as a sentence when not, `electrodes` the number of scalp
  electrodes on the common average.

- `n_samples` is the length on the base grid; `line_freq` is the dataset's mains frequency from the registry (null
  when not given), for the page's notch default.
- Channel objects also carry `group`: the chain index within a bipolar montage (left temporal 0, ... in `banana`),
  0 for `raw`/`avg` channels and -1 for the non-EEG channels appended unchanged after the derivations of every
  montage. Derived channel names use the old 10-20 temporal names (`T3`, `T4`, `T5`, `T6`: `F7-T3`); `avg` channels
  are bare electrode names (`FP1`). `missing` lists the pairs (or, for `avg`, the 10-20 electrodes) that the
  recording cannot form; a montage is `available` when at least half its pairs can be made, and a tile of an
  unavailable montage is a 400.

- `fs` is the base rate: the most common sampling rate among the EEG channels (the higher on a tie); a recording
  without EEG channels uses its EOG/ECG/EMG channels, and one without those all its signal channels. (Counting every
  channel would put Sleep-EDF on the 1 Hz grid of its temperature and respiration channels.) Channels stored at
  another rate are linearly interpolated onto the base grid when read.
- `kind` is one of `eeg`, `eog`, `ecg`, `emg`, `other`, guessed from the label.
- `scale` is a robust amplitude of the channel in its unit (the 95th percentile of |x - median| over a few sampled
  stretches), which the page uses for non-EEG channels and for "fit" scaling.
- `max_level` is the smallest level at which one tile covers the whole recording.

### `/api/tile?ds=ID&rec=RID&montage=M&hp=0.5&lp=70&notch=60&level=L&index=I`

`hp`, `lp`, `notch` are in Hz; 0 or absent means off. Level `L` has bins of `2^L / fs` seconds; a tile is
`tile_bins` bins, so tile `I` of level `L` covers `[I * tile_bins * 2^L / fs, (I + 1) * tile_bins * 2^L / fs)`.

Reply (`application/octet-stream`):

```
uint32 LE   n = length of the JSON header in bytes
n bytes     JSON: {"level": L, "index": I, "t0": 0.0, "dt": 0.00390625, "bins": 1024, "channels": 23,
                   "minmax": false, "valid_bins": 1024}
padding     zero bytes up to the next multiple of 4 (from the start of the body)
float32 LE  level 0:  [channels, bins]        one sample per bin
            level >0: [channels, bins, 2]     (min, max) of the samples in each bin
```

Bins past the end of the recording are NaN and `valid_bins` counts the ones before it. Channel order is the order of
the montage's `channels`. Processing order: read the span plus padding, apply the montage, filter (zero phase),
drop the padding, reduce to bins.

### `/api/annotations?ds=ID&rec=RID`

```json
{"tracks": [
  {"id": "seizures", "name": "Seizures", "kind": "intervals", "source": "chb01-summary.txt",
   "labels": ["seizure"],
   "items": [{"t0": 2996.0, "t1": 3036.0, "label": "seizure"}]},
  {"id": "stages", "name": "Sleep stage", "kind": "stages", "labels": ["W", "N1", "N2", "N3", "R"],
   "items": [{"t0": 0, "t1": 30, "label": "W"}]},
  {"id": "events", "name": "Events", "kind": "events", "labels": ["spike", "sharp wave"],
   "items": [{"t0": 12.4, "t1": 12.6, "label": "spike", "channel": "F7"}]},
  {"id": "votes", "name": "Expert votes", "kind": "votes",
   "labels": ["seizure", "LPD", "GPD", "LRDA", "GRDA", "other"],
   "items": [{"t0": 20, "t1": 30, "label": "LPD", "votes": [0, 12, 0, 1, 0, 3]}]}],
 "notes": ["..."]}
```

- `kind` tells the page how to draw a track: `intervals` (bands), `stages` (a stepped hypnogram lane; `labels` gives
  the order top to bottom), `events` (short marks, optionally tied to a channel by electrode or channel name),
  `votes` (bands whose colour mixes the vote shares; `votes` aligns with `labels`).
- `t1 == t0` is an instant. `channel` is optional everywhere; when present it names an electrode (`F7`) or a
  derivation (`FP1-F7`) and the page highlights the displayed channels that contain it.
- Items are sorted by `t0`. A recording without annotations returns `{"tracks": [], "notes": []}`.
- A track with `"bands": false` (a label of the whole recording: TUAB, TUEP) is drawn as a lane only, not as a
  band over the traces.
- Every track has `source` (the file it came from). Items may carry extra keys from their source: `confidence`,
  `text` (the label spelt out) and `windows` (TUEV: the 1 s windows joined into the item) for TUH, `text` (the
  free-text comment) and `channels` (every electrode named; `channel` is the first) for NMT-Events, `label_id`
  (HMS). `stages` tracks list labels `W, R, N1, N2, N3` (plus `?` for unscored or movement
  epochs when present). A sidecar that cannot be parsed gives a line in `notes`, not an error.

### `/api/samples?ds=ID&rec=RID&t0=100&t1=140&channels=A,B,...`

The as-recorded samples of named channels over `[t0, t1)` (clipped to the recording): no montage, no filter, at the
recording's base rate, microvolts for EEG channels. The page's predictions condition them themselves (below).
`channels` are recorded labels, comma separated (a duplicated label gives its first channel). Remote datasets are
read through the worker (op `raw`).

Reply (`application/octet-stream`), framed like a tile:

```
uint32 LE   n = length of the JSON header in bytes
n bytes     JSON: {"names": ["EEG Fp1-REF", ...], "units": ["uV", ...], "fs": 256.0, "t0": 100.0, "n": 10240,
                   "channels": 2, "duration_s": 3600.0}
padding     zero bytes up to the next multiple of 4
float32 LE  [channels, n]
```

`t0` is the time of the first sample (the first at or after the asked `t0`). Limits: at most 900 s, 256 channels and
2^24 sample values per request (400 otherwise); an unknown channel is a 400.

### `/runtime/<build>/<file>`

The encoders' WebAssembly runtime (`eegview/runtime.py`), served from this origin because worker scripts must be
same-origin and the multi-threaded builds start their thread pool from files next to the glue. The files are published
in the public Hugging Face Space `mkieffer/eeg-encoder-demo` under `pkg/`; the server fetches each one once, at the
commit pinned in `runtime.py`, checks it against the SHA-256 pinned there, keeps it in
`$EEGVIEW_CACHE/runtime/<commit>/` (default `~/.cache/eegview/runtime/<commit>/`) and serves it from there. Only the
pinned files can be asked for (404 otherwise); a file that does not match its SHA-256 is refused (502) and not kept.

| Build | Files | Used when |
|---|---|---|
| `mt-relaxed`, `mt` | `eegfm_wasm.js`, `eegfm_wasm_bg.wasm`, `snippets/eegfm-wasm-2281b387ced82fc5/js/pool.js` | cross-origin isolated (threads), relaxed SIMD or not |
| `relaxed`, `simd`, `base` | `eegfm_wasm.js`, `eegfm_wasm_bg.wasm` | one thread; SIMD with or without fused multiply-add; no SIMD |

### Predictions (in the page)

The Model tab runs the encoders in a Web Worker (`js/predict-worker.js`); nothing about them goes through this server
except the runtime above and the samples of the windows read.

- **Registry** (`js/predict-registry.js`): the encoders (Hugging Face model repos at pinned commits, file sizes and
  SHA-256 of the int8 and float16 bundles and of each head file) and the thirteen tasks (classes, window length, the
  channels each reads, in order). Every encoder's heads come from its own repo (`heads/<task>.json`) at the pinned
  commit and are checked against their SHA-256. `python tools/make_registry.py` rewrites the encoder list from the
  repos (it leaves out an encoder whose repo has no heads yet). The registry holds no scores, and a head's `scores`
  block is dropped when it is parsed. Downloaded bundles are kept in the browser by their SHA-256, so a newer pinned
  commit of the same file is not downloaded again.
- **Downloads**: the bundle is fetched from `https://huggingface.co/<repo>/resolve/<commit>/<file>` (CORS; the LFS
  redirect to the CDN allows any origin) in 8 MB range requests, each kept in Cache Storage (`peegui-models-v1`), so a
  download resumes after a reload and a downloaded encoder loads without the network. The SHA-256 is computed while
  the bundle streams into the runtime; a mismatch deletes the parts.
- **Input**: per head, its channels as recorded (a bipolar pair a referential recording lacks is the difference of its
  two electrodes; `<unk>` slots are zeros), a span of whole windows plus 6 s either side read from `/api/samples`,
  conditioned by the runtime's `preprocess()` (notch at the dataset's `line_freq`, else 60 Hz, and its harmonics;
  0.3–75 Hz; 200 Hz; units of 100 µV), then cut into windows. The montage and filters on screen do not enter.
- **Windows**: View and Selection runs read windows every 2, 5 or 10 s (times window / 10), the finest that keeps at
  most 24 per window length; a Recording run reads every window end to end, nearest the view first. One encoder pass
  per window feeds every head with the same window length and channels; heads are applied in the page.
- **Hash keys**: `pe` (encoder, `.f16` for full precision), `ph` (heads shown), `pm` (marks other than 0.5, `head:0.7`),
  `ps` (heads without a strip row).

### `/api/models`

The model overlay is optional: it needs the lab's `eegfm` package (installed, or a directory containing `eegfm/`
named by `$EEGVIEW_EEGFM_SRC`) and PyTorch. Without them the reply is `{"models": [], "available": false, "why":
"<one sentence>"}` and `/api/model/run` answers 400 with that sentence; with them but no `[[model]]` registered it
is `{"models": [], "available": true}`. The page shows its Model tab only when `models` is not empty.

```json
{"available": true,
 "models": [{"id": "final", "name": "...", "weights": true, "sfreq": 200.0, "window_s": 10.0, "frame_s": 0.02,
             "token_frames": 16, "token_s": 0.32, "tokens_per_window": 32, "last_token_s": 0.08,
             "token_edges_s": [0.0, 0.32, 0.64, "...", 10.0],
             "chunking": "fixed", "cut_mode": "", "channels": "referential 10-20, bipolar TCP",
             "note": ""}]}
```

`token_edges_s` and `last_token_s` are given only when the grid is fixed (plain fixed chunking, or
`cut_mode: "uniform"`). For a learned router or teacher / rotated cuts they are null, since the boundaries depend on
the signal: `tokens_per_window` is then the expected count and the boundaries come from `/api/model/run`.

Everything here is derived from the checkpoint's own config (or a run's `config.json`); with `weights: false` the
grid is still shown and `/api/model/run` is unavailable.

### `/api/model/run?ds=ID&rec=RID&model=MID&t0=120.0`

Runs the model on the window `[t0, t0 + window_s)` of the recording as the model would be given it (its electrodes,
its preprocessing) and reports how it was split.

```json
{"model": "final", "t0": 120.0, "window_s": 10.0, "cuts": "fixed" | "learned" | "teacher" | "rotated" | "uniform",
 "shared_across_channels": true,
 "rows": [{"channel": "FP1", "edges_s": [0.0, 0.32, "...", 10.0], "change": [0.0, 0.12, "..."],
           "p": [0.9, 0.1, "..."] | null}],
 "change_all": {"edges_s": [0.0, 0.32, "..."], "change": [0.0, 0.2, "..."]},
 "skipped": ["EKG"], "elapsed_ms": 240, "note": ""}
```

- `edges_s` are the token boundaries of that channel, in seconds from `t0` (first 0, last the window length).
- `change[i]` is `1 - cos(z_i, z_{i-1})` between consecutive token embeddings of that channel (0 for the first
  token); `change_all` is the same on the channel-averaged tokens when every channel shares one grid.
- `p` is the router's boundary probability per frame for models with a learned router, else null.
- Each row also has `model_channel` (the name the model knows the channel by); the reply also has `device` and
  `model_ms` (the forward pass alone).
- For a `cut_mode` model the rows are the cut chunks its context encoder reads (8 per window, shared by all
  channels for `teacher` / `rotated`).

### Quantitative EEG: definitions (`/api/measures`, `/api/trends`)

The measures follow the definitions of the lab's alpha/delta analysis tool, stated in full here, so a value on the
page and the same value in that tool's tables agree.

- **Signal**: every scalp electrode of the `avg` montage (ears A1/A2/M1/M2 left out), i.e. on the common average of
  the scalp electrodes the recording can refer to one reference (also derived from bipolar-only recordings),
  unfiltered. Electrodes outside the 19 10-20 sites are reported per electrode but never enter a region, territory,
  pair, hemisphere or global value.
- **Welch**: Hann-windowed 2 s segments (`round(2 * fs)` samples) overlapping by half, the mean removed per segment,
  one-sided PSD in uV^2/Hz (DC and Nyquist bins not doubled); the electrode's PSD is the mean over its clean
  segments. Frequencies are the FFT bins `k * fs / n` (0.5 Hz apart).
- **Bands**: delta 1-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-45 Hz, lower edge included, upper excluded.
  Band power = sum(PSD) * df over the band's bins, in uV^2. `rel` = band power / the 1-45 Hz total (sum of the five).
- **Artefact rule**: an electrode's segment is left out when its peak-to-peak (on the average reference) is above
  1000 uV, its standard deviation below 0.5 uV, or it holds a non-finite sample. `clean` is the share of segments
  kept for that electrode.
- **Ratios**: ADR = alpha / delta; theta/beta = theta / beta; slow/fast = (delta + theta) / (alpha + beta).
- **Groups** (regions, territories, hemispheres, global): band power = mean over the group's electrodes of their
  band powers (linear), null when any electrode of the group is absent or has no clean segment; ratios are formed
  from the group's band powers. Global = the 19 10-20 electrodes (the alpha/delta tool's global values). A recording that
  lacks some of them (a bipolar one whose midline chain is not linked to the rest, say) gets its global value from
  the ones it has, when there are at least 10 and each has a clean segment; `global_electrodes` says how many.
  Hemisphere L = FP1, F7,
  F3, T3, C3, T5, P3, O1 and R = FP2, F8, F4, T4, C4, T6, P4, O2 (the homologous pairs).
- **Regions**: frontal FP1 F3 F7 / FP2 F4 F8, central C3 / C4, temporal T3 T5 / T4 T6, parietal P3 / P4,
  occipital O1 / O2, midline FZ CZ PZ. **Territories** (approximate scalp correspondence): ACA FP1 F3 / FP2 F4 and
  ACA_mid FZ CZ, MCA F7 T3 C3 P3 / F8 T4 C4 P4, PCA T5 O1 / T6 O2 (PZ in none).
- **Asymmetry index** = (L - R) / (L + R) of ADR, per homologous pair, per territory pair and per hemisphere:
  negative = lower ADR (more slowing) on the left, positive = lower on the right.
- **pdBSI** (pairwise-derived brain symmetry index, van Putten 2007) = mean over homologous pairs and the bins with
  1 <= f < 25 Hz of |(R - L) / (R + L)| of the two electrodes' mean PSDs, over the terms that are finite (a pair
  with an absent or never-clean electrode adds nothing); null when no term is. 0 = symmetric. `all` uses the eight
  pairs, `ACA` / `MCA` / `PCA` the pairs of the territory's electrodes in order (FP1-FP2, F3-F4; F7-F8, T3-T4, C3-C4,
  P3-P4; T5-T6, O1-O2).
- **Spectrum curves**: mean PSD over the electrodes of a set that are present and have a clean segment (left /
  right = the hemisphere electrodes, midline FZ CZ PZ, posterior O1 O2; global SEF uses all 10-20 electrodes).
- **Peak**: the frequency of the largest PSD value of a curve in 4-13 Hz (both included), reported only when that
  value is at least 2x the median PSD over 3-20 Hz, else null.
- **SEF95**: the frequency of the first bin at which the cumulative power of the bins with 1 <= f < 30 Hz reaches
  95 % of their total.
- **Suppression** (trends only): per 10-20 electrode, the epoch is cut into consecutive 0.5 s windows from its start
  (a last partial window is dropped); each window's least-squares linear trend is removed and the window is
  suppressed when its peak-to-peak is then below 10 uV (windows with a non-finite sample are not counted).
  Electrodes whose whole epoch has a standard deviation below 0.5 uV (disconnected) are left out. The epoch's value
  is the median over the remaining electrodes of their suppressed fraction (null if none remain).
- Recordings below 90 Hz sampling, or without an `avg` montage, reply `{"available": false, "why": "..."}` with
  status 200. Floats are rounded to 4 significant digits; values that cannot be computed are null.

### `/api/measures?ds=ID&rec=RID&t0=100&t1=110`

Measures over one span (the page on screen or a selection; default the whole recording). A span shorter than 2 s is
replaced by the 2 s centred on it (clipped to the recording). Segments start every 1 s from `t0`; when the span holds
more than 120 segments, 120 are taken evenly spaced and each is read on its own (`sampled: true`).

```json
{"available": true, "why": "", "t0": 100.0, "t1": 110.0, "segment_s": 2.0, "segments": 9, "sampled": false,
 "n_reference": 19,
 "bands": [{"id": "delta", "lo": 1.0, "hi": 4.0}, "..."],
 "electrodes": [{"name": "FP1", "side": "L" | "R" | "M", "power": [5 floats, uV^2] | null,
                 "rel": [5 shares] | null, "adr": 0.42 | null, "theta_beta": 1.1 | null, "slow_fast": 1.9 | null,
                 "clean": 1.0}],
 "regions": [{"id": "frontal_L", "label": "Frontal", "side": "L", "electrodes": ["FP1", "F3", "F7"],
              "power": [5] | null, "adr": 0.4 | null}],
 "territories": [{"id": "ACA_L", "label": "ACA", "side": "L", "electrodes": ["FP1", "F3"], "power": [5] | null,
                  "adr": 0.4 | null}],
 "global": {"power": [5] | null, "rel": [5] | null, "adr": 0.38, "theta_beta": 1.09, "slow_fast": 1.93},
 "global_electrodes": 19,
 "hemispheres": {"L": {"power", "rel", "adr", "theta_beta", "slow_fast"}, "R": {"...": "..."}},
 "asymmetry": {"pairs": [{"l": "FP1", "r": "FP2", "ai_adr": 0.01 | null}],
               "territories": [{"id": "ACA", "ai_adr": 0.02 | null}], "hemisphere_ai_adr": 0.01 | null,
               "pdbsi": {"all": 0.19 | null, "ACA": 0.17, "MCA": 0.2, "PCA": 0.19}},
 "spectrum": {"freqs": [1.0, 1.5, "...", 45.0], "left": ["..."] | null, "right": ["..."] | null,
              "midline": ["..."] | null, "posterior": ["..."] | null},
 "peak": {"posterior_hz": 10.0 | null, "left_hz": 10.0 | null, "right_hz": 10.0 | null},
 "sef95": {"left": 21.5 | null, "right": 21.5 | null, "global": 22.0 | null}}
```

- `t0`, `t1` are the span actually analysed (sample-aligned). `electrodes` lists every scalp electrode of the `avg`
  montage, 10-20 first in montage order; `side` is L for an odd electrode number, R for even, M for a trailing Z.
  `n_reference` is the number of scalp electrodes in the common average.

### `/api/trends?ds=ID&rec=RID&epoch=60&e0=0&e1=240`

The same quantities per epoch across a stretch of the recording, for a time-course strip. `epoch` is in seconds
(default 60, from 2 to 600); epochs are numbered from 0, `n_epochs = ceil(n_samples / round(epoch * fs))`, and a
segment (on the 1 s grid from the recording's start, ending inside the recording) belongs to the epoch its start
falls in, as in the alpha/delta tool. The request covers epochs `[e0, e1)` (default the whole recording). One request may
cover at most 240 epochs and at most 2^26 sample values (recorded channels used x epoch samples); a larger one is a
400 whose message gives the largest allowed number of epochs, so the page fetches chunks. Each epoch depends only on
its own samples, so chunks can be fetched in any order and their concatenation equals one large request.

```json
{"available": true, "why": "", "epoch_s": 60.0, "n_epochs": 480, "e0": 0, "e1": 240, "segment_s": 2.0,
 "t": [0.0, 60.0, "..."], "clean": [0.98, "..."],
 "adr": {"global": ["..."], "L": ["..."], "R": ["..."]},
 "adr_territory": {"ACA_L": ["..."], "ACA_R": ["..."], "MCA_L": ["..."], "MCA_R": ["..."], "PCA_L": ["..."],
                   "PCA_R": ["..."]},
 "ai_adr": ["..."], "pdbsi": ["..."],
 "rel": {"delta": ["..."], "theta": ["..."], "alpha": ["..."], "beta": ["..."], "gamma": ["..."]},
 "sef95": {"L": ["..."], "R": ["..."]}, "power": {"L": ["..."], "R": ["..."]}, "suppression": ["..."],
 "spec": {"freqs": [1.0, 1.5, "...", 30.0], "L": [["F values"] | null], "R": [["..."] | null]}}
```

- Every series has `e1 - e0` entries; null where a value cannot be computed. `t` is each epoch's start (s);
  `clean` the mean clean fraction over the 10-20 electrodes; `adr.L` / `adr.R` / `ai_adr` the hemisphere ADRs and
  their asymmetry index; `pdbsi` over all pairs; `rel` the global shares of the 1-45 Hz total; `power` the
  hemisphere's total 1-45 Hz power (uV^2); `spec` the mean PSD (uV^2/Hz) of the left / right hemisphere electrodes
  per epoch, null for an epoch without a clean segment there; `suppression` as defined above.

## Worker protocol (local server to remote worker)

The local server runs, through the already-open ssh master only (never a fresh login):

```
ssh -o ControlMaster=no -o BatchMode=yes -o ProxyCommand=/usr/bin/false <auth methods off> <host> "<python> -u -c '<bootstrap>'"
```

(the remote command is one argument, shell-quoted with `shlex.quote`; the bootstrap is one line without single
quotes). Before every start it runs `ssh -O check <host>` and reports the dataset offline if that fails.

The bootstrap reads one frame holding the service's source files and imports them from memory. After that, both
directions use frames:

```
uint32 LE   n = JSON length        uint32 LE   m = payload length
n bytes     JSON                   m bytes     payload (binary; empty for most requests)
```

Request JSON: `{"id": 7, "op": "tile", "dataset": {<the dataset's registry entry>}, "args": {...}}`.
Reply JSON: `{"id": 7, "ok": true, "result": {...}}` or `{"id": 7, "ok": false, "error": "...", "status": 404}`,
with the binary body (tile bytes, raw window samples) as the payload. Replies may arrive out of order.
Ops: `ping`, `recordings`, `recording`, `tile`, `annotations`, `raw` (float32 `[channels, samples]` of named
channels for a span, used by `/api/samples` and the model overlay), `listing`, `page_info`, `measures` and `trends` (args and replies as
the HTTP endpoints without `ds`; no payload). The local server keeps remote `tile`, `recording`, `annotations`,
`measures` and `trends` replies in memory. `listing` (args: `refresh`) replies
`{"total", "elapsed_s", "encoding": "zlib-json"}` with the payload zlib-compressed JSON `{"version": 1, "items":
[[id, group, duration_s, has_annotations], ...]}`, sorted in natural order, `group` null when it is the id's parent
folder. `page_info` (args: `ids`, at most 5000) replies `{"items": {id: {"duration_s", "has_annotations"}}}`, opening
each id directly (no walk) within a 1 s budget of header reads; ids it did not reach or that are not recordings are
left out. The args of the first five are the HTTP query parameters without
`ds`; the tile reply's result is the tile header and its payload the whole tile body. With the extra arg
`wire: "f16z"` (which the local server sends to a remote worker) the result also carries `wire: "f16z"` and the
payload is only the values, as zlib-deflated little-endian float16; the local server widens them back to the
float32 tile of the HTTP API. `raw` takes `rec`, `t0`, `t1`
(clipped to the recording) and either `channels` (recorded labels) or `kinds` (default `["eeg"]`), and replies
`{"names", "kinds", "units", "fs", "t0", "n", "channels", "duration_s"}` (`t0` is the first sample's time) with the
samples as the payload. The first frame the worker reads is the boot frame: JSON `{"boot": 1, ...}` and a payload of
zlib-compressed JSON `{module name: [is_package, source]}`. The worker keeps bounded caches, lowers its priority, limits its
threads, and exits when stdin closes or after 30 idle minutes.
