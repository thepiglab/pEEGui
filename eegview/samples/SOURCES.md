# Sample recordings: sources and licences

The three files here are short excerpts of public PhysioNet recordings, cut by `a small script that copies EDF data records`. In each one the
digital samples of the kept channels are copied record by record from the original file, unchanged: no rescaling,
filtering or resampling. Each kept channel's header fields (label, transducer, physical dimension, physical and
digital minimum and maximum, prefiltering, samples per record) are copied byte for byte from the original.

Changes common to all three files:

- The file is written as EDF+C, with one added `EDF Annotations` signal. Each data record carries its time-keeping
  annotation (the record's start in seconds from the start of the excerpt) and any events that begin in it.
- The header's patient field is `X X X X` and its recording field is `Startdate X X X X`. The start date and time are
  the placeholder `01.01.85` `00.00.00`, so the original date and clock time are not kept. Annotation onsets are in
  seconds from the start of the excerpt.
- The number of data records is the excerpt's. The record duration is the original's.

The standard PhysioNet citation, which all three project pages ask for:

> Pollard, T., Moody, B. E., Lehman, L., Gow, B., Fernandes, C., Xie, C., Johnson, A., Mark, R. G., & Heldt, T.
> (2026). PhysioNet as a global platform for biomedical research. *Nature Health*.
> https://doi.org/10.1038/s44360-026-00096-z

## chbmit-chb01_03.edf

- **Dataset:** CHB-MIT Scalp EEG Database, version 1.0.0
- **Project page:** https://physionet.org/content/chbmit/1.0.0/
- **Licence:** Open Data Commons Attribution License v1.0 (ODC-By 1.0),
  https://opendatacommons.org/licenses/by/1-0/
- **Original file:** `chb01/chb01_03.edf`
- **Time range taken:** 2900–3140 s of the original (240 s; 240 data records of 1 s)
- **Channels kept:** all 23, bipolar, 256 Hz, µV: FP1-F7, F7-T7, T7-P7, P7-O1, FP1-F3, F3-C3, C3-P3, P3-O1, FP2-F4,
  F4-C4, C4-P4, P4-O2, FP2-F8, F8-T8, T8-P8, P8-O2, FZ-CZ, CZ-PZ, P7-T7, T7-FT9, FT9-FT10, FT10-T8, T8-P8. (T8-P8
  appears twice in the original and is kept twice.)
- **Annotations:** one event `seizure` at 96 s for 40 s. That is the seizure at 2996–3036 s of the original, as
  given in `chb01-summary.txt`.
- **What was changed:** cut to the time range above; the header and annotation signal as described at the top. The
  samples are unchanged.
- **Citations:**
  - Guttag, J. (2010). CHB-MIT Scalp EEG Database (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2K01R
  - Shoeb, A. (2009). *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment*. PhD
    thesis, Massachusetts Institute of Technology. http://hdl.handle.net/1721.1/54669
  - The standard PhysioNet citation above.

## siena-PN00-1.edf

- **Dataset:** Siena Scalp EEG Database, version 1.0.0
- **Project page:** https://physionet.org/content/siena-scalp-eeg/1.0.0/
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/
- **Original file:** `PN00/PN00-1.edf`
- **Time range taken:** 1103–1253 s of the original (150 s; 150 data records of 1 s). This is 40 s before the
  seizure to 40 s after it.
- **Channels kept:** 29 referential EEG channels and one ECG channel, all 512 Hz, µV: EEG Fp1, EEG F3, EEG C3,
  EEG P3, EEG O1, EEG F7, EEG T3, EEG T5, EEG Fc1, EEG Fc5, EEG Cp1, EEG Cp5, EEG F9, EEG Fz, EEG Cz, EEG Pz,
  EEG Fp2, EEG F4, EEG C4, EEG P4, EEG O2, EEG F8, EEG T4, EEG T6, EEG Fc2, EEG Fc6, EEG Cp2, EEG Cp6, EEG F10,
  EKG EKG.
- **Channels dropped:** SPO2, HR, the two unfiltered channels labelled `1` and `2`, and MK.
- **Annotations:** one event `seizure` at 40 s for 70 s. That is the seizure at 1143–1213 s of the original. These
  times come from `Seizures-list-PN00.txt` (seizure 1, file PN00-1.edf). The list gives clock times; they were
  converted to seconds after the file's start time, which is the same in the EDF header and in the list's
  "Registration start time".
- **What was changed:** cut to the time range above; the channels listed under "Channels dropped" removed; the
  header and annotation signal as described at the top. The samples are unchanged.
- **Citations:**
  - Detti, P. (2020). Siena Scalp EEG Database (version 1.0.0). PhysioNet. https://doi.org/10.13026/5d4a-j060
  - Detti, P., Vatti, G., & Zabalo Manrique de Lara, G. (2020). EEG synchronization analysis for seizure prediction:
    a study on data of noninvasive recordings. *Processes*, 8(7), 846. https://doi.org/10.3390/pr8070846
  - The standard PhysioNet citation above.

## sleepedf-SC4001.edf

- **Dataset:** Sleep-EDF Database Expanded (Sleep-EDFx), version 1.0.0, Sleep Cassette study
- **Project page:** https://physionet.org/content/sleep-edfx/1.0.0/
- **Licence:** Open Data Commons Attribution License v1.0 (ODC-By 1.0),
  https://opendatacommons.org/licenses/by/1-0/
- **Original files:** `sleep-cassette/SC4001E0-PSG.edf` (signals) and `sleep-cassette/SC4001EC-Hypnogram.edf`
  (sleep stages)
- **Time range taken:** 30330–37530 s of the original (2 h; 240 data records of 30 s). It starts 5 min before the
  first scored sleep epoch (30630 s) and holds wake, stages 1, 2, 3 and 4, and REM.
- **Channels kept:** EEG Fpz-Cz, EEG Pz-Oz, EOG horizontal, all 100 Hz, µV.
- **Channels dropped:** Resp oro-nasal, EMG submental, Temp rectal, Event marker (all 1 Hz).
- **Annotations:** the hypnogram's stage annotations that overlap the time range, clipped to it, with their labels
  unchanged (`Sleep stage W`, `Sleep stage 1`, `2`, `3`, `4`, `R`). Only the first one (`Sleep stage W`, which runs
  from the start of the original) is shortened by the clipping.
- **What was changed:** cut to the time range above; the channels listed under "Channels dropped" removed; the
  stage annotations moved from the separate hypnogram file into the recording's annotation signal; the header and
  annotation signal as described at the top. The samples are unchanged.
- **Citations:**
  - Kemp, B., Zwinderman, A. H., Tuk, B., Kamphuisen, H. A. C., & Oberyé, J. J. L. (2000). Analysis of a
    sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG. *IEEE Transactions on
    Biomedical Engineering*, 47(9), 1185–1194. https://ieeexplore.ieee.org/document/867928/
  - The dataset: Sleep-EDF Database Expanded (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2X676
  - The standard PhysioNet citation above.
