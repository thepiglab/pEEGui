# Sample recordings: sources and licences

The files here are short excerpts of public PhysioNet recordings, cut by `a small script that copies EDF data records`. In each one the
digital samples of the kept channels are copied record by record from the original file, unchanged: no rescaling,
filtering or resampling. Each kept channel's header fields (label, transducer, physical dimension, physical and
digital minimum and maximum, prefiltering, samples per record) are copied byte for byte from the original.

Every recording here comes from a subject in the held-out test split of the viewer's prediction heads (the split is
named in each section), so no head was fitted on it. None of these datasets is in the encoders' pretraining data.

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

## chbmit-chb22_20.edf

- **Dataset:** CHB-MIT Scalp EEG Database, version 1.0.0
- **Project page:** https://physionet.org/content/chbmit/1.0.0/
- **Licence:** Open Data Commons Attribution License v1.0 (ODC-By 1.0),
  https://opendatacommons.org/licenses/by/1-0/
- **Original file:** `chb22/chb22_20.edf`
- **Split:** chb22 is one of the two test patients of the CHB-MIT seizure head (chb22 and chb23).
- **Time range taken:** 3271–3511 s of the original (240 s; 240 data records of 1 s)
- **Channels kept:** 23, bipolar, 256 Hz, µV: FP1-F7, F7-T7, T7-P7, P7-O1, FP1-F3, F3-C3, C3-P3, P3-O1, FZ-CZ, CZ-PZ,
  FP2-F4, F4-C4, C4-P4, P4-O2, FP2-F8, F8-T8, T8-P8, P8-O2, P7-T7, T7-FT9, FT9-FT10, FT10-T8, T8-P8. (T8-P8
  appears twice in the original and is kept twice.)
- **Channels dropped:** five spacer channels labelled `-`, which are zero throughout the time range.
- **Annotations:** one event `seizure` at 96 s for 58 s. That is the seizure at 3367–3425 s of the original, as
  given in `chb22-summary.txt`.
- **What was changed:** cut to the time range above; the spacer channels removed; the header and annotation signal
  as described at the top. The samples are unchanged.
- **Citations:**
  - Guttag, J. (2010). CHB-MIT Scalp EEG Database (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2K01R
  - Shoeb, A. (2009). *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment*. PhD
    thesis, Massachusetts Institute of Technology. http://hdl.handle.net/1721.1/54669
  - The standard PhysioNet citation above.

## siena-PN10-1.edf

- **Dataset:** Siena Scalp EEG Database, version 1.0.0
- **Project page:** https://physionet.org/content/siena-scalp-eeg/1.0.0/
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/
- **Original file:** `PN10/PN10-1.edf`
- **Split:** PN10 is one of the three test patients of the Siena seizure head (PN03, PN10 and PN17).
- **Time range taken:** 7505–7654 s of the original (149 s; 149 data records of 1 s). This is 40 s before the
  seizure to 40 s after it.
- **Channels kept:** 31 referential EEG channels and one ECG channel, all 512 Hz, µV: EEG Fp1, EEG F3, EEG C3,
  EEG P3, EEG O1, EEG F7, EEG T3, EEG T5, EEG Fc1, EEG Fc5, EEG Cp1, EEG Cp5, EEG F9, EEG Fz, EEG Cz, EEG Pz,
  EEG F4, EEG C4, EEG P4, EEG O2, EEG F8, EEG T4, EEG T6, EEG Fc2, EEG Fc6, EEG Cp2, EEG Cp6, EEG F10, EEG FP2,
  EEG P9, EEG P10, EKG EKG.
- **Channels dropped:** SPO2, HR, PLET, MK, and the channels labelled `1`, `2`, `B`, `C`, `D`, `61`, `62`, `63`
  and `64`.
- **Annotations:** one event `seizure` at 40 s for 69 s. That is the seizure at 7545–7614 s of the original. These
  times come from `Seizures-list-PN10.txt` (seizure 1, file PN10-1.edf). The list gives clock times; they were
  converted to seconds after the file's start time, which is the same in the EDF header and in the list's
  "Registration start time".
- **What was changed:** cut to the time range above; the channels listed under "Channels dropped" removed; the
  header and annotation signal as described at the top. The samples are unchanged.
- **Citations:**
  - Detti, P. (2020). Siena Scalp EEG Database (version 1.0.0). PhysioNet. https://doi.org/10.13026/5d4a-j060
  - Detti, P., Vatti, G., & Zabalo Manrique de Lara, G. (2020). EEG synchronization analysis for seizure prediction:
    a study on data of noninvasive recordings. *Processes*, 8(7), 846. https://doi.org/10.3390/pr8070846
  - The standard PhysioNet citation above.

## hmc-SN131.edf

- **Dataset:** Haaglanden Medisch Centrum sleep staging database, version 1.1
- **Project page:** https://physionet.org/content/hmc-sleep-staging/1.1/
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/
- **Original files:** `recordings/SN131.edf` (signals) and `recordings/SN131_sleepscoring.edf` (sleep stages)
- **Split:** SN131 is one of the 24 test subjects of the HMC sleep-stage head (the last 24 recordings by id).
- **Time range taken:** 5400–9000 s of the original (60 min; 3600 data records of 1 s). It holds N2, N3, a short
  wake, N1, N2, the night's first REM run and the long wake after it: 37 epochs of wake, 10 of N1, 31 of N2, 13 of
  N3 and 29 of REM.
- **Channels kept:** EEG F4-M1, EEG C4-M1, EEG O2-M1, EEG C3-M2, all 256 Hz, µV, each with its recorded mastoid
  reference.
- **Channels dropped:** EMG chin, EOG E1-M2, EOG E2-M2, ECG.
- **Annotations:** the scoring file's 120 stage annotations (30 s epochs) that fall in the time range, with their
  labels unchanged (`Sleep stage W`, `Sleep stage N1`, `N2`, `N3`, `R`). The range starts and ends on epoch
  boundaries, so none is shortened. The scoring file's lights-off and lights-on markers fall outside the range and
  are not kept.
- **What was changed:** cut to the time range above; the channels listed under "Channels dropped" removed; the
  stage annotations moved from the separate scoring file into the recording's annotation signal; the header and
  annotation signal as described at the top. The samples are unchanged.
- **Citations:**
  - Alvarez-Estevez, D., & Rijsman, R. (2022). Haaglanden Medisch Centrum sleep staging database (version 1.1).
    PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/t79q-fr32
  - Alvarez-Estevez D, Rijsman RM (2021) Inter-database validation of a deep learning approach for automatic sleep
    scoring. PLoS ONE 16(8): e0256111. https://doi.org/10.1371/journal.pone.0256111
  - The standard PhysioNet citation above.

## The next four files

These are excerpts made the same way. Where the source is EDF (`eegmmidb-S090R04.edf`, `nmt-0000652.edf`), the kept
channels' digital samples and header fields are copied unchanged. Where the source is EEGLAB (`adftd-sub-007.edf`,
`adftd-sub-060.edf`), the conversion is described in that section. No age, sex, birth date or test score is kept.

## eegmmidb-S090R04.edf

- **Dataset:** EEG Motor Movement/Imagery Dataset, version 1.0.0
- **Project page:** https://physionet.org/content/eegmmidb/1.0.0/
- **Licence:** Open Data Commons Attribution License v1.0 (ODC-By 1.0),
  https://opendatacommons.org/licenses/by/1-0/
- **Original file:** `S090/S090R04.edf`. Its SHA-256 matches the project's `SHA256SUMS.txt`
  (`693e109389bc37367ab66ff558171a2fdbcf74bdcace569303e7da8c0f9f8a58`).
- **Split:** S090 is one of the 20 test subjects of the motor-imagery head (S090 to S109).
- **Time range taken:** the whole run, 0–123 s (123 data records of 1 s).
- **Channels kept:** all 64 EEG channels, 160 Hz, µV, with their original labels (`Fc5.`, `Fc3.`, … `Iz..`; the
  dots are part of the labels in the original file).
- **Channels dropped:** none. The original `EDF Annotations` signal is replaced by a new one carrying the relabelled
  events.
- **Annotations:** the run's 30 original events, with their onsets and durations unchanged and their codes
  replaced by plain words. Run 4 is task 2, "imagine opening and closing left or right fist", and in runs 3, 4, 7, 8,
  11 and 12 T1 marks the left fist and T2 the right fist (experimental protocol on the project page). The mapping:

  | Original code | Label in this file |
  | --- | --- |
  | `T0` | `rest` |
  | `T1` | `left fist imagery` |
  | `T2` | `right fist imagery` |

  The run holds 15 `rest`, 7 `left fist imagery` and 8 `right fist imagery` events, each 4.1 s.
- **What was changed:** the event codes relabelled as above; the header and annotation signal as described at the
  top. The samples are unchanged.
- **Citations:**
  - Schalk, G. (2009). EEG Motor Movement/Imagery Dataset (version 1.0.0). PhysioNet. RRID:SCR_007345.
    https://doi.org/10.13026/C28G6P
  - Schalk, G., McFarland, D.J., Hinterberger, T., Birbaumer, N., Wolpaw, J.R. BCI2000: A General-Purpose
    Brain-Computer Interface (BCI) System. IEEE Transactions on Biomedical Engineering 51(6):1034-1043, 2004.
    http://www.ncbi.nlm.nih.gov/pubmed/15188875
  - The standard PhysioNet citation:

    > Pollard, T., Moody, B. E., Lehman, L., Gow, B., Fernandes, C., Xie, C., Johnson, A., Mark, R. G., & Heldt, T.
    > (2026). PhysioNet as a global platform for biomedical research. *Nature Health*.
    > https://doi.org/10.1038/s44360-026-00096-z

## adftd-sub-007.edf and adftd-sub-060.edf

- **Dataset:** A dataset of EEG recordings from: Alzheimer's disease, Frontotemporal dementia and Healthy subjects
  (OpenNeuro ds004504; the files were taken from the current snapshot, 1.0.9)
- **Project page:** https://openneuro.org/datasets/ds004504
- **Licence:** CC0 (the `License` field of the dataset's `dataset_description.json`), Creative Commons CC0 1.0
  Universal, https://creativecommons.org/publicdomain/zero/1.0/
- **Original files:** `sub-007/eeg/sub-007_task-eyesclosed_eeg.set` (group A, Alzheimer's disease, in
  `participants.tsv`) and `sub-060/eeg/sub-060_task-eyesclosed_eeg.set` (group C, healthy control). Both are
  single-file EEGLAB sets with no `.fdt`. Their MD5 sums match the checksums (ETags) the OpenNeuro bucket lists for
  them (`1cb36e1dfe5c4b5c564fd9a6a66675ba`, `ac10267dfa6e6ea2fef2ef86913ce765`).
- **Split:** sub-007 and sub-060 are both test subjects of the dementia head (18 test subjects).
- **Time range taken:** 60–240 s of each original (180 s; 180 data records of 1 s). These are the unprocessed
  recordings, not the `derivatives` folder.
- **Channels kept:** all 19, 500 Hz, µV: Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, Fz, Cz,
  Pz, in the original order and with the original labels. The prefiltering field is `HP:0.4Hz LP:50Hz`, from the
  `SoftwareFilters` entry ("0.4 - 50") of each recording's `_eeg.json`.
- **Conversion from EEGLAB:** the samples were read with MNE (`mne.io.read_raw_eeglab`) and written as 16-bit EDF.
  Each channel has its own physical range, −R to +R µV, where R is that channel's largest absolute value in the
  excerpt rounded up to the next whole µV. Digital −32768 to 32767 covers that range, so the quantisation step is
  2R / 65535 µV, and every sample is within half a step of the source. The steps are:
  - `adftd-sub-007.edf`: 0.0073 µV (T6, R = 240) to 0.0148 µV (Fp2, R = 485).
  - `adftd-sub-060.edf`: 0.0069 µV (C3, R = 226) to 0.0460 µV (O2, R = 1507).
  These are far below the 0.1 µV of a typical clinical amplifier. No filtering or resampling was done.
- **Annotations:** one recording-level event over the whole excerpt (onset 0 s, duration 180 s), giving the group in
  `participants.tsv`: `Alzheimer's disease` for sub-007 (group A) and `Healthy control` for sub-060 (group C). Age,
  sex and MMSE are not kept.
- **What was changed:** cut to the time range above; converted to EDF as described; the header and annotation signal
  as described at the top.
- **Citations** (the dataset's "HowToAcknowledge" asks for the first two, and lists the third as complementary):
  - Miltiadous, A., Tzimourta, K. D., Afrantou, T., Ioannidis, P., Grigoriadis, N., Tsalikakis, D. G., Angelidis,
    P., Tsipouras, M. G., Glavas, E., Giannakeas, N., & Tzallas, A. T. (2023). A Dataset of Scalp EEG Recordings of
    Alzheimer’s Disease, Frontotemporal Dementia and Healthy Subjects from Routine EEG. Data, 8(6), 95. doi:
    10.3390/data8060095
  - Miltiadous, A., Gionanidis, E., Tzimourta, K. D., Giannakeas, N., & Tzallas, A. T. (2023). DICE-net: A Novel
    Convolution-Transformer Architecture for Alzheimer Detection in EEG Signals. IEEE Access, 1–1. doi:
    10.1109/ACCESS.2023.3294618
  - Miltiadous, A., Ntetska, A., Aspiotis, V., Moustakli, E., Tsipouras, M. G., Tzallas, A. T., Giannakeas, N.,
    Glavas, E., Angelidis, P., & Tzimourta, K. D. (2026). The AHEPA EEG benchmark: setting the standard for machine
    learning in dementia diagnosis, a scoping review. Cognitive Neurodynamics, 20(1).
    https://doi.org/10.1007/s11571-026-10464-w
  - The dataset's DOI, as `dataset_description.json` gives it: doi:10.18112/openneuro.ds004504.v1.0.9

## nmt-0000652.edf

- **Dataset:** NMT-Events: A Scalp EEG Dataset with Fine-Grained Temporal and Channel-Level Annotations of Abnormal
  Events, version 1.0
- **Project page:** https://zenodo.org/records/21630052 (https://doi.org/10.5281/zenodo.21630052)
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/ (the record's licence field, and its "Licence" section: "Users may
  copy, share, and adapt the dataset … provided that appropriate credit is given to the dataset creators, the Zenodo
  dataset record is cited, and the related publication is acknowledged")
- **Original files:** `NMT-Events/edf/Abnormal EDF Files/0000652.edf` and its event list
  `NMT-Events/csv/SW & SSW CSV Files/652.csv`, members of `NMT-Events.zip`. The recording was extracted from a copy
  of the zip with `unzip`, which checks each member's CRC-32.
- **Split:** recording 0000652 is in the test split of all four NMT heads (abnormal recording, event, event side and
  event type).
- **Time range taken:** 0–240 s of the original (240 s; 240 data records of 1 s). The recording is 1200 s long.
- **Channels kept:** all 21, 200 Hz: FP1, FP2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, FZ, PZ, CZ,
  A1, A2. Their header fields are copied unchanged. The physical dimension says `uV`, but the physical ranges are
  only about ±2.4 to ±6.7, so the stored unit looks larger than µV. This is as in the original.
- **Annotations:** the 35 events of `652.csv` that lie wholly inside the excerpt (the csv has 143). Each label is the
  csv's `Comment` followed by its `Channel names` in brackets, for example `spike and wave (F7 F8)` or
  `delta waves (FZ)`. The csv gives clock times; onsets are those times minus the csv's `File Start`
  (14:29:23), the rule the viewer's `nmt-events` adapter uses. The first event is at 11.37 s and the last ends at
  234.97 s. The csv's `Gender` and `Age` columns are not kept. The excerpt holds 23 `delta waves` events and 12
  `spike and wave` events, most of them frontal. The recording is in the release's abnormal folder.
- **What was changed:** cut to the time range above; the events moved from the csv into the recording's annotation
  signal; the header and annotation signal as described at the top. The original header's start time differs from
  the csv's `File Start`; neither is kept. The samples are unchanged.
- **Citations** (the record asks that the Zenodo record be cited and the related publication acknowledged):
  - Alqarni, M. A., Masood, H., Khan, H. A., Kamboh, A. M., Shafait, S., & Shafait, F. (2024). NMT-Events: A Scalp
    EEG Dataset with Fine-Grained Temporal and Channel-Level Annotations of Abnormal Events (Version 1.0) [Dataset].
    Zenodo. https://doi.org/10.5281/zenodo.21630052
  - Mohammad Ali Alqarni et al. “NeuroAssist: Open-Source Automatic Event Detection in Scalp EEG.” IEEE Access,
    Volume 12, 2024. DOI: 10.1109/ACCESS.2024.3492673
