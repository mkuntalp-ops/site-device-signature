# Data sources (verified 2026-12-30)

Every volume, licence and column name below was read from the official record, not from memory or
secondary summaries.

## PTB-XL v1.0.3

- Record: <https://physionet.org/content/ptb-xl/1.0.3/>
- Volume: **21,799 records / 18,869 patients**, 10 s, 12-lead, 500 Hz and 100 Hz.
- Metadata columns used by this project: `patient_id`, `device`, `site`, `nurse`, `validated_by`,
  `recording_date`, `scp_codes`, `static_noise`, `baseline_drift`, `electrodes_problems`, `pacemaker`,
  `strat_fold`, `filename_lr`, `filename_hr`.
- Device families present: AT-6, CS-12, CS100, AT-60 (4); sites: 51 distinct codes.
- Licence: **CC BY 4.0**, open access.
- Limitation: single German centre, recordings 1984–2001, 126 patients recorded on more than one
  device — the within-patient cross-device natural experiment is therefore **too small** in PTB-XL
  (see `docs/GATE_RESULTS.md`).

Download:

```bash
wget -r -N -c -np -nH --cut-dirs=1 -P "$PTBXL_ROOT" \
  https://physionet.org/files/ptb-xl/1.0.3/
```

## PTB-XL+ v1.0.1 (fiducial ground truth)

- Record: <https://physionet.org/content/ptb-xl-plus/1.0.1/>
- Contents: ECG features from two commercial + one open-source algorithm, **ECGDeli fiducial points
  per lead**, median beats, Marquette 12SL statements.
- Licence: **CC BY 4.0**.
- Role: objective interval-level ground truth for attribution mass (P/QRS/ST/T).

## MIMIC-IV-ECG v1.0

- Record: <https://physionet.org/content/mimic-iv-ecg/1.0/>
- Volume: **~800,000 ECGs / ~160,000 unique patients**, 12-lead, 10 s, 500 Hz, BIDMC, 2008–2019.
- Licence: **ODbL v1.0, open access** (the release page states the project access was changed from
  credentialed to open; ~5% of ECGs are withheld as a hidden test set).
- `record_list.csv` columns: `subject_id, study_id, file_name, ecg_time, path`.
- `machine_measurements.csv` columns: `subject_id, study_id, cart_id, ecg_time, report_0..report_17,
  bandwidth, filtering, rr_interval, p_onset, p_end, qrs_onset, qrs_end, t_end, p_axis, qrs_axis,
  t_axis`.
- Why it matters: `cart_id` is a de-identified device/cart identifier, `bandwidth` + `filtering` are a
  directly documented acquisition-chain signature, and `qrs_onset/qrs_end/t_end` give per-record
  interval spans without needing a second dataset.
- Limitation: single centre, machine-clock timestamps are not externally synchronised.
- Free-text cardiologist reports live in MIMIC-IV-Note, which **is** credentialed; this project does
  not use them and derives labels from the open machine report fields only.

Download (measurements only, 183 MB — enough for the gate and the device audit):

```bash
curl -L -o "$MIMIC_ECG_ROOT/machine_measurements.csv" \
  https://physionet.org/files/mimic-iv-ecg/1.0/machine_measurements.csv
```

## Chapman-Shaoxing (PhysioNet `ecg-arrhythmia` v1.0.0)

- Record: <https://physionet.org/content/ecg-arrhythmia/1.0.0/>
- Volume: release description states **45,152 ECGs** (structure: 46 folders × 10 subfolders × 100
  records, confirmed by directory inspection); the peer-reviewed description covers the first
  **10,646** records (Zheng et al., *Sci Data* 2020, <https://doi.org/10.1038/s41597-020-0386-x>).
- Licence: **CC BY 4.0**; labels are physician-validated rhythm/conduction diagnoses with a
  SNOMED-CT mapping file.
- Role: secondary external cohort; requires label harmonisation to the PTB-XL superclass space.

## CODE-15% (Zenodo)

- Record: <https://doi.org/10.5281/zenodo.4916206>
- Volume: **345,779 exams / 233,770 patients**, Telehealth Network of Minas Gerais, 2010–2016.
- Licence: **CC BY 4.0**. Labels: 1dAVb, RBBB, LBBB, sinus bradycardia, AF, sinus tachycardia.
- Critical limitation: **exam-level identifiers only, no patient ID** — patient-disjoint splits cannot
  be guaranteed. Use for secondary external validation only, with this disclosed.

## Finding a dataset on a local disk

```bash
site-signature doctor --root /media/kioxia --max-depth 5
```

Recognises: PTB-XL (`ptbxl_database.csv` + `scp_statements.csv`), PTB-XL+ (`fiducial_points/`,
`features/`, `median_beats/`), MIMIC-IV-ECG (`machine_measurements.csv`, `record_list.csv`), Chapman
(`WFDBRecords/`, `ConditionNames_SNOMED-CT.csv`, `RECORDS`), CODE-15% (`exams.csv`), and the
PhysioNet/CinC 2020 bundle (`ptb-xl/`, `cpsc_2018/`, `georgia/`). Reports record counts, on-disk size,
missing waveform directories, licence-relevant notes, and archives that still need extraction.

## Not used

- MIMIC-IV-Note free-text ECG reports (credentialed access).
- Anything requiring payment or negotiated access.
