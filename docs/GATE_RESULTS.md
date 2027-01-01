# Gate results

Reproduce with:

```bash
site-signature gates --dataset ptbxl --data-root "$PTBXL_ROOT" --out reports
site-signature gates --dataset mimic  --data-root "$MIMIC_ECG_ROOT" --out reports
```

Thresholds are the pre-registered ones in `configs/default.yaml` / `docs/PREREGISTRATION.md`.

## PTB-XL v1.0.3 — full metadata (n = 21,799 records)

| Metric | Value |
|---|---|
| records / patients | 21,799 / 18,869 |
| patients with ≥2 ECGs / ≥3 ECGs | 2,111 / 521 |
| max records per patient | 10 |
| within-48 h pairs (same / different label) | 632 (381 / 251) |
| median gap of repeat pairs | 22.5 h |
| device families (max share) | 4 (AT-6 35.6%) |
| sites | 51 (site 0: 41.0%) |
| acquisition variants (`device` string) | 11 |
| Cramér's V: device ↔ label | 0.137 |
| Cramér's V: site ↔ label | 0.073 |
| Cramér's V: acquisition ↔ label | 0.150 |
| patients recorded on >1 device | 126 (0.67%) |
| patients recorded on >1 site | 46 (0.24%) |

**Verdict: NO-GO** — fails repeat-patient (2,111 < 10,000), same-label pairs (381 < 2,000),
different-label pairs (251 < 2,000) and device cardinality (4 < 5).

Interpretation: PTB-XL cannot carry the within-patient natural experiment for Aim 3 (only 126 patients
ever change device), but it **can** carry Aims 1–2 as a device/site audit: four device families, 51
sites, documented acquisition strings, and mild-but-real device–label confounding (V = 0.14) that has to
be adjusted for rather than assumed away.

## MIMIC-IV-ECG v1.0 — 208,538-record slice (n_patients = 41,969)

Slice provenance: `machine_measurements.csv` (183 MB) download stalled at 47.7 MB in this sandbox
(PhysioNet throughput ≈20 KB/s), so the numbers below come from the valid CSV prefix of that file
(208,538 complete rows, ~12% of the expected ~800k, ordered by `subject_id`). They are **not** a random
sample and must be re-reported on the full file before registration.

| Metric | Value |
|---|---|
| records / patients | 208,538 / 41,969 |
| patients with ≥2 ECGs / ≥3 ECGs | 26,978 / 19,284 |
| max records per patient | 260 |
| within-48 h pairs (same / different label) | 98,181 (56,703 / 41,478) |
| median gap of repeat pairs | 14.1 h |
| distinct carts (max share) | 154 (13.4%) |
| acquisition variants (`bandwidth`\|`filtering`) | 7 (largest 77.8%) |
| Cramér's V: cart ↔ label | 0.238 |
| Cramér's V: acquisition ↔ label | 0.212 |
| patients recorded on >1 cart | 24,587 (58.6%) |
| patients recorded on >1 acquisition setting | 13,854 (33.0%) |

**Verdict: GO** — all five pre-registered checks pass.

Interpretation: MIMIC-IV-ECG supplies exactly what PTB-XL lacks — 24,587 patients whose ECGs cross
carts, 98k repeat pairs within 48 h, and 154 carts with no dominant device. The acquisition-chain
signature is directly observable (`bandwidth`/`filtering`), and it is confounded with diagnosis
(V = 0.21–0.24), so the audit must adjust for class prevalence rather than compare raw attribution mass
across devices.

## What this changes in the plan

1. Aim 3 (label-free monitoring) runs on **MIMIC-IV-ECG only**; PTB-XL supplies development and the
   cross-cohort transport test for Aims 1–2. This is the pre-declared fallback logic, now resolved by
   data rather than by preference.
2. Device–label confounding is not hypothetical (V = 0.14 PTB-XL, 0.24 MIMIC). Every device comparison
   needs a within-patient or class-stratified design; `variance.decompose` already separates cart from
   subject variance for this reason.
3. The cross-cart natural experiment needs no new labels and no clinician time, which keeps the study
   inside the "open data, no new annotation" constraint.

## Open items

- Re-run the MIMIC gate on the full `machine_measurements.csv` (target: ~800k rows / ~160k patients).
- Add the cart-probe AUROC to the MIMIC report once waveform access is wired (`io/mimic.load_signals`),
  because the probe needs signals, not metadata.
- Add Chapman-Shaoxing and CODE-15% gate rows once those cohorts are downloaded; CODE-15% will report
  its exam-level-only limitation in the same table.
