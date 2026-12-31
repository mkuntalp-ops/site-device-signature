# site-device-signature — SIGNAL-OR-SITE

Acquisition **site/device signature** auditing and **label-free explanation monitoring** for
explainable AI-ECG. Working code for the study design labelled "SIGNAL-OR-SITE" (iteration 4 of the
research-idea review).

The question the code answers, in three parts:

1. Can an ECG model's **recording chain** (device family, cart, acquisition bandwidth/filter settings)
   be recovered from the waveform alone, and how much of its predictions and attributions does that
   chain explain?
2. Does attributing model behaviour to the acquisition chain survive **cross-cohort transport**
   (PTB-XL → MIMIC-IV-ECG → Chapman-Shaoxing)?
3. Can **explanation-based drift** flag cohort/subgroup degradation without labels, better than
   entropy or confidence?

## Status

| Component | State |
|---|---|
| Disk inventory (`doctor`) | working, 6 dataset layouts recognised, tested |
| Dataset adapters (PTB-XL, MIMIC-IV-ECG, synthetic) | working, verified against real metadata schemas |
| Go/no-go gate statistics | ran on real PTB-XL (NO-GO) and a 208k-record MIMIC slice (GO) — see `docs/GATE_RESULTS.md` |
| Patient-disjoint / subject-disjoint splits | working, tested |
| Attribution suite (saliency, G×I, IG, SmoothGrad, occlusion) | working, tested |
| Faithfulness (deletion/insertion), interval mass, band mass | working, tested |
| Cart probe (waveform → device) | working, 0.97 AUROC on planted signature |
| Variance decomposition (cart vs subject) | working, tested |
| Label-free monitor + detector AUROC | working, tested |
| Synthetic end-to-end pilot | `make pilot` |
| PyTorch ResNet1D adapter | written, untested (no torch in this sandbox) |
| Real-waveform training | not started (needs PTB-XL + MIMIC signal download) |

`reports/pilot.md` and `reports/gates_ptbxl.md` are generated artefacts from the runs described in
`docs/GATE_RESULTS.md`.

## Install

```bash
python3 -m pip install -e ".[dev]"          # core: numpy, pandas, scikit-learn, pyyaml, pytest
python3 -m pip install -e ".[signals]"      # + wfdb/scipy for reading WFDB waveforms
python3 -m pip install -e ".[deep]"         # + torch for ResNet1D
python3 -m pytest                            # 38 tests, ~20 s
```

## Data layout

Paths come from `configs/default.yaml` (`${PTBXL_ROOT}`, `${MIMIC_ECG_ROOT}`, ...) or from
`--data-root`. See `docs/DATA.md` for verified dataset facts, licences and download commands.

```
$PTBXL_ROOT/
  ptbxl_database.csv          # metadata: device, site, nurse, scp_codes, recording_date
  scp_statements.csv
  records100/  records500/    # WFDB waveforms

$MIMIC_ECG_ROOT/
  machine_measurements.csv    # cart_id, ecg_time, bandwidth, filtering, reports, intervals
  record_list.csv
  files/                      # WFDB waveforms
```

## Commands

```bash
# what is actually on this disk / mount? (run this first)
site-signature doctor --root /media/kioxia --max-depth 5

# go/no-go gate statistics
PYTHONPATH=src python3 -m site_signature.cli gates --dataset ptbxl --data-root "$PTBXL_ROOT"
PYTHONPATH=src python3 -m site_signature.cli gates --dataset mimic --data-root "$MIMIC_ECG_ROOT"
PYTHONPATH=src python3 -m site_signature.cli gates --dataset synthetic --with-probe

# end-to-end mechanism check on synthetic cohorts (no external data needed)
PYTHONPATH=src python3 -m site_signature.cli pilot --out reports --n-patients 150 --records-per-patient 3
```

Each command writes `reports/<name>.json` (machine readable) and `reports/<name>.md` (human readable).

## What the pilot shows (synthetic, mechanism only)

Device signature strength is escalated from 0 to 4 while the physiological label distribution is
fixed. Macro AUROC falls 0.99 → 0.52; attribution drift rises 0.035 → 0.157; mean predictive entropy
barely moves (0.0025 → 0.0000). Detection AUROC against the label-based degradation event:
attribution drift **1.000**, entropy shift **0.286**, confidence shift **0.286**.

This is a designed demonstration that the metric *can* separate device shift from entropy drift. It is
not evidence about real ECGs; that requires the real-cohort runs. Faithfulness behaves as expected:
deletion AUC 0.255 for integrated gradients vs 0.829 for random attribution.

## Repo map

```
src/site_signature/
  config.py        config + gate thresholds (yaml, env-var paths)
  labels.py        PTB-XL superclasses, MIMIC report → label rules, harmonisation
  splits.py        patient/group-disjoint folds with leakage assertions
  gates.py         repeat/pair/signature statistics, Cramér's V, threshold verdict
  probe.py         spectral fingerprint + device classifier (subject-grouped CV)
  attribution.py   five attribution methods over a `Predictor` protocol
  metrics.py       deletion/insertion AUC, interval mass, band mass, agreement
  variance.py      η² decomposition: cart vs subject vs residual
  monitor.py       JS-divergence drift features, entropy/confidence baselines, detector AUROC
  io/ptbxl.py      metadata + waveform adapter (device/site/acquisition columns)
  io/mimic.py      machine_measurements adapter, cart_id, interval spans
  io/synthetic.py  ECG generator with planted class + device signature
  models/base.py   numpy softmax reference model with analytic input gradients
  models/torch_models.py  ResNet1D + TorchPredictor adapter
  doctor.py        disk inventory: dataset detection, record counts, archives
  cli.py           `doctor`, `gates` and `pilot` commands
docs/              data facts, pre-registration draft, gate results
```

Design constraint everywhere: every metric must be computable **without new labelling**, and every
split must be **patient-disjoint** (asserted in tests).

## Next steps

1. Download PTB-XL 100 Hz waveforms and MIMIC-IV-ECG waveforms; train ResNet1D patient-disjoint.
2. Replace the synthetic probe cohort with real device/cart strata; report cart-probe AUROC and the
   cart share of prediction and attribution variance.
3. Causal ablation: band-stop device-characteristic components, re-measure interval attribution mass
   against PTB-XL+ ECGDeli fiducials and MIMIC machine intervals.
4. Run the monitor comparison on real cohorts and freeze the pre-registration before touching
   MIMIC-IV-ECG, per `docs/PREREGISTRATION.md`.
