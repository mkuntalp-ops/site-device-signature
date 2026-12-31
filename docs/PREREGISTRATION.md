# Pre-registration draft — SIGNAL-OR-SITE

Status: **draft, not registered**. Register (OSF) before touching MIMIC-IV-ECG waveforms.
Deviations after registration get logged in `docs/DEVIATIONS.md`.

## Question

In open-data AI-ECG models, what fraction of (i) cross-cohort performance loss and (ii) attribution
mass is attributable to acquisition-site/device signature rather than cardiac physiology, and can
explanation-based invariance metrics detect degradation before labels arrive, more sensitively than
prediction-only monitors?

## Aims

- **Aim 1 (descriptive).** Quantify device/cart recoverability from the waveform and the share of
  prediction and attribution variance explained by cart versus subject.
- **Aim 2 (causal).** Ablate device-characteristic signal components and measure the effect on
  cross-cohort AUROC and on interval-attribution alignment.
- **Aim 3 (monitoring).** Test whether label-free attribution-drift scores detect cohort/subgroup
  degradation, compared with entropy and confidence-shift baselines.

## Cohorts and splits

| Cohort | Role | Split rule |
|---|---|---|
| PTB-XL v1.0.3 | development | patient-disjoint (`patient_id`), 10 folds; official `strat_fold` reported only as a sensitivity analysis |
| MIMIC-IV-ECG v1.0 | primary external | subject-disjoint (`subject_id`); `cart_id` never shared between train and test for the cart-disjoint analysis |
| Chapman-Shaoxing | secondary external | patient identifier where available; label space harmonised to NORM/MI/STTC/CD/HYP |
| CODE-15% | secondary external | exam-level only — **declared leakage risk**, reported separately, never used as primary evidence |

No record from a patient in training appears in any test set. `splits.assert_disjoint` is called in
tests and in every pipeline entry point.

## Models

Primary: 1D ResNet (12 leads, 100 Hz resampled, 10 s), 5-class PTB-XL superclass task plus a binary AF
task. Secondary: transformer baseline. Labels for MIMIC come from the open machine report fields
(`report_0..report_17`) mapped by a fixed, pre-specified keyword table in `labels.py`.

## Explanations

Methods fixed in advance: saliency, gradient×input, integrated gradients (16 steps, zero baseline),
SmoothGrad (8 samples, σ=0.02·SD), occlusion (window 25, stride 12). No method selected post hoc on the
basis of the outcome.

## Metrics

- Faithfulness: deletion AUC (lower is better) and insertion AUC, 20 steps.
- Interval alignment: attribution mass inside P/QRS/ST-T spans; spans from PTB-XL+ ECGDeli fiducials
  and from MIMIC machine intervals.
- Invariance: agreement (Pearson, cosine, top-10% overlap) between attribution maps of repeated ECGs of
  the same patient with an unchanged label within 48 h, versus changed-label pairs.
- Device/site: cart-probe AUROC (subject-grouped CV), η² variance decomposition (cart, subject,
  residual).
- Monitoring: JS divergence of band-mass and interval-mass distributions, plus entropy and confidence
  shifts as baselines; detector AUROC against a label-based degradation event.

## Primary outcomes

1. **Site-attributable fraction**: proportion of the cross-cohort macro-AUROC loss that is recovered by
   device-signature ablation, with patient-clustered bootstrap 95% CI (2,000 resamples).
2. **Monitor detection AUROC**: AUROC of the attribution-drift score for detecting cohorts/subgroups
   whose macro AUROC falls by ≥0.02 relative to the development cohort.

## Pre-specified success criteria

- Aim 1: cart-probe AUROC ≥ 0.70 with subject-grouped CV, and cart share of variance > 0.10.
- Aim 2: site-attributable fraction with 95% CI excluding 0.
- Aim 3: attribution-drift detection AUROC exceeds the best prediction-only baseline by ≥0.10.

## Gate (before Aim 3 runs)

| Check | Threshold | Source |
|---|---|---|
| patients with ≥2 ECGs | ≥ 10,000 | MIMIC-IV-ECG |
| within-48 h pairs, same label | ≥ 2,000 | MIMIC-IV-ECG |
| within-48 h pairs, different label | ≥ 2,000 | MIMIC-IV-ECG |
| distinct carts | ≥ 5 | MIMIC-IV-ECG |
| largest cart share | ≤ 0.60 | MIMIC-IV-ECG |
| cart-probe AUROC | ≥ 0.70 | MIMIC-IV-ECG |

If any gate fails, **the study reduces to Aim 1 + Aim 2 (the "site-signature audit" paper)** and Aim 3
is reported as not pursued, with the failed gate statistic as the stated reason. This fallback is
declared in advance so that a null Aim 3 cannot be reframed as a null whole.

## Subgroups and fairness

Pre-specified: sex, age decade, and class prevalence. Subgroup AUROC and subgroup monitor scores are
reported with clustered CIs; no subgroup claim is made without a pre-specified comparison.

## Known limitations (declared up front)

- MIMIC-IV-ECG is single-centre; `cart_id` conflates device, cart, and era, so the site-attributable
  fraction is a **lower bound** on site effects.
- Machine intervals and machine report labels are algorithmic, not adjudicated.
- Chapman's label space differs; harmonisation is imperfect by construction.
- CODE-15% cannot be split by patient.
- Synthetic pilot results are a mechanism check, never evidence about real ECGs.

## Ethics and data governance

No new patient contact; all data are de-identified open releases used under CC BY 4.0 / ODbL 1.0. No
re-identification attempts, no record-level linkage published, no free-text MIMIC-IV-Note content used.
Code and derived aggregate statistics are released publicly; artefact files that could enable
re-identification are excluded from release.
