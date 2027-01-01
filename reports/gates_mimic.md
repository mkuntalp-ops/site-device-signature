# Gate report: mimic (n=208538)

| Metric | Value |
|---|---|
| repeat.n_records | 208538 |
| repeat.n_patients | 41969 |
| repeat.patients_ge2 | 26978 |
| repeat.patients_ge3 | 19284 |
| repeat.max_records_per_patient | 260 |
| repeat.median_records_per_patient | 2.0 |
| pairs.pairs_within_gap | 98181 |
| pairs.pairs_same_label | 56703 |
| pairs.pairs_diff_label | 41478 |
| pairs.share_diff_label | 0.4224646316497082 |
| pairs.max_gap_hours | 48.0 |
| pairs.median_gap_hours | 14.083333333333334 |
| device.n_device_values | 154 |
| device.max_device_share | 0.13367827446316738 |
| device.top_device | 6632385=27877, 6848296=8969, 6752764=8839, 6672155=8724, 6097533=7227 |
| site.n_site_values | 1 |
| site.max_site_share | 1.0 |
| site.top_site | bidmc=208538 |
| acquisition.n_acquisition_values | 7 |
| acquisition.max_acquisition_share | 0.7781747211539384 |
| acquisition.top_acquisition | 0.005-150 Hz|60 Hz notch Baseline filter=162279, 0.0005-150 Hz|<not specified>=27877, 0.05-150 Hz|60 Hz notch Baseline filter=13364, 0.005-150 Hz|Baseline filter=3244, 0.0005-150 Hz|60 Hz notch Baseline filter=1087 |
| confounding.device_label_cramers_v | 0.2376649556058738 |
| confounding.site_label_cramers_v | nan |
| confounding.acquisition_label_cramers_v | 0.21155716835709734 |
| within_patient.patients_multiple_device | 24587 |
| within_patient.share_patients_multiple_device | 0.5858371655269365 |
| within_patient.patients_multiple_site | 0 |
| within_patient.share_patients_multiple_site | 0.0 |
| within_patient.patients_multiple_acquisition | 13854 |
| within_patient.share_patients_multiple_acquisition | 0.3301007886773571 |

**Verdict: GO**
- repeat_patients: pass
- pairs_same_label: pass
- pairs_diff_label: pass
- device_cardinality: pass
- device_share: pass
