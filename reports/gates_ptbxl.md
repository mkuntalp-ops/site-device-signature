# Gate report: ptbxl (n=21799)

| Metric | Value |
|---|---|
| repeat.n_records | 21799 |
| repeat.n_patients | 18869 |
| repeat.patients_ge2 | 2111 |
| repeat.patients_ge3 | 521 |
| repeat.max_records_per_patient | 10 |
| repeat.median_records_per_patient | 1.0 |
| pairs.pairs_within_gap | 632 |
| pairs.pairs_same_label | 381 |
| pairs.pairs_diff_label | 251 |
| pairs.share_diff_label | 0.3971518987341772 |
| pairs.max_gap_hours | 48.0 |
| pairs.median_gap_hours | 22.548055555555557 |
| device.n_device_values | 4 |
| device.max_device_share | 0.35630074774072207 |
| device.top_device | AT-6=7767, CS-12=6926, CS100=6140, AT-60=966 |
| site.n_site_values | 51 |
| site.max_site_share | 0.4101105555300702 |
| site.top_site | 0.0=8940, 1.0=6294, 2.0=5075, 3.0=576, 4.0=100 |
| acquisition.n_acquisition_values | 11 |
| acquisition.max_acquisition_share | 0.28166429652736363 |
| acquisition.top_acquisition | CS100|CS100    3=6140, CS-12|CS-12=4048, AT-6|AT-6 C 5.5=3950, CS-12|CS-12   E=2878, AT-6|AT-6     6=2273 |
| confounding.device_label_cramers_v | 0.13709258929706 |
| confounding.site_label_cramers_v | 0.07343239977068015 |
| confounding.acquisition_label_cramers_v | 0.1500485910420333 |
| within_patient.patients_multiple_device | 126 |
| within_patient.share_patients_multiple_device | 0.006677619375695585 |
| within_patient.patients_multiple_site | 46 |
| within_patient.share_patients_multiple_site | 0.0024378610419206106 |
| within_patient.patients_multiple_acquisition | 174 |
| within_patient.share_patients_multiple_acquisition | 0.00922147437596057 |

**Verdict: NO-GO**
- repeat_patients: FAIL
- pairs_same_label: FAIL
- pairs_diff_label: FAIL
- device_cardinality: FAIL
- device_share: pass
