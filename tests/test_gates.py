from __future__ import annotations

import numpy as np
import pandas as pd

from site_signature.config import GateThresholds
from site_signature.gates import (
    check_thresholds,
    compute_gates,
    cramers_v,
    pair_stats,
    render_markdown,
    repeat_stats,
)


def synthetic_frame() -> pd.DataFrame:
    rows = [
        ("r1", "p1", "DEV-A", "NORM", "2015-01-01 08:00"),
        ("r2", "p1", "DEV-A", "NORM", "2015-01-01 14:00"),
        ("r3", "p1", "DEV-B", "MI", "2015-01-09 09:00"),
        ("r4", "p2", "DEV-B", "MI", "2015-02-01 09:00"),
        ("r5", "p2", "DEV-B", "MI", "2015-02-02 09:00"),
        ("r6", "p3", "DEV-A", "NORM", "2015-03-01 09:00"),
    ]
    frame = pd.DataFrame(rows, columns=["record_id", "patient_id", "device", "label", "timestamp"])
    frame["site"] = "1"
    frame["acquisition"] = frame["device"] + "|gain"
    return frame


def test_repeat_stats_counts_patients() -> None:
    stats = repeat_stats(synthetic_frame())
    assert stats["n_records"] == 6
    assert stats["n_patients"] == 3
    assert stats["patients_ge2"] == 2
    assert stats["max_records_per_patient"] == 3


def test_pair_stats_splits_same_and_different_labels() -> None:
    stats = pair_stats(synthetic_frame(), max_gap_hours=48.0)
    assert stats["pairs_same_label"] == 2
    assert stats["pairs_diff_label"] == 0
    wide = pair_stats(synthetic_frame(), max_gap_hours=24 * 10.0)
    assert wide["pairs_diff_label"] == 2


def test_cramers_v_detects_perfect_and_absent_association() -> None:
    perfect = cramers_v(np.array(["a", "a", "b", "b"]), np.array(["x", "x", "y", "y"]))
    assert perfect > 0.99
    weak = cramers_v(np.array(["a", "a", "b", "b"]), np.array(["x", "y", "x", "y"]))
    assert weak < 1e-6


def test_compute_gates_reports_signature_and_confounding() -> None:
    report = compute_gates(synthetic_frame(), cart_probe_auroc=0.91)
    assert report["repeat"]["n_patients"] == 3
    assert report["signatures"]["device"]["n_device_values"] == 2
    assert "device_label_cramers_v" in report["confounding"]
    assert report["cart_probe_auroc"] == 0.91
    assert report["within_patient"]["patients_multiple_device"] == 1


def test_thresholds_flag_small_cohorts() -> None:
    report = compute_gates(synthetic_frame())
    decision = check_thresholds(report, GateThresholds())
    assert decision["verdict"] == "NO-GO"
    assert "repeat_patients" in decision["failed"]
    relaxed = GateThresholds(
        min_repeat_patients=1,
        min_pairs_same_label=1,
        min_pairs_diff_label=0,
        min_cart_values=2,
        max_cart_share=0.9,
    )
    assert check_thresholds(report, relaxed)["verdict"] == "GO"


def test_markdown_renders_verdict() -> None:
    report = compute_gates(synthetic_frame())
    report["decision"] = check_thresholds(report, GateThresholds())
    text = render_markdown(report, "unit-test")
    assert "Verdict: NO-GO" in text
    assert "repeat.patients_ge2" in text
