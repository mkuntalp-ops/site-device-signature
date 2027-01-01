from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from site_signature.cli import run_gates, run_pilot
from site_signature.config import Config


def test_pilot_runs_end_to_end(tmp_path: Path) -> None:
    config = Config.load()
    payload = run_pilot(
        config,
        out_dir=tmp_path,
        n_patients=40,
        records_per_patient=2,
        strengths=(0.0, 1.0, 3.0),
        seed=21,
    )
    assert np.isfinite(payload["reference_auroc"])
    assert len(payload["targets"]) == 3
    assert "cart_share" in payload["variance_decomposition"]
    assert payload["faithfulness"]["integrated_gradients_deletion_auc"] <= payload["faithfulness"]["random_deletion_auc"]
    written = json.loads((tmp_path / "pilot.json").read_text(encoding="utf-8"))
    assert written["seed"] == 21
    assert (tmp_path / "pilot.md").exists()


def test_gates_on_synthetic_cohort(tmp_path: Path) -> None:
    config = Config.load()
    report = run_gates(
        config,
        "synthetic",
        out_dir=tmp_path,
        with_probe=True,
        n_patients=60,
        records_per_patient=3,
        device_strength=1.0,
    )
    assert report["dataset"] == "synthetic"
    assert report["repeat"]["n_patients"] == 60
    assert report["signatures"]["device"]["n_device_values"] == 5
    assert report["decision"]["verdict"] == "NO-GO"
    assert "cart_probe_auroc" in report
    assert (tmp_path / "gates_synthetic.md").exists()
