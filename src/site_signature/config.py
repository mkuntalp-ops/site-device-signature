from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def _path(value: Any) -> Path | None:
    if value in (None, "", "None"):
        return None
    text = os.path.expandvars(str(value))
    if "$" in text:
        return None
    return Path(os.path.expanduser(text))


@dataclass(frozen=True)
class DataConfig:
    ptbxl_root: Path | None = None
    mimic_root: Path | None = None
    chapman_root: Path | None = None
    code15_root: Path | None = None
    sampling_rate: int = 100
    band_hz: tuple[float, ...] = (0.5, 4.0, 8.0, 15.0, 40.0)
    max_gap_hours: float = 48.0


@dataclass(frozen=True)
class GateThresholds:
    min_repeat_patients: int = 10_000
    min_pairs_same_label: int = 2_000
    min_pairs_diff_label: int = 2_000
    min_cart_values: int = 5
    max_cart_share: float = 0.60
    min_cart_probe_auroc: float = 0.70


@dataclass(frozen=True)
class SplitConfig:
    n_folds: int = 10
    test_fraction: float = 0.2


@dataclass(frozen=True)
class Config:
    seed: int = 1337
    data: DataConfig = field(default_factory=DataConfig)
    gates: GateThresholds = field(default_factory=GateThresholds)
    splits: SplitConfig = field(default_factory=SplitConfig)
    classes: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        target = Path(path) if path else DEFAULT_CONFIG
        with open(target, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        data_raw = raw.get("data", {}) or {}
        data = DataConfig(
            ptbxl_root=_path(data_raw.get("ptbxl_root")),
            mimic_root=_path(data_raw.get("mimic_root")),
            chapman_root=_path(data_raw.get("chapman_root")),
            code15_root=_path(data_raw.get("code15_root")),
            sampling_rate=int(data_raw.get("sampling_rate", 100)),
            band_hz=tuple(float(v) for v in data_raw.get("band_hz", (0.5, 4, 8, 15, 40))),
            max_gap_hours=float(data_raw.get("max_gap_hours", 48)),
        )
        gates_raw = raw.get("gates", {}) or {}
        gates = GateThresholds(
            min_repeat_patients=int(gates_raw.get("min_repeat_patients", 10_000)),
            min_pairs_same_label=int(gates_raw.get("min_pairs_same_label", 2_000)),
            min_pairs_diff_label=int(gates_raw.get("min_pairs_diff_label", 2_000)),
            min_cart_values=int(gates_raw.get("min_cart_values", 5)),
            max_cart_share=float(gates_raw.get("max_cart_share", 0.60)),
            min_cart_probe_auroc=float(gates_raw.get("min_cart_probe_auroc", 0.70)),
        )
        splits_raw = raw.get("splits", {}) or {}
        splits = SplitConfig(
            n_folds=int(splits_raw.get("n_folds", 10)),
            test_fraction=float(splits_raw.get("test_fraction", 0.2)),
        )
        return cls(
            seed=int(raw.get("seed", 1337)),
            data=data,
            gates=gates,
            splits=splits,
            classes=tuple(raw.get("classes", ("NORM", "MI", "STTC", "CD", "HYP"))),
        )
