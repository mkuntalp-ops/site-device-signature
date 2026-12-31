from __future__ import annotations

import numpy as np
import pandas as pd

from .config import GateThresholds

REQUIRED_COLUMNS = ("record_id", "patient_id", "device", "label", "timestamp")


def validate_frame(frame: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")


def repeat_stats(frame: pd.DataFrame) -> dict[str, float]:
    sizes = frame.groupby("patient_id").size()
    return {
        "n_records": int(len(frame)),
        "n_patients": int(sizes.size),
        "patients_ge2": int((sizes >= 2).sum()),
        "patients_ge3": int((sizes >= 3).sum()),
        "max_records_per_patient": int(sizes.max()) if sizes.size else 0,
        "median_records_per_patient": float(sizes.median()) if sizes.size else 0.0,
    }


def pair_stats(frame: pd.DataFrame, max_gap_hours: float = 48.0) -> dict[str, float]:
    work = frame.dropna(subset=["timestamp"]).copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values(["patient_id", "timestamp"])
    codes = pd.factorize(work["patient_id"])[0]
    times = work["timestamp"].to_numpy(dtype="datetime64[s]").astype(np.int64)
    labels = work["label"].astype(str).to_numpy()
    boundaries = np.flatnonzero(np.diff(codes) != 0) + 1
    same = 0
    different = 0
    gaps: list[np.ndarray] = []
    for block in np.split(np.arange(len(codes)), boundaries):
        if block.size < 2:
            continue
        block_times = times[block]
        block_labels = labels[block]
        gap_matrix = (block_times[None, :] - block_times[:, None]) / 3600.0
        upper = np.triu(np.ones((block.size, block.size), dtype=bool), k=1)
        mask = upper & (gap_matrix <= float(max_gap_hours))
        if not mask.any():
            continue
        first, second = np.nonzero(mask)
        equal = block_labels[first] == block_labels[second]
        same += int(equal.sum())
        different += int((~equal).sum())
        gaps.append(gap_matrix[mask])
    median_gap = float(np.median(np.concatenate(gaps))) if gaps else float("nan")
    total = same + different
    return {
        "pairs_within_gap": total,
        "pairs_same_label": same,
        "pairs_diff_label": different,
        "share_diff_label": float(different / total) if total else float("nan"),
        "max_gap_hours": float(max_gap_hours),
        "median_gap_hours": median_gap,
    }


def signature_stats(frame: pd.DataFrame, column: str) -> dict[str, object]:
    if column not in frame.columns:
        return {}
    values = frame[column].astype(str)
    counts = values.value_counts()
    return {
        f"n_{column}_values": int(counts.size),
        f"max_{column}_share": float(counts.iloc[0] / len(frame)) if len(frame) else float("nan"),
        f"top_{column}": {str(key): int(value) for key, value in counts.head(5).items()},
    }


def cramers_v(left: np.ndarray, right: np.ndarray) -> float:
    table = pd.crosstab(pd.Series(np.asarray(left)), pd.Series(np.asarray(right)))
    if table.size == 0:
        return float("nan")
    observed = table.to_numpy(dtype=float)
    total = observed.sum()
    if total <= 0:
        return float("nan")
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        chi_square = np.nansum((observed - expected) ** 2 / np.where(expected > 0, expected, np.nan))
    denominator = total * (min(observed.shape) - 1)
    if denominator <= 0:
        return float("nan")
    return float(np.sqrt(chi_square / denominator))


def within_patient_variation(frame: pd.DataFrame, column: str) -> dict[str, float]:
    if column not in frame.columns:
        return {}
    per_patient = frame.groupby("patient_id")[column].nunique()
    return {
        f"patients_multiple_{column}": int((per_patient > 1).sum()),
        f"share_patients_multiple_{column}": float((per_patient > 1).mean()),
    }


def compute_gates(
    frame: pd.DataFrame,
    max_gap_hours: float = 48.0,
    cart_probe_auroc: float | None = None,
    signature_columns: tuple[str, ...] = ("device", "site", "acquisition"),
) -> dict[str, object]:
    validate_frame(frame)
    report: dict[str, object] = {
        "repeat": repeat_stats(frame),
        "pairs": pair_stats(frame, max_gap_hours),
        "signatures": {},
        "confounding": {},
        "within_patient": {},
    }
    for column in signature_columns:
        stats = signature_stats(frame, column)
        if stats:
            report["signatures"][column] = stats
            report["confounding"][f"{column}_label_cramers_v"] = cramers_v(
                frame[column].astype(str), frame["label"].astype(str)
            )
            report["within_patient"].update(within_patient_variation(frame, column))
    if cart_probe_auroc is not None:
        report["cart_probe_auroc"] = float(cart_probe_auroc)
    return report


def check_thresholds(report: dict[str, object], thresholds: GateThresholds) -> dict[str, object]:
    repeat = report.get("repeat", {})
    pairs = report.get("pairs", {})
    devices = report.get("signatures", {}).get("device", {}) if isinstance(report.get("signatures"), dict) else {}
    checks = {
        "repeat_patients": int(repeat.get("patients_ge2", 0)) >= thresholds.min_repeat_patients,
        "pairs_same_label": int(pairs.get("pairs_same_label", 0)) >= thresholds.min_pairs_same_label,
        "pairs_diff_label": int(pairs.get("pairs_diff_label", 0)) >= thresholds.min_pairs_diff_label,
        "device_cardinality": int(devices.get("n_device_values", 0)) >= thresholds.min_cart_values,
        "device_share": float(devices.get("max_device_share", 1.0)) <= thresholds.max_cart_share,
    }
    if "cart_probe_auroc" in report:
        checks["cart_probe_auroc"] = float(report["cart_probe_auroc"]) >= thresholds.min_cart_probe_auroc
    passed = all(checks.values())
    return {
        "checks": checks,
        "failed": [name for name, value in checks.items() if not value],
        "verdict": "GO" if passed else "NO-GO",
    }


def render_markdown(report: dict[str, object], title: str) -> str:
    repeat = report.get("repeat", {})
    pairs = report.get("pairs", {})
    lines = [f"# Gate report: {title}", ""]
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    for key, value in repeat.items():
        lines.append(f"| repeat.{key} | {value} |")
    for key, value in pairs.items():
        lines.append(f"| pairs.{key} | {value} |")
    for column, stats in (report.get("signatures") or {}).items():
        for key, value in stats.items():
            if isinstance(value, dict):
                rendered = ", ".join(f"{name}={count}" for name, count in value.items())
                lines.append(f"| {column}.{key} | {rendered} |")
            else:
                lines.append(f"| {column}.{key} | {value} |")
    for key, value in (report.get("confounding") or {}).items():
        lines.append(f"| confounding.{key} | {value} |")
    for key, value in (report.get("within_patient") or {}).items():
        lines.append(f"| within_patient.{key} | {value} |")
    if "cart_probe_auroc" in report:
        lines.append(f"| cart_probe_auroc | {report['cart_probe_auroc']} |")
    decision = report.get("decision")
    if isinstance(decision, dict):
        lines.append("")
        lines.append(f"**Verdict: {decision.get('verdict')}**")
        for name, value in decision.get("checks", {}).items():
            lines.append(f"- {name}: {'pass' if value else 'FAIL'}")
    return "\n".join(lines) + "\n"
