from __future__ import annotations

import numpy as np

from ..models.base import Predictor, softmax

CLASS_PARAMS: dict[str, dict[str, float]] = {
    "NORM": {"rr": 0.85, "qrs": 0.012, "r": 1.00, "q": -0.05, "st": 0.00, "t": 0.25, "pr": 0.16},
    "MI": {"rr": 0.80, "qrs": 0.014, "r": 0.85, "q": -0.35, "st": 0.18, "t": 0.18, "pr": 0.17},
    "STTC": {"rr": 0.85, "qrs": 0.013, "r": 1.00, "q": -0.08, "st": -0.15, "t": 0.10, "pr": 0.16},
    "CD": {"rr": 0.80, "qrs": 0.030, "r": 1.05, "q": -0.10, "st": 0.02, "t": 0.20, "pr": 0.22},
    "HYP": {"rr": 0.85, "qrs": 0.014, "r": 1.60, "q": -0.12, "st": 0.02, "t": 0.30, "pr": 0.17},
}

LEAD_FACTORS = np.array(
    [0.55, 0.95, 1.00, 1.15, 0.85, 0.75, 0.60, 0.65, 0.90, 1.05, 0.80, 0.70]
)

DEVICE_PROFILES: dict[str, tuple[float, float, float, float, float, int]] = {
    "DEV-A": (1.00, 0.00, 50.0, 0.010, 0.010, 1),
    "DEV-B": (1.10, 0.04, 60.0, 0.040, 0.020, 3),
    "DEV-C": (0.90, -0.04, 50.0, 0.080, 0.030, 5),
    "DEV-D": (1.05, 0.02, 60.0, 0.120, 0.045, 8),
    "DEV-E": (0.95, -0.02, 50.0, 0.160, 0.060, 12),
}


def _gaussian(axis: np.ndarray, center: float, width: float, amplitude: float) -> np.ndarray:
    return amplitude * np.exp(-0.5 * ((axis - center) / max(width, 1e-6)) ** 2)


def render_beat(
    label: str, fs: float, duration: float, rng: np.random.Generator, lead_factors: np.ndarray
) -> np.ndarray:
    params = CLASS_PARAMS[label]
    n_samples = int(fs * duration)
    axis = np.arange(n_samples) / float(fs)
    signal = np.zeros((n_samples, len(lead_factors)))
    rr = params["rr"] * float(np.clip(rng.normal(1.0, 0.05), 0.8, 1.2))
    for beat in np.arange(0.2, duration, rr):
        wave = (
            _gaussian(axis, beat - params["pr"], 0.020, 0.10)
            + _gaussian(axis, beat - 0.020, 0.008, params["q"])
            + _gaussian(axis, beat, params["qrs"], params["r"])
            + _gaussian(axis, beat + params["qrs"] * 1.6, 0.012, -0.18)
            + _gaussian(axis, beat + 0.14, 0.090, params["st"])
            + _gaussian(axis, beat + 0.30, 0.055, params["t"])
        )
        signal += np.outer(wave, lead_factors)
    return signal


def apply_device_signature(
    signal: np.ndarray,
    fs: float,
    profile: tuple[float, float, float, float, float, int],
    strength: float,
    rng: np.random.Generator,
) -> np.ndarray:
    gain, offset, tone_hz, tone_amp, noise, smooth = profile
    gain = 1.0 + float(strength) * (gain - 1.0)
    offset = float(strength) * offset
    tone_amp = float(strength) * tone_amp
    noise = float(strength) * noise
    n_samples = signal.shape[0]
    axis = np.arange(n_samples) / float(fs)
    out = signal * gain + offset + tone_amp * np.sin(2.0 * np.pi * tone_hz * axis)[:, None]
    kernel = int(round(float(strength) * (smooth - 1)))
    if kernel >= 2:
        window = np.ones(kernel) / kernel
        out = np.stack(
            [np.convolve(out[:, lead], window, mode="same") for lead in range(out.shape[1])],
            axis=1,
        )
    out = out + rng.normal(0.0, max(noise, 1e-6) * float(np.std(signal)), signal.shape)
    return out


def make_cohort(
    n_patients: int = 200,
    records_per_patient: int = 4,
    fs: float = 100.0,
    duration: float = 10.0,
    device_strength: float = 0.0,
    label_consistency: float = 0.85,
    short_gap_share: float = 0.5,
    seed: int = 0,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    classes = list(CLASS_PARAMS)
    devices = list(DEVICE_PROFILES)
    origin = np.datetime64("2015-01-01T00:00:00")
    signals = []
    labels = []
    device_ids = []
    patient_ids = []
    timestamps = []
    for patient in range(int(n_patients)):
        device = devices[int(rng.integers(len(devices)))]
        base_label = classes[int(rng.integers(len(classes)))]
        n_records = max(int(rng.poisson(records_per_patient)), 1)
        clock = origin + np.timedelta64(int(rng.integers(0, 2000 * 24 * 60)), "m")
        short_gap = bool(rng.random() < float(short_gap_share))
        for _ in range(n_records):
            label = base_label if rng.random() < float(label_consistency) else classes[
                int(rng.integers(len(classes)))
            ]
            beat = render_beat(label, fs, duration, rng, LEAD_FACTORS)
            signal = apply_device_signature(
                beat, fs, DEVICE_PROFILES[device], device_strength, rng
            )
            signals.append(signal.astype(np.float32))
            labels.append(label)
            device_ids.append(device)
            patient_ids.append(f"P{patient:05d}")
            timestamps.append(clock)
            scale = 18.0 if short_gap else 600.0
            clock = clock + np.timedelta64(max(int(rng.exponential(scale)), 1), "m")
    return {
        "signals": np.stack(signals),
        "labels": np.array(labels),
        "devices": np.array(device_ids),
        "patients": np.array(patient_ids),
        "timestamps": np.array(timestamps, dtype="datetime64[m]"),
        "fs": float(fs),
    }


def canonical(cohort: dict[str, object]) -> "pd.DataFrame":
    import pandas as pd

    index = np.arange(len(cohort["labels"]))
    return pd.DataFrame(
        {
            "record_id": index.astype(str),
            "patient_id": np.asarray(cohort["patients"]).astype(str),
            "device": np.asarray(cohort["devices"]).astype(str),
            "cart": np.asarray(cohort["devices"]).astype(str),
            "site": "synthetic",
            "acquisition": np.asarray(cohort["devices"]).astype(str),
            "label": np.asarray(cohort["labels"]).astype(str),
            "timestamp": np.asarray(cohort["timestamps"]).astype("datetime64[ns]"),
        }
    )
