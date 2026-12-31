from __future__ import annotations

import numpy as np

from .attribution import resolve_targets, time_importance
from .models.base import Predictor


def _curves(
    model: Predictor,
    signals: np.ndarray,
    attr: np.ndarray,
    class_index: int | np.ndarray | None,
    steps: int,
    mode: str,
) -> np.ndarray:
    signals = np.asarray(signals, dtype=np.float64)
    n_records, length, _ = signals.shape
    targets = resolve_targets(model, signals, class_index)
    rows = np.arange(n_records)
    importance = time_importance(attr)
    order = np.argsort(-importance, axis=1) if mode == "deletion" else np.argsort(importance, axis=1)
    curve = np.zeros((n_records, int(steps) + 1))
    injected = np.zeros_like(signals)
    working = signals.copy()
    curve[:, 0] = model.predict_proba(injected if mode == "insertion" else working)[rows, targets]
    chunk = max(length // int(steps), 1)
    for step in range(1, int(steps) + 1):
        idx = order[:, (step - 1) * chunk : step * chunk]
        if idx.size:
            take = np.arange(n_records)[:, None]
            if mode == "insertion":
                injected[take, idx, :] = working[take, idx, :]
            else:
                working[take, idx, :] = 0.0
        current = injected if mode == "insertion" else working
        curve[:, step] = model.predict_proba(current)[rows, targets]
    return curve


def deletion_curve(
    model: Predictor,
    signals: np.ndarray,
    attr: np.ndarray,
    class_index: int | np.ndarray | None = None,
    steps: int = 20,
) -> np.ndarray:
    return _curves(model, signals, attr, class_index, steps, "deletion")


def insertion_curve(
    model: Predictor,
    signals: np.ndarray,
    attr: np.ndarray,
    class_index: int | np.ndarray | None = None,
    steps: int = 20,
) -> np.ndarray:
    return _curves(model, signals, attr, class_index, steps, "insertion")


def curve_auc(curve: np.ndarray, steps: int = 20) -> np.ndarray:
    curve = np.asarray(curve, dtype=np.float64)
    normaliser = np.maximum(curve[:, :1], 1e-9)
    return np.trapezoid(curve / normaliser, dx=1.0 / int(steps), axis=1)


def deletion_auc(
    model: Predictor,
    signals: np.ndarray,
    attr: np.ndarray,
    class_index: int | np.ndarray | None = None,
    steps: int = 20,
) -> np.ndarray:
    return curve_auc(deletion_curve(model, signals, attr, class_index, steps), steps)


def insertion_auc(
    model: Predictor,
    signals: np.ndarray,
    attr: np.ndarray,
    class_index: int | np.ndarray | None = None,
    steps: int = 20,
) -> np.ndarray:
    return curve_auc(insertion_curve(model, signals, attr, class_index, steps), steps)


def interval_mass(attr: np.ndarray, spans: dict[str, np.ndarray]) -> dict[str, float]:
    importance = time_importance(attr)
    total = importance.sum(axis=1) + 1e-12
    result: dict[str, float] = {}
    for name, bounds in spans.items():
        bounds = np.asarray(bounds, dtype=int)
        mass = np.zeros(len(importance))
        for row, (start, stop) in enumerate(bounds):
            start = max(int(start), 0)
            stop = min(int(stop), importance.shape[1])
            mass[row] = importance[row, start:stop].sum()
        result[name] = float(np.mean(mass / total))
    return result


def band_mass(
    attr: np.ndarray,
    fs: float,
    bands: list[tuple[float, float]],
    normalise: bool = True,
) -> np.ndarray:
    importance = time_importance(attr)
    importance = importance - importance.mean(axis=1, keepdims=True)
    spectrum = np.abs(np.fft.rfft(importance, axis=1)) ** 2
    freqs = np.fft.rfftfreq(importance.shape[1], d=1.0 / float(fs))
    total = spectrum.sum(axis=1, keepdims=True) + 1e-12
    shares = np.zeros((len(importance), len(bands)))
    for position, (low, high) in enumerate(bands):
        mask = (freqs >= low) & (freqs < high)
        shares[:, position] = spectrum[:, mask].sum(axis=1) / total[:, 0]
    if normalise:
        shares = shares / np.maximum(shares.sum(axis=1, keepdims=True), 1e-12)
    return shares


def attribution_agreement(left: np.ndarray, right: np.ndarray, top_fraction: float = 0.1) -> dict[str, float]:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    flat_left = left.reshape(len(left), -1)
    flat_right = right.reshape(len(right), -1)
    left_centered = flat_left - flat_left.mean(axis=1, keepdims=True)
    right_centered = flat_right - flat_right.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(left_centered, axis=1) * np.linalg.norm(right_centered, axis=1) + 1e-12
    pearson = float(np.mean((left_centered * right_centered).sum(axis=1) / denom))
    cosine = float(
        np.mean(
            (flat_left * flat_right).sum(axis=1)
            / (np.linalg.norm(flat_left, axis=1) * np.linalg.norm(flat_right, axis=1) + 1e-12)
        )
    )
    k = max(int(round(top_fraction * left.shape[1])), 1)
    importance_left = time_importance(left)
    importance_right = time_importance(right)
    top_left = np.argsort(-importance_left, axis=1)[:, :k]
    top_right = np.argsort(-importance_right, axis=1)[:, :k]
    overlap = [
        len(set(left_row.tolist()) & set(right_row.tolist())) / k
        for left_row, right_row in zip(top_left, top_right)
    ]
    return {"pearson": pearson, "cosine": cosine, "topk_overlap": float(np.mean(overlap))}
