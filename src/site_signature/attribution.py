from __future__ import annotations

import numpy as np

from .models.base import Predictor

METHODS = ("saliency", "gradient_x_input", "integrated_gradients", "smoothgrad", "occlusion")


def resolve_targets(
    model: Predictor, signals: np.ndarray, class_index: int | np.ndarray | None
) -> np.ndarray:
    if class_index is None:
        return model.predict_proba(signals).argmax(axis=1)
    return np.broadcast_to(np.asarray(class_index, dtype=int), (len(signals),))


def saliency(
    model: Predictor, signals: np.ndarray, class_index: int | np.ndarray | None = None
) -> np.ndarray:
    targets = resolve_targets(model, signals, class_index)
    return np.abs(model.input_gradients(signals, targets))


def gradient_x_input(
    model: Predictor, signals: np.ndarray, class_index: int | np.ndarray | None = None
) -> np.ndarray:
    targets = resolve_targets(model, signals, class_index)
    grads = model.input_gradients(signals, targets)
    return np.abs(grads * np.asarray(signals, dtype=np.float64))


def integrated_gradients(
    model: Predictor,
    signals: np.ndarray,
    class_index: int | np.ndarray | None = None,
    steps: int = 16,
    baseline: np.ndarray | None = None,
) -> np.ndarray:
    signals = np.asarray(signals, dtype=np.float64)
    targets = resolve_targets(model, signals, class_index)
    base = np.zeros_like(signals) if baseline is None else np.asarray(baseline, dtype=np.float64)
    total = np.zeros_like(signals)
    alphas = np.linspace(0.0, 1.0, int(steps) + 1)[1:]
    for alpha in alphas:
        total += model.input_gradients(base + alpha * (signals - base), targets)
    return np.abs(total / float(steps) * (signals - base))


def smoothgrad(
    model: Predictor,
    signals: np.ndarray,
    class_index: int | np.ndarray | None = None,
    n_samples: int = 8,
    sigma: float = 0.02,
    seed: int = 0,
) -> np.ndarray:
    signals = np.asarray(signals, dtype=np.float64)
    targets = resolve_targets(model, signals, class_index)
    rng = np.random.default_rng(seed)
    scale = float(np.std(signals)) + 1e-8
    total = np.zeros_like(signals)
    for _ in range(int(n_samples)):
        noisy = signals + rng.normal(0.0, sigma * scale, size=signals.shape)
        total += model.input_gradients(noisy, targets)
    return np.abs(total / float(n_samples))


def occlusion(
    model: Predictor,
    signals: np.ndarray,
    class_index: int | np.ndarray | None = None,
    window: int = 25,
    stride: int = 12,
    baseline_value: float = 0.0,
) -> np.ndarray:
    signals = np.asarray(signals, dtype=np.float64)
    n_records, length, n_leads = signals.shape
    targets = resolve_targets(model, signals, class_index)
    rows = np.arange(n_records)
    reference = model.predict_proba(signals)[rows, targets]
    width = int(min(window, length))
    step = max(int(stride), 1)
    starts = list(range(0, max(length - width, 0) + 1, step))
    if not starts or starts[-1] != length - width:
        starts.append(max(length - width, 0))
    attr = np.zeros_like(signals)
    counts = np.zeros((n_records, length, 1))
    for start in starts:
        stop = start + width
        masked = signals.copy()
        masked[:, start:stop, :] = baseline_value
        probs = model.predict_proba(masked)[rows, targets]
        delta = ((reference - probs) / float(width))[:, None, None]
        attr[:, start:stop, :] += delta
        counts[:, start:stop, :] += 1.0
    return np.abs(attr / np.maximum(counts, 1.0))


def attribution(
    model: Predictor,
    signals: np.ndarray,
    method: str = "integrated_gradients",
    class_index: int | np.ndarray | None = None,
    **kwargs,
) -> np.ndarray:
    if method == "saliency":
        return saliency(model, signals, class_index)
    if method == "gradient_x_input":
        return gradient_x_input(model, signals, class_index)
    if method == "integrated_gradients":
        return integrated_gradients(model, signals, class_index, **kwargs)
    if method == "smoothgrad":
        return smoothgrad(model, signals, class_index, **kwargs)
    if method == "occlusion":
        return occlusion(model, signals, class_index, **kwargs)
    raise ValueError(f"unknown attribution method: {method}")


def normalise(attr: np.ndarray) -> np.ndarray:
    total = np.abs(attr).sum(axis=(1, 2), keepdims=True) + 1e-12
    return np.abs(attr) / total


def time_importance(attr: np.ndarray) -> np.ndarray:
    return np.abs(attr).mean(axis=2)
