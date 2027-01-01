from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from .monitor import feature_drift


def spectral_fingerprint(
    signals: np.ndarray, fs: float, bands: list[tuple[float, float]] | None = None
) -> np.ndarray:
    signals = np.asarray(signals, dtype=np.float64)
    n_records, length, n_leads = signals.shape
    bands = bands or [(0.5, 4.0), (4.0, 8.0), (8.0, 15.0), (15.0, 40.0)]
    spectrum = np.abs(np.fft.rfft(signals, axis=1)) ** 2
    freqs = np.fft.rfftfreq(length, d=1.0 / float(fs))
    total = spectrum.sum(axis=1) + 1e-12
    features = []
    for low, high in bands:
        mask = (freqs >= low) & (freqs < high)
        block = spectrum[:, mask, :].sum(axis=1) / total
        features.append(block)
    features.append(signals.std(axis=1))
    features.append(signals.mean(axis=1))
    features.append(np.abs(np.diff(signals, axis=1)).mean(axis=1))
    return np.concatenate(features, axis=1)


def cart_probe(
    features: np.ndarray,
    carts: np.ndarray,
    subjects: np.ndarray | None = None,
    n_splits: int = 5,
    seed: int = 0,
    max_iter: int = 1000,
) -> dict[str, float]:
    features = np.asarray(features, dtype=np.float64)
    carts = np.asarray(carts)
    labels, encoded = np.unique(carts, return_inverse=True)
    result: dict[str, float] = {
        "n_records": float(len(features)),
        "n_classes": float(len(labels)),
        "chance_accuracy": float(1.0 / max(len(labels), 1)),
    }
    if len(labels) < 2:
        result.update({"accuracy": float("nan"), "auroc_ovr": float("nan")})
        return result
    groups = np.asarray(subjects) if subjects is not None else np.arange(len(features))
    splitter = StratifiedGroupKFold(n_splits=min(int(n_splits), len(labels)), shuffle=True, random_state=seed)
    model = LogisticRegression(max_iter=max_iter)
    try:
        probabilities = cross_val_predict(
            model, features, encoded, groups=groups, cv=splitter, method="predict_proba"
        )
    except ValueError:
        model.fit(features, encoded)
        probabilities = model.predict_proba(features)
        result["leaky_fit"] = 1.0
    predictions = probabilities.argmax(axis=1)
    result["accuracy"] = float((predictions == encoded).mean())
    present = np.unique(encoded)
    try:
        result["auroc_ovr"] = float(
            roc_auc_score(
                np.eye(len(labels))[encoded][:, present],
                probabilities[:, present],
                average="macro",
                multi_class="ovr",
            )
        )
    except ValueError:
        result["auroc_ovr"] = float("nan")
    return result


def fingerprint_drift(reference: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(feature_drift(reference, target)))
