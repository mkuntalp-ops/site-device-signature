from __future__ import annotations

import numpy as np

from site_signature.attribution import attribution, time_importance
from site_signature.metrics import deletion_auc, interval_mass
from site_signature.models.base import softmax

WINDOW = (40, 60)


class WindowModel:
    n_classes = 2

    def __init__(self, start: int = WINDOW[0], stop: int = WINDOW[1], lead: int = 0) -> None:
        self.start = start
        self.stop = stop
        self.lead = lead

    def _score(self, signals: np.ndarray) -> np.ndarray:
        return signals[:, self.start : self.stop, self.lead].mean(axis=1)

    def predict_proba(self, signals: np.ndarray) -> np.ndarray:
        score = self._score(np.asarray(signals, dtype=np.float64))
        return softmax(np.stack([score, np.zeros_like(score)], axis=1))

    def input_gradients(
        self, signals: np.ndarray, class_index: int | np.ndarray | None = None
    ) -> np.ndarray:
        signals = np.asarray(signals, dtype=np.float64)
        probs = self.predict_proba(signals)
        if class_index is None:
            chosen = probs.argmax(axis=1)
        else:
            chosen = np.broadcast_to(np.asarray(class_index, dtype=int), (len(signals),))
        delta = np.eye(self.n_classes)[chosen]
        weight = (probs - delta)[:, 0:1]
        grads = np.zeros_like(signals)
        width = max(self.stop - self.start, 1)
        grads[:, self.start : self.stop, self.lead] = weight / width
        return grads


def make_signals(n_records: int = 8, length: int = 100, leads: int = 2, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    signals = rng.normal(0.0, 0.01, size=(n_records, length, leads))
    signals[:, WINDOW[0] : WINDOW[1], 0] += 1.0
    return signals


def spans(n_records: int, bounds: tuple[int, int] = WINDOW) -> dict[str, np.ndarray]:
    return {"window": np.tile(np.array(bounds), (n_records, 1))}


def test_gradient_methods_localise_the_informative_window() -> None:
    model = WindowModel()
    signals = make_signals()
    for method in ("saliency", "gradient_x_input", "integrated_gradients"):
        attr = attribution(model, signals, method, steps=8)
        mass = interval_mass(attr, spans(len(signals)))["window"]
        assert mass > 0.8, (method, mass)
    occluded = attribution(model, signals, "occlusion", window=10, stride=5)
    assert interval_mass(occluded, spans(len(signals)))["window"] > 0.8


def test_occlusion_localises_the_informative_window() -> None:
    model = WindowModel()
    signals = make_signals()
    attr = attribution(model, signals, "occlusion", window=10, stride=5)
    importance = time_importance(attr)
    peak = int(np.argmax(importance.mean(axis=0)))
    assert WINDOW[0] <= peak < WINDOW[1]


def test_faithful_attribution_beats_random_on_deletion() -> None:
    model = WindowModel()
    signals = make_signals(n_records=6)
    faithful = attribution(model, signals, "integrated_gradients", steps=8)
    rng = np.random.default_rng(1)
    random_attr = rng.random(faithful.shape)
    faithful_auc = deletion_auc(model, signals, faithful, steps=10).mean()
    random_auc = deletion_auc(model, signals, random_attr, steps=10).mean()
    assert faithful_auc < random_auc - 0.1


def test_attribution_matches_input_shape() -> None:
    model = WindowModel()
    signals = make_signals(n_records=3, leads=12)
    kwargs_by_method = {
        "saliency": {},
        "integrated_gradients": {"steps": 4},
        "smoothgrad": {"n_samples": 3},
        "occlusion": {"window": 10, "stride": 10},
    }
    for method, kwargs in kwargs_by_method.items():
        attr = attribution(model, signals, method, **kwargs)
        assert attr.shape == signals.shape
        assert np.isfinite(attr).all()
