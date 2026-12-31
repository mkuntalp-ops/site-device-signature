from __future__ import annotations

from typing import Protocol

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class Predictor(Protocol):
    n_classes: int

    def predict_proba(self, signals: np.ndarray) -> np.ndarray: ...

    def input_gradients(
        self, signals: np.ndarray, class_index: int | np.ndarray | None = None
    ) -> np.ndarray: ...


class NumpySoftmaxModel:
    n_classes: int

    def __init__(self, n_classes: int, l2: float = 1e-3, seed: int = 0) -> None:
        self.n_classes = int(n_classes)
        self.l2 = float(l2)
        self.rng = np.random.default_rng(seed)
        self.weights: np.ndarray | None = None
        self.bias: np.ndarray | None = None
        self._shape: tuple[int, ...] | None = None

    def _flatten(self, signals: np.ndarray) -> np.ndarray:
        array = np.asarray(signals, dtype=np.float64)
        return array.reshape(array.shape[0], -1)

    def fit(
        self,
        signals: np.ndarray,
        targets: np.ndarray,
        epochs: int = 200,
        learning_rate: float = 0.5,
        batch_size: int = 128,
    ) -> "NumpySoftmaxModel":
        features = self._flatten(signals)
        self._shape = tuple(np.asarray(signals).shape[1:])
        n_samples, n_features = features.shape
        scale = np.asarray(features).std(axis=0, keepdims=True) + 1e-8
        self._scale = scale
        features = features / scale
        self.weights = self.rng.normal(0.0, 0.01, size=(n_features, self.n_classes))
        self.bias = np.zeros(self.n_classes)
        onehot = np.eye(self.n_classes)[np.asarray(targets, dtype=int)]
        for _ in range(int(epochs)):
            order = self.rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                batch = order[start : start + batch_size]
                probs = softmax(features[batch] @ self.weights + self.bias)
                error = (probs - onehot[batch]) / len(batch)
                grad_w = features[batch].T @ error + self.l2 * self.weights
                grad_b = error.sum(axis=0)
                self.weights -= learning_rate * grad_w
                self.bias -= learning_rate * grad_b
        return self

    def _design(self, signals: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("model is not fitted")
        return self._flatten(signals) / getattr(self, "_scale", 1.0)

    def predict_proba(self, signals: np.ndarray) -> np.ndarray:
        return softmax(self._design(signals) @ self.weights + self.bias)

    def input_gradients(
        self, signals: np.ndarray, class_index: int | np.ndarray | None = None
    ) -> np.ndarray:
        features = self._design(signals)
        probs = softmax(features @ self.weights + self.bias)
        if class_index is None:
            chosen = probs.argmax(axis=1)
        else:
            chosen = np.broadcast_to(np.asarray(class_index, dtype=int), (len(features),))
        onehot = np.eye(self.n_classes)[chosen]
        delta = probs - onehot
        grads = (delta @ self.weights.T) / getattr(self, "_scale", 1.0)
        return grads.reshape((len(features),) + self._shape)
