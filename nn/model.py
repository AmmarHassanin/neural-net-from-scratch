"""A multilayer perceptron written with NumPy only: forward pass, backprop and mini-batch SGD with momentum."""

from __future__ import annotations

import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def relu_grad(z: np.ndarray) -> np.ndarray:
    return (z > 0).astype(z.dtype)


def softmax(z: np.ndarray) -> np.ndarray:
    # Subtracting the row max keeps exp() from overflowing.
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs: np.ndarray, y: np.ndarray) -> float:
    n = y.shape[0]
    return float(-np.log(probs[np.arange(n), y] + 1e-12).mean())


class MLP:
    """Fully connected network: ReLU hidden layers and a softmax output."""

    def __init__(self, sizes: list[int], seed: int = 0, l2: float = 1e-4):
        if len(sizes) < 2:
            raise ValueError("sizes needs at least an input and an output size")
        rng = np.random.default_rng(seed)
        # He initialisation suits ReLU layers.
        self.W = [rng.normal(0, np.sqrt(2.0 / a), size=(a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.l2 = l2
        self._vW = [np.zeros_like(w) for w in self.W]
        self._vb = [np.zeros_like(b) for b in self.b]

    def forward(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Returns the pre-activations (zs) and activations (acts) of every layer."""
        acts, zs = [X], []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            zs.append(z)
            acts.append(softmax(z) if i == len(self.W) - 1 else relu(z))
        return zs, acts

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[1][-1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        reg = 0.5 * self.l2 * sum(float((W**2).sum()) for W in self.W)
        return cross_entropy(self.predict_proba(X), y) + reg

    def gradients(self, X: np.ndarray, y: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        zs, acts = self.forward(X)
        n = X.shape[0]
        # Softmax + cross-entropy gives this simple output gradient.
        delta = acts[-1].copy()
        delta[np.arange(n), y] -= 1.0
        delta /= n
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ delta + self.l2 * self.W[i]
            gb[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * relu_grad(zs[i - 1])
        return gW, gb

    def step(self, X: np.ndarray, y: np.ndarray, lr: float, momentum: float = 0.9) -> None:
        gW, gb = self.gradients(X, y)
        for i in range(len(self.W)):
            self._vW[i] = momentum * self._vW[i] - lr * gW[i]
            self._vb[i] = momentum * self._vb[i] - lr * gb[i]
            self.W[i] += self._vW[i]
            self.b[i] += self._vb[i]

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        epochs: int = 60,
        batch_size: int = 32,
        lr: float = 0.05,
        seed: int = 0,
    ) -> dict[str, list[float]]:
        rng = np.random.default_rng(seed)
        history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}
        for _ in range(epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), batch_size):
                idx = order[start : start + batch_size]
                self.step(X[idx], y[idx], lr)
            history["train_loss"].append(self.loss(X, y))
            if X_val is not None and y_val is not None:
                history["val_loss"].append(self.loss(X_val, y_val))
                history["val_acc"].append(float((self.predict(X_val) == y_val).mean()))
        return history
