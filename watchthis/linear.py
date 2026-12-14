"""Classeur de dernier recours en pur numpy (régression logistique)."""
from __future__ import annotations

import numpy as np


class LinearRanker:
    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 300, lr: float = 0.5,
            l2: float = 1e-3, seed: int = 0) -> "LinearRanker":
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            self.nan_fill = np.nan_to_num(np.nanmedian(X, axis=0))
        Z = self._prep_raw(X)
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-8
        Z = (Z - self.mu) / self.sd
        self.w = np.zeros(Z.shape[1])
        self.b = 0.0
        pos = max(y.mean(), 1e-6)
        sw = np.where(y > 0, 0.5 / pos, 0.5 / (1 - pos))  # classes équilibrées
        for _ in range(epochs):
            p = 1.0 / (1.0 + np.exp(-(Z @ self.w + self.b)))
            g = sw * (p - y)
            self.w -= lr * (Z.T @ g / len(y) + l2 * self.w)
            self.b -= lr * g.mean()
        return self

    def _prep_raw(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        miss = np.isnan(X)
        Z = np.where(miss, self.nan_fill, X)
        return np.hstack([Z, miss.astype(np.float64)])  # indicateurs « valeur absente »

    def predict(self, X: np.ndarray) -> np.ndarray:
        return ((self._prep_raw(X) - self.mu) / self.sd) @ self.w + self.b

    @property
    def feature_weights(self) -> np.ndarray:
        return self.w
