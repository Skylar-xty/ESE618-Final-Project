"""Axis-aligned boxes: initial-condition sets D, verification regions R, grids."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass
class Box:
    lo: np.ndarray
    hi: np.ndarray

    def __post_init__(self) -> None:
        self.lo, self.hi = np.asarray(self.lo, float), np.asarray(self.hi, float)

    @classmethod
    def centered(cls, half) -> "Box":
        half = np.asarray(half, float)
        return cls(-half, half)

    @classmethod
    def bounding(cls, X: np.ndarray) -> "Box":
        """Smallest box containing all points of X (..., n)."""
        n = X.shape[-1]
        P = X.reshape(-1, n)
        return cls(P.min(axis=0), P.max(axis=0))

    @property
    def n(self) -> int:
        return self.lo.shape[0]

    @property
    def half(self) -> np.ndarray:
        return 0.5 * (self.hi - self.lo)

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.hi + self.lo)

    def pad(self, amount) -> "Box":
        amount = np.broadcast_to(np.asarray(amount, float), (self.n,))
        return Box(self.lo - amount, self.hi + amount)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return rng.uniform(self.lo, self.hi, size=(n, self.n))

    def corners(self) -> np.ndarray:
        return np.array([[self.lo[i] if s == 0 else self.hi[i] for i, s in enumerate(bits)]
                         for bits in product((0, 1), repeat=self.n)])

    def grid(self, n_per_dim: int) -> np.ndarray:
        axes = [np.linspace(self.lo[i], self.hi[i], n_per_dim) for i in range(self.n)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, self.n)

    def contains(self, X: np.ndarray) -> np.ndarray:
        return np.all((X >= self.lo) & (X <= self.hi), axis=-1)

    def outline(self) -> np.ndarray:
        """Closed polygon of a 2-D box, for plotting."""
        (a, b), (c, d) = self.lo, self.hi
        return np.array([[a, b], [c, b], [c, d], [a, d], [a, b]])
