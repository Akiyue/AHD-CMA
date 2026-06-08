"""Whale Optimization Algorithm (Mirjalili & Lewis, 2016).

Three behaviours, chosen each iteration per individual:

* Encircling prey (when ``|A| < 1`` and ``p < 0.5``)::

      X_new = X_best - A * |C * X_best - X|

* Search for prey (when ``|A| >= 1`` and ``p < 0.5``)::

      X_new = X_rand - A * |C * X_rand - X|

* Bubble-net spiral (when ``p >= 0.5``)::

      X_new = |X_best - X| * exp(b*l) * cos(2*pi*l) + X_best

``a`` decreases linearly from 2 to 0 across iterations; ``a2`` from -1
to -2; ``b = 1`` is the spiral constant. ``A = 2a*r - a``, ``C = 2r``,
``l = (a2-1)*rand + 1`` per Mirjalili (2016).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ahdcma.algorithms.base import (
    FitnessFn,
    OptimizationResult,
    Optimizer,
    SearchSpace,
)


class WOA(Optimizer):
    """Whale Optimization Algorithm."""

    def __init__(
        self,
        config: dict[str, Any],
        fitness_fn: FitnessFn,
        search_space: SearchSpace,
        *,
        run_id: str = "anonymous",
    ) -> None:
        super().__init__(config, fitness_fn, search_space, run_id=run_id)
        self.n: int = int(config["population_size"])
        self.t_max: int = int(config["max_generations"])
        self.b: float = float(config.get("spiral_constant", 1.0))
        self.seed: int = int(config["seed"])
        if self.n < 2:
            raise ValueError("population_size must be >= 2")

    def _evaluate(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array([float(self.fitness_fn(x)) for x in X], dtype=np.float64)

    def optimize(self) -> OptimizationResult:
        sp = self.search_space
        rng = np.random.default_rng(self.seed)
        d = sp.dim
        lb, ub = sp.lower, sp.upper

        X = lb + rng.uniform(size=(self.n, d)) * (ub - lb)
        F = self._evaluate(X)
        self._history.append(0, X, F, mode="explore")
        x_best = X[int(np.argmin(F))].copy()
        f_best = float(np.min(F))

        wall_t0 = time.time()
        for t in range(1, self.t_max + 1):
            a = 2.0 - 2.0 * (t - 1) / max(self.t_max - 1, 1)
            a2 = -1.0 - (t - 1) / max(self.t_max - 1, 1)

            X_new = np.empty_like(X)
            for i in range(self.n):
                p = rng.uniform()
                if p < 0.5:
                    # Canonical WOA: A and C are per-individual scalars
                    A = 2.0 * a * rng.uniform() - a
                    C = 2.0 * rng.uniform()
                    if abs(A) < 1.0:
                        D = np.abs(C * x_best - X[i])
                        X_new[i] = x_best - A * D
                    else:
                        rand_idx = rng.integers(self.n)
                        x_rand = X[rand_idx]
                        D = np.abs(C * x_rand - X[i])
                        X_new[i] = x_rand - A * D
                else:
                    l = (a2 - 1.0) * rng.uniform() + 1.0
                    D = np.abs(x_best - X[i])
                    X_new[i] = D * np.exp(self.b * l) * np.cos(2.0 * np.pi * l) + x_best

            X = sp.clip(X_new)
            F = self._evaluate(X)
            best_idx = int(np.argmin(F))
            if F[best_idx] < f_best:
                f_best = float(F[best_idx])
                x_best = X[best_idx].copy()
            self._history.append(t, X, F, mode="explore")

        return OptimizationResult(
            best_x=x_best,
            best_f=f_best,
            history=self._history,
            config_snapshot=self.config,
            run_id=self.run_id,
            wall_time=time.time() - wall_t0,
        )
