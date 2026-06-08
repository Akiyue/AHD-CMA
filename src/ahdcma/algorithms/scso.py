"""Sand Cat Swarm Optimization (Seyyedabbasi & Kiani, 2022).

Per-iteration update with sensitivity ``r_g = sm - sm * t / T`` (sm = 2),
``r = r_g * rand``, ``R = (2 * r_g) * rand - r_g``::

    if |R| <= 1:                                # exploitation: attack
        rand_pos = |rand * X_best - X|
        X_new    = X_best - r * rand_pos * cos(theta)
    else:                                       # exploration: prowl
        cp       = X[random_idx]
        X_new    = r * (cp - rand * X)

Theta is uniform in [0, 2*pi].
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


class SCSO(Optimizer):
    """Sand Cat Swarm Optimization."""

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
        self.sm: float = float(config.get("sensitivity_max", 2.0))
        self.seed: int = int(config["seed"])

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
            r_g = self.sm - self.sm * (t - 1) / max(self.t_max - 1, 1)
            X_new = np.empty_like(X)
            for i in range(self.n):
                r = r_g * rng.uniform()
                R = (2.0 * r_g) * rng.uniform() - r_g
                theta = rng.uniform(0.0, 2.0 * np.pi, size=d)
                if abs(R) <= 1.0:
                    rand_pos = np.abs(rng.uniform(size=d) * x_best - X[i])
                    X_new[i] = x_best - r * rand_pos * np.cos(theta)
                else:
                    cp = X[rng.integers(self.n)]
                    X_new[i] = r * (cp - rng.uniform(size=d) * X[i])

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
