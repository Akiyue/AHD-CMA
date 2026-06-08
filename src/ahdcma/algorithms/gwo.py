"""Grey Wolf Optimizer (Mirjalili, Mirjalili & Lewis, 2014).

Each wolf is updated towards three leaders -- alpha, beta, delta -- with
the encircling vector ``A = 2a*r - a`` where ``a`` decays linearly from
2 to 0 over the run::

    D_k = |C * X_k - X|,   k in {alpha, beta, delta},  C = 2 * r_2
    X_k_step = X_k - A_k * D_k
    X_new = (X_alpha_step + X_beta_step + X_delta_step) / 3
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


class GWO(Optimizer):
    """Grey Wolf Optimizer."""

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
        self.seed: int = int(config["seed"])
        if self.n < 3:
            raise ValueError("GWO needs population_size >= 3 (alpha, beta, delta)")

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

        wall_t0 = time.time()
        for t in range(1, self.t_max + 1):
            order = np.argsort(F)
            x_alpha, x_beta, x_delta = X[order[0]], X[order[1]], X[order[2]]
            a = 2.0 - 2.0 * (t - 1) / max(self.t_max - 1, 1)

            X_new = np.empty_like(X)
            for i in range(self.n):
                steps = []
                for leader in (x_alpha, x_beta, x_delta):
                    r1 = rng.uniform(size=d)
                    r2 = rng.uniform(size=d)
                    A = 2.0 * a * r1 - a
                    C = 2.0 * r2
                    D = np.abs(C * leader - X[i])
                    steps.append(leader - A * D)
                X_new[i] = np.mean(steps, axis=0)

            X = sp.clip(X_new)
            F = self._evaluate(X)
            self._history.append(t, X, F, mode="explore")

        best_idx = int(np.argmin(F))
        return OptimizationResult(
            best_x=X[best_idx].copy(),
            best_f=float(F[best_idx]),
            history=self._history,
            config_snapshot=self.config,
            run_id=self.run_id,
            wall_time=time.time() - wall_t0,
        )
