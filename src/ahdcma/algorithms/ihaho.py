"""I-HAHO baseline (Improved Harris Hawks Optimization).

Research-quality re-implementation of an improved Harris Hawks
Optimization variant; see ``docs/spec_deviations.md`` 2026-05-09 entry.

Mechanism:

* Energy ``E = 2 * E0 * (1 - t / T)`` decays linearly; ``E0`` is per-
  individual uniform in ``[-1, 1]``.
* If ``|E| >= 1``: exploration. Each hawk perturbs around a random
  hawk or the population mean.
* If ``|E| < 1``: exploitation. Soft besiege when ``r >= 0.5`` and
  ``|E| >= 0.5``, otherwise hard besiege (chase the rabbit).
* Improvement: every K generations apply a Tent-map perturbation to
  the bottom 25% to escape local optima — this is the "improved"
  feature of I-HAHO compared to vanilla HHO.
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
from ahdcma.search_space.tent_map import tent_map_init


class IHAHO(Optimizer):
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
        self.tent_interval: int = int(config.get("tent_interval", 10))
        self.seed: int = int(config["seed"])

    def _evaluate(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array([float(self.fitness_fn(x)) for x in X], dtype=np.float64)

    def optimize(self) -> OptimizationResult:
        sp = self.search_space
        rng = np.random.default_rng(self.seed)
        lb, ub = sp.lower, sp.upper
        d = sp.dim

        X = lb + rng.uniform(size=(self.n, d)) * (ub - lb)
        F = self._evaluate(X)
        self._history.append(0, X, F, mode="ihaho")
        wall_t0 = time.time()

        for t in range(1, self.t_max + 1):
            best_idx = int(np.argmin(F))
            rabbit = X[best_idx]
            X_new = np.empty_like(X)

            for i in range(self.n):
                E0 = rng.uniform(-1.0, 1.0)
                E = 2.0 * E0 * (1.0 - (t - 1) / max(self.t_max - 1, 1))
                if abs(E) >= 1.0:
                    # Exploration
                    if rng.uniform() < 0.5:
                        rand_idx = rng.integers(self.n)
                        X_rand = X[rand_idx]
                        X_new[i] = X_rand - rng.uniform() * np.abs(
                            X_rand - 2.0 * rng.uniform() * X[i]
                        )
                    else:
                        x_mean = X.mean(axis=0)
                        X_new[i] = (rabbit - x_mean) - rng.uniform() * (
                            lb + rng.uniform() * (ub - lb)
                        )
                else:
                    r = rng.uniform()
                    delta = rabbit - X[i]
                    if r >= 0.5 and abs(E) >= 0.5:
                        # Soft besiege
                        J = 2.0 * (1.0 - rng.uniform())
                        X_new[i] = delta - E * np.abs(J * rabbit - X[i])
                    else:
                        # Hard besiege
                        X_new[i] = rabbit - E * np.abs(delta)

            X = sp.clip(X_new)
            F = self._evaluate(X)

            # Improvement: Tent-map perturbation on the bottom 25% every K generations
            if t % self.tent_interval == 0:
                worst = np.argsort(F)[-(self.n // 4) :]
                tent = tent_map_init(worst.size, d, iterations=20, seed=self.seed + t)
                X[worst] = lb + tent * (ub - lb)
                F[worst] = self._evaluate(X[worst])

            self._history.append(t, X, F, mode="ihaho")

        best_idx = int(np.argmin(F))
        return OptimizationResult(
            best_x=X[best_idx].copy(),
            best_f=float(F[best_idx]),
            history=self._history,
            config_snapshot=self.config,
            run_id=self.run_id,
            wall_time=time.time() - wall_t0,
        )
