"""GEGO baseline (Gaussian + Elitism + Greedy Optimization).

Research-quality re-implementation; see ``docs/spec_deviations.md``
2026-05-09 entry. Single-population evolutionary search:

* Initialise N agents uniformly in the box.
* Each generation, mutate every agent as
  ``x_i' = x_best + sigma * N(0, 1) * (ub - lb)`` with ``sigma``
  decaying from ``sigma_start`` to ``sigma_end`` over the run.
* Apply greedy elitist replacement.
* Re-evaluate the top ``elite_fraction`` with a tighter Gaussian step
  ``sigma * 0.1`` to refine.

Hyperparameters:

* ``population_size``, ``max_generations``, ``seed``;
* ``sigma_start`` (default 0.3), ``sigma_end`` (default 0.05);
* ``elite_fraction`` (default 0.2).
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


class GEGO(Optimizer):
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
        self.sigma_start: float = float(config.get("sigma_start", 0.3))
        self.sigma_end: float = float(config.get("sigma_end", 0.05))
        self.elite_fraction: float = float(config.get("elite_fraction", 0.2))
        self.seed: int = int(config["seed"])

    def _evaluate(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array([float(self.fitness_fn(x)) for x in X], dtype=np.float64)

    def optimize(self) -> OptimizationResult:
        sp = self.search_space
        rng = np.random.default_rng(self.seed)
        lb, ub = sp.lower, sp.upper
        d = sp.dim
        scale = ub - lb

        X = lb + rng.uniform(size=(self.n, d)) * scale
        F = self._evaluate(X)
        self._history.append(0, X, F, mode="gego")
        wall_t0 = time.time()

        for t in range(1, self.t_max + 1):
            frac = (t - 1) / max(self.t_max - 1, 1)
            sigma = self.sigma_start + frac * (self.sigma_end - self.sigma_start)
            best_idx = int(np.argmin(F))
            x_best = X[best_idx]

            X_mut = x_best + sigma * rng.standard_normal(size=(self.n, d)) * scale
            X_mut = sp.clip(X_mut)
            F_mut = self._evaluate(X_mut)
            improved = F_mut <= F
            X = np.where(improved[:, None], X_mut, X)
            F = np.where(improved, F_mut, F)

            # Greedy elite refinement
            n_elite = max(1, int(round(self.elite_fraction * self.n)))
            elite_idx = np.argsort(F)[:n_elite]
            X_ref = X[elite_idx] + (sigma * 0.1) * rng.standard_normal(size=(n_elite, d)) * scale
            X_ref = sp.clip(X_ref)
            F_ref = self._evaluate(X_ref)
            for k, eidx in enumerate(elite_idx):
                if F_ref[k] <= F[eidx]:
                    X[eidx] = X_ref[k]
                    F[eidx] = F_ref[k]

            self._history.append(t, X, F, mode="gego")

        best_idx = int(np.argmin(F))
        return OptimizationResult(
            best_x=X[best_idx].copy(),
            best_f=float(F[best_idx]),
            history=self._history,
            config_snapshot=self.config,
            run_id=self.run_id,
            wall_time=time.time() - wall_t0,
        )
