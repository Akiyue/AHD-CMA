"""Pure random search baseline.

Each generation samples ``population_size`` points uniformly from the
search box and records the best so far. Useful as a sanity-check
floor: any optimiser that fails to beat random search is broken.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ahdcma.algorithms.base import (
    FitnessFn,
    OptimizationResult,
    Optimizer,
    SearchSpace,
)


class RandomSearch(Optimizer):
    """Uniform random search."""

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

    def optimize(self) -> OptimizationResult:
        sp = self.search_space
        rng = np.random.default_rng(self.seed)
        lb, ub = sp.lower, sp.upper
        d = sp.dim
        wall_t0 = time.time()

        best_x = lb + rng.uniform(size=d) * (ub - lb)
        best_f = float(self.fitness_fn(best_x))
        self._history.append(0, best_x[None, :], np.array([best_f]), mode="random")

        for t in range(1, self.t_max + 1):
            X = lb + rng.uniform(size=(self.n, d)) * (ub - lb)
            F = np.array([float(self.fitness_fn(x)) for x in X], dtype=np.float64)
            idx = int(np.argmin(F))
            if F[idx] < best_f:
                best_f = float(F[idx])
                best_x = X[idx].copy()
            self._history.append(t, X, F, mode="random")

        return OptimizationResult(
            best_x=best_x,
            best_f=best_f,
            history=self._history,
            config_snapshot=self.config,
            run_id=self.run_id,
            wall_time=time.time() - wall_t0,
        )
