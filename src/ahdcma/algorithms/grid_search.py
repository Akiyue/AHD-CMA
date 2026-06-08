"""Grid search baseline.

A uniform Cartesian grid with roughly the requested total budget. The
number of points per dimension is ``round(total_budget ** (1 / d))``.
For high dimensions the full grid is astronomically large
(``per_dim ** d``) so we never enumerate it; instead we sample
without-replacement budget-many random multi-indices, which is the
unbiased equivalent.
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


class GridSearch(Optimizer):
    """Uniform grid search (sampled without replacement)."""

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
        budget = self.n * self.t_max
        per_dim = max(2, int(round(budget ** (1.0 / d))))
        wall_t0 = time.time()

        best_x = np.full(d, lb, dtype=np.float64)
        best_f = float("inf")

        # Sample without replacement when the grid is small enough; otherwise
        # sample with replacement (for d=30 + per_dim=2 we have 2^30 cells,
        # collisions are vanishingly rare).
        grid_axes = [np.linspace(lb[i], ub[i], per_dim) for i in range(d)]
        total_cells = per_dim**d if per_dim**d <= budget * 4 else None

        seen: set[tuple[int, ...]] = set()
        for t in range(1, self.t_max + 1):
            X = np.empty((self.n, d), dtype=np.float64)
            for i in range(self.n):
                if total_cells is not None and len(seen) >= total_cells:
                    X = X[:i]
                    break
                while True:
                    idx_tuple = tuple(int(j) for j in rng.integers(0, per_dim, size=d))
                    if total_cells is None or idx_tuple not in seen:
                        seen.add(idx_tuple)
                        break
                X[i] = np.array(
                    [grid_axes[j][idx_tuple[j]] for j in range(d)], dtype=np.float64
                )
            if X.shape[0] == 0:
                break
            F = np.array([float(self.fitness_fn(x)) for x in X], dtype=np.float64)
            idx = int(np.argmin(F))
            if F[idx] < best_f:
                best_f = float(F[idx])
                best_x = X[idx].copy()
            self._history.append(t - 1, X, F, mode="grid")

        return OptimizationResult(
            best_x=best_x,
            best_f=best_f,
            history=self._history,
            config_snapshot=self.config,
            run_id=self.run_id,
            wall_time=time.time() - wall_t0,
        )
