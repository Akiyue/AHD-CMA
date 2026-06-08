"""Dhole Optimization Algorithm (DOA).

Reference: Ghasemi et al., "Dhole optimization algorithm: a new
metaheuristic algorithm for solving optimization problems",
*Cluster Computing*, 2025 (DOI 10.1007/s10586-024-05005-1). Equations
re-derived from the open-access application paper Khlie et al.,
*Eng. Tech. Appl. Sci. Res.* 15(3), 2025 (DOI 10.48084/etasr.10505),
which reproduces Eqs. (1)–(9) and Algorithm 1 verbatim.

Per-iteration update (population ``X``, lower/upper ``lb``/``ub``):

* Phase 1 (exploration / "attack toward prey")::

      X_mean  = mean(X)
      P       = X_best + r * (X_mean - X_worst)             # prey
      x_i^P1  = x_i + r * (P - I * x_i),  I in {1, 2}, r in [0, 1]
      X_i     = x_i^P1  if  f(x_i^P1) <= f(x_i)  else  X_i

* Phase 2 (exploitation / "chase")::

      x_i^P2  = x_i + (1 - 2r) * (ub - lb) / t,  r in [0, 1], t >= 1
      X_i     = x_i^P2  if  f(x_i^P2) <= f(x_i)  else  X_i

Both phases run sequentially every iteration; there is no probabilistic
phase switch in DOA proper. Population size ``N`` and iteration count
``T`` are the only free parameters.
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


class DOA(Optimizer):
    """Dhole Optimization Algorithm.

    Parameters
    ----------
    config : Mapping[str, Any]
        Required keys:

        - ``population_size`` (int): ``N`` in the paper.
        - ``max_generations`` (int): ``T`` in the paper.
        - ``seed`` (int): seed for the algorithm-internal RNG.

    fitness_fn : FitnessFn
        Function ``f(x) -> float`` to *minimize*.
    search_space : SearchSpace
        Box bounds.
    run_id : str
        Identifier propagated into the result.
    """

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
        if self.n < 2:
            raise ValueError(f"population_size must be >= 2, got {self.n}")
        if self.t_max < 1:
            raise ValueError(f"max_generations must be >= 1, got {self.t_max}")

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
            best_idx = int(np.argmin(F))
            worst_idx = int(np.argmax(F))
            x_best = X[best_idx]
            x_worst = X[worst_idx]
            x_mean = X.mean(axis=0)

            # Phase 1: attack toward prey ------------------------------------
            r1 = rng.uniform(size=(self.n, 1))
            r2 = rng.uniform()  # scalar r used to build the shared prey
            prey = x_best + r2 * (x_mean - x_worst)
            big_i = rng.choice([1, 2], size=(self.n, 1))
            X_p1 = X + r1 * (prey - big_i * X)
            X_p1 = sp.clip(X_p1)
            F_p1 = self._evaluate(X_p1)
            improved = F_p1 <= F
            X = np.where(improved[:, None], X_p1, X)
            F = np.where(improved, F_p1, F)

            # Phase 2: chase to catch prey ----------------------------------
            r3 = rng.uniform(size=(self.n, d))
            X_p2 = X + (1.0 - 2.0 * r3) * (ub - lb) / float(t)
            X_p2 = sp.clip(X_p2)
            F_p2 = self._evaluate(X_p2)
            improved = F_p2 <= F
            X = np.where(improved[:, None], X_p2, X)
            F = np.where(improved, F_p2, F)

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
