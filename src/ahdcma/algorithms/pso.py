"""Particle Swarm Optimization with linearly decreasing inertia weight.

Standard global-best PSO (Kennedy & Eberhart 1995, Shi & Eberhart 1998).
Velocity update::

    v_{t+1} = w_t * v_t + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x)
    x_{t+1} = x + v_{t+1}

Inertia ``w_t`` decreases linearly from ``w_max`` (default 0.9) to
``w_min`` (default 0.4) across iterations.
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


class PSO(Optimizer):
    """Standard global-best PSO with linearly decreasing inertia."""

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
        self.c1: float = float(config.get("c1", 1.5))
        self.c2: float = float(config.get("c2", 1.5))
        self.w_max: float = float(config.get("w_max", 0.9))
        self.w_min: float = float(config.get("w_min", 0.4))
        self.v_clip: float = float(config.get("v_clip", 0.5))
        self.seed: int = int(config["seed"])
        if self.n < 2:
            raise ValueError("population_size must be >= 2")
        if self.t_max < 1:
            raise ValueError("max_generations must be >= 1")

    def _evaluate(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array([float(self.fitness_fn(x)) for x in X], dtype=np.float64)

    def optimize(self) -> OptimizationResult:
        sp = self.search_space
        rng = np.random.default_rng(self.seed)
        d = sp.dim
        lb, ub = sp.lower, sp.upper
        v_max = self.v_clip * (ub - lb)

        X = lb + rng.uniform(size=(self.n, d)) * (ub - lb)
        V = rng.uniform(low=-1.0, high=1.0, size=(self.n, d)) * v_max
        F = self._evaluate(X)
        pbest_x = X.copy()
        pbest_f = F.copy()
        gbest_idx = int(np.argmin(F))
        gbest_x = X[gbest_idx].copy()

        self._history.append(0, X, F, mode="explore")
        wall_t0 = time.time()

        for t in range(1, self.t_max + 1):
            w = self.w_max - (self.w_max - self.w_min) * (t - 1) / max(self.t_max - 1, 1)
            r1 = rng.uniform(size=(self.n, d))
            r2 = rng.uniform(size=(self.n, d))
            V = w * V + self.c1 * r1 * (pbest_x - X) + self.c2 * r2 * (gbest_x - X)
            V = np.clip(V, -v_max, v_max)
            X = sp.clip(X + V)
            F = self._evaluate(X)

            improved = pbest_f > F
            pbest_x = np.where(improved[:, None], X, pbest_x)
            pbest_f = np.where(improved, F, pbest_f)
            best_idx = int(np.argmin(pbest_f))
            if pbest_f[best_idx] < float(self.fitness_fn(gbest_x)):
                gbest_x = pbest_x[best_idx].copy()

            self._history.append(t, X, F, mode="explore")

        gbest_f = float(self.fitness_fn(gbest_x))
        return OptimizationResult(
            best_x=gbest_x,
            best_f=gbest_f,
            history=self._history,
            config_snapshot=self.config,
            run_id=self.run_id,
            wall_time=time.time() - wall_t0,
        )
