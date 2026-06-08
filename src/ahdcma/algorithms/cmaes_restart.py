"""IPOP-CMA-ES and BIPOP-CMA-ES wrappers via pycma's ``cma.fmin``.

IPOP-CMA-ES (Auger and Hansen, 2005) restarts CMA-ES on stagnation with
the population size *doubled* on each restart. BIPOP-CMA-ES (Hansen,
2009) alternates between IPOP-style doubling restarts and small-population
restarts, picking whichever spent fewer function evaluations so far.

Both are implemented through pycma's ``cma.fmin2`` interface which has
the restart machinery baked in. We just translate our ``Optimizer``
contract to its kwargs.
"""

from __future__ import annotations

import time
from typing import Any

import cma
import numpy as np

from ahdcma.algorithms.base import (
    FitnessFn,
    OptimizationResult,
    Optimizer,
    SearchSpace,
)


class _RestartCMA(Optimizer):
    """Common logic for IPOP / BIPOP restart variants."""

    def __init__(
        self,
        config: dict[str, Any],
        fitness_fn: FitnessFn,
        search_space: SearchSpace,
        *,
        bipop: bool,
        run_id: str = "anonymous",
    ) -> None:
        super().__init__(config, fitness_fn, search_space, run_id=run_id)
        if search_space.dim < 2:
            raise ValueError("IPOP/BIPOP-CMA-ES requires dim >= 2")
        self.population_size: int = int(config["population_size"])
        self.t_max: int = int(config["max_generations"])
        self.sigma: float = float(config.get("initial_sigma", 0.3))
        self.seed: int = int(config["seed"])
        self.restarts: int = int(config.get("restarts", 9))
        self._bipop = bipop

    def optimize(self) -> OptimizationResult:
        sp = self.search_space
        x0 = (0.5 * (sp.lower + sp.upper)).tolist()
        max_fevals = self.population_size * self.t_max

        opts = {
            "popsize": self.population_size,
            "bounds": [sp.lower.tolist(), sp.upper.tolist()],
            "seed": self.seed if self.seed > 0 else 1,
            "verbose": -9,
            "verb_log": 0,
            "verb_disp": 0,
            "maxfevals": max_fevals,
        }
        wall_t0 = time.time()

        def _f(x: list[float]) -> float:
            return float(self.fitness_fn(np.asarray(x, dtype=np.float64)))

        es = cma.fmin2(
            _f,
            x0,
            self.sigma,
            options=opts,
            restarts=self.restarts,
            bipop=self._bipop,
        )[1]

        # Build a single-row History so downstream tools still work.
        best_x = np.asarray(es.best.x, dtype=np.float64)
        best_f = float(es.best.f) if es.best.f is not None else float("inf")
        self._history.append(
            0,
            best_x[None, :],
            np.array([best_f], dtype=np.float64),
            mode="ipop" if not self._bipop else "bipop",
        )
        return OptimizationResult(
            best_x=best_x,
            best_f=best_f,
            history=self._history,
            config_snapshot=self.config,
            run_id=self.run_id,
            wall_time=time.time() - wall_t0,
        )


class IPOPCMAES(_RestartCMA):
    """IPOP-CMA-ES: increasing-population restart strategy."""

    def __init__(
        self,
        config: dict[str, Any],
        fitness_fn: FitnessFn,
        search_space: SearchSpace,
        *,
        run_id: str = "anonymous",
    ) -> None:
        super().__init__(config, fitness_fn, search_space, bipop=False, run_id=run_id)


class BIPOPCMAES(_RestartCMA):
    """BIPOP-CMA-ES: alternating-restart strategy."""

    def __init__(
        self,
        config: dict[str, Any],
        fitness_fn: FitnessFn,
        search_space: SearchSpace,
        *,
        run_id: str = "anonymous",
    ) -> None:
        super().__init__(config, fitness_fn, search_space, bipop=True, run_id=run_id)
