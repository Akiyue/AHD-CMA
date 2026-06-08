"""Hyperband (Li et al. 2017).

Multi-fidelity bandit that runs successive-halving brackets at
increasing fidelities. Per the paper, the scheduling is::

    s_max = floor(log_eta(R))
    for s in [s_max, s_max-1, ..., 0]:
        n = ceil((s_max + 1) / (s + 1) * eta**s)
        r = R * eta**(-s)
        run successive_halving(n, r, s, eta)

The fitness function in our scaffolding is fidelity-agnostic; for
benchmark functions ``num_steps`` has no effect and Hyperband
degenerates to "random search with extra steps", which is exactly what
the paper claims as a worst-case bound. For LoRA fitness the
``num_steps`` knob is honoured.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ahdcma.algorithms.base import (
    OptimizationResult,
    Optimizer,
    SearchSpace,
)

FidelityFitness = Callable[[NDArray[np.float64], int], float]


def _wrap_constant_fidelity(
    fn: Callable[[NDArray[np.float64]], float],
) -> FidelityFitness:
    """Lift a non-fidelity fitness to a fidelity-aware one."""

    def _wrapped(x: NDArray[np.float64], _budget: int) -> float:
        return float(fn(x))

    return _wrapped


class Hyperband(Optimizer):
    """Hyperband bandit.

    Configuration::

        max_iter: int   # R, the maximum per-arm budget (e.g., training steps)
        eta:      float # halving factor, default 3
        max_brackets: int # number of brackets s; default floor(log_eta(R)) + 1
    """

    def __init__(
        self,
        config: dict[str, Any],
        fitness_fn: Callable[[NDArray[np.float64]], float] | FidelityFitness,
        search_space: SearchSpace,
        *,
        run_id: str = "anonymous",
        fidelity_aware: bool = False,
    ) -> None:
        super().__init__(config, fitness_fn, search_space, run_id=run_id)  # type: ignore[arg-type]
        self.max_iter: int = int(config.get("max_iter", config.get("max_generations", 50)))
        self.eta: float = float(config.get("eta", 3.0))
        self.seed: int = int(config["seed"])
        self._fidelity_aware = fidelity_aware
        self._fitness: FidelityFitness = (
            fitness_fn  # type: ignore[assignment]
            if fidelity_aware
            else _wrap_constant_fidelity(fitness_fn)  # type: ignore[arg-type]
        )

    def optimize(self) -> OptimizationResult:
        sp = self.search_space
        rng = np.random.default_rng(self.seed)
        lb, ub = sp.lower, sp.upper
        d = sp.dim
        R = self.max_iter
        eta = self.eta
        s_max = int(math.floor(math.log(R, eta)))
        wall_t0 = time.time()

        best_x = lb + rng.uniform(size=d) * (ub - lb)
        best_f = float("inf")
        gen = 0

        for s in range(s_max, -1, -1):
            n = int(math.ceil((s_max + 1) / (s + 1) * eta**s))
            r = R * eta ** (-s)

            arms = lb + rng.uniform(size=(n, d)) * (ub - lb)
            for i in range(s + 1):
                budget = int(round(r * eta**i))
                F = np.array(
                    [float(self._fitness(arm, budget)) for arm in arms],
                    dtype=np.float64,
                )
                idx_best = int(np.argmin(F))
                if F[idx_best] < best_f:
                    best_f = float(F[idx_best])
                    best_x = arms[idx_best].copy()
                self._history.append(gen, arms, F, mode=f"hb_s{s}_i{i}")
                gen += 1

                if i == s:
                    break
                k = max(1, int(math.floor(arms.shape[0] / eta)))
                survivors = np.argsort(F)[:k]
                arms = arms[survivors]

        return OptimizationResult(
            best_x=best_x,
            best_f=best_f,
            history=self._history,
            config_snapshot=self.config,
            run_id=self.run_id,
            wall_time=time.time() - wall_t0,
        )
