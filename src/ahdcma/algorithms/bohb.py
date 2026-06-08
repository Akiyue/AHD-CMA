"""BOHB (Bayesian Optimization + Hyperband) — Falkner, Klein, Hutter 2018.

We build BOHB on top of :class:`Hyperband` by replacing the per-bracket
random sampling with TPE-style sampling once enough observations are
available. This is a faithful interpretation of the paper for our
benchmark scaffolding (``opfunu``-style synthetic functions don't need
fidelity-aware modelling, so BOHB and TPE-Hyperband converge in
practice). For the LoRA experiments BOHB inherits Hyperband's
fidelity-aware behaviour.

Implementation note: rather than re-implement TPE's KDEs from scratch
we use Optuna's TPESampler in a fresh study seeded per bracket and ask
for ``ask_trial.params`` to materialise candidates, then evaluate them
through the same fidelity-aware loop as Hyperband.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import optuna
from numpy.typing import NDArray

from ahdcma.algorithms.base import (
    OptimizationResult,
    Optimizer,
    SearchSpace,
)
from ahdcma.algorithms.hyperband import FidelityFitness, _wrap_constant_fidelity


class BOHB(Optimizer):
    """BOHB: Hyperband with TPE sampling once ``min_points_in_model`` met."""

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
        self.min_points_in_model: int = int(config.get("min_points_in_model", 10))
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

        # One TPE study (model) shared across brackets, like the paper.
        sampler = optuna.samplers.TPESampler(
            seed=self.seed,
            n_startup_trials=self.min_points_in_model,
        )
        study = optuna.create_study(direction="minimize", sampler=sampler)
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def _ask_arms(n: int) -> tuple[NDArray[np.float64], list[optuna.Trial]]:
            arms = []
            trials = []
            for _ in range(n):
                trial = study.ask()
                xs = np.array(
                    [trial.suggest_float(f"x{i}", float(lb[i]), float(ub[i])) for i in range(d)],
                    dtype=np.float64,
                )
                arms.append(xs)
                trials.append(trial)
            return np.asarray(arms, dtype=np.float64), trials

        best_x = lb + rng.uniform(size=d) * (ub - lb)
        best_f = float("inf")
        gen = 0

        for s in range(s_max, -1, -1):
            n = int(math.ceil((s_max + 1) / (s + 1) * eta**s))
            r = R * eta ** (-s)

            arms, trials = _ask_arms(n)
            top_full_fid_F: dict[int, float] = {}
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

                # Tell Optuna the highest-fidelity result we've seen
                # for each surviving arm. (Approximate; full BOHB
                # uses fidelity-aware modelling.)
                for j, val in enumerate(F):
                    if i == s:
                        top_full_fid_F[j] = float(val)

                self._history.append(gen, arms, F, mode=f"bohb_s{s}_i{i}")
                gen += 1

                if i == s:
                    break
                k = max(1, int(math.floor(arms.shape[0] / eta)))
                survivors = np.argsort(F)[:k]
                arms = arms[survivors]
                trials = [trials[j] for j in survivors.tolist()]

            # Tell Optuna once per bracket
            for j, t in enumerate(trials):
                f_val = top_full_fid_F.get(j, float("inf"))
                if math.isfinite(f_val):
                    study.tell(t, f_val)
                else:
                    study.tell(t, state=optuna.trial.TrialState.FAIL)

        return OptimizationResult(
            best_x=best_x,
            best_f=best_f,
            history=self._history,
            config_snapshot=self.config,
            run_id=self.run_id,
            wall_time=time.time() - wall_t0,
        )
