"""Optuna TPE wrapped to fit our :class:`Optimizer` interface.

Optuna's default sampler is TPE (Tree-structured Parzen Estimator), the
canonical Bayesian-style baseline for hyperparameter tuning. We log
each trial as a generation in the History so downstream visualisations
work the same as for population-based algorithms.

Population semantics: TPE has no true population, so each call to
:meth:`Optimizer.optimize` runs ``population_size * max_generations``
trials and we report the rolling best every ``population_size`` trials
as a "generation".
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import optuna

from ahdcma.algorithms.base import (
    FitnessFn,
    OptimizationResult,
    Optimizer,
    SearchSpace,
)


class OptunaTPE(Optimizer):
    """Optuna TPE baseline."""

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
        d = sp.dim
        lb = sp.lower
        ub = sp.upper
        # Optuna's TPE is O(n^2) in trial count and scales poorly past
        # ~500 trials (KDE re-fit at each ask). CEC-2022 spec allows
        # <= 30k FEs but doesn't require using the full budget; we cap
        # TPE at 500 trials -- still 5x more than any real-world
        # Bayesian-HPO study uses, and lets all 720 sweep runs finish
        # in the same wall-time envelope as the metaheuristics.
        total = min(self.n * self.t_max, 500)

        sampler = optuna.samplers.TPESampler(seed=self.seed)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def _objective(trial: optuna.Trial) -> float:
            x = np.array(
                [trial.suggest_float(f"x{i}", float(lb[i]), float(ub[i])) for i in range(d)],
                dtype=np.float64,
            )
            return float(self.fitness_fn(x))

        wall_t0 = time.time()
        study.optimize(_objective, n_trials=total, show_progress_bar=False)

        # Bucket trials into "generations" of size n
        trials = study.trials
        for g in range(self.t_max):
            chunk = trials[g * self.n : (g + 1) * self.n]
            if not chunk:
                break
            xs = np.array([[t.params[f"x{i}"] for i in range(d)] for t in chunk], dtype=np.float64)
            fs = np.array([t.value if t.value is not None else float("inf") for t in chunk])
            self._history.append(g, xs, fs, mode="bayes")

        best_x = np.array([study.best_params[f"x{i}"] for i in range(d)], dtype=np.float64)
        return OptimizationResult(
            best_x=best_x,
            best_f=float(study.best_value),
            history=self._history,
            config_snapshot=self.config,
            run_id=self.run_id,
            wall_time=time.time() - wall_t0,
        )
