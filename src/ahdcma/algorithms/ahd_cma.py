"""AHD-CMA — Adaptive Hybrid Dhole + CMA-ES with entropy-driven phase switching.

Implements the main contribution per Research Proposal §4.3, with the
controller retuned after Phase 5 acceptance failure (see
``docs/spec_deviations.md`` 2026-05-10):

* **Initialization** — chaotic Tent-map sampling of the search space.
* **Default mode is EXPLOIT** — pure CMA-ES per generation. This makes
  AHD-CMA fall back to vanilla CMA-ES on smooth basins where the
  hybrid would only add noise.
* **Stagnation detection** — every generation we measure whether
  CMA-ES's best fitness has improved more than ``stagnation_eps`` over
  the last ``stagnation_window`` generations. When it has stalled we
  switch to HYBRID (DOA refreshes the bottom 70%, CMA-ES the top 30%)
  for ``hybrid_burst`` generations, then return to EXPLOIT. If
  stagnation continues after the burst, we promote to EXPLORE (full
  DOA) until improvement resumes.
* **Entropy / ruggedness signals are still recorded** in History for
  the paper's figures, but no longer drive mode selection — the
  diagnostic showed that lag-1 autocorrelation does not separate
  smooth from rugged on the CEC-2022 search box.
"""

from __future__ import annotations

import time
from typing import Any

import cma
import numpy as np
from numpy.typing import NDArray

from ahdcma.algorithms.base import (
    FitnessFn,
    OptimizationResult,
    Optimizer,
    SearchSpace,
)
from ahdcma.controller.entropy import population_entropy
from ahdcma.controller.phase_switch import AdaptivePhaseController
from ahdcma.controller.ruggedness import ruggedness
from ahdcma.search_space.tent_map import tent_map_init


class AHDCMA(Optimizer):
    """Adaptive Hybrid Dhole + CMA-ES."""

    def __init__(
        self,
        config: dict[str, Any],
        fitness_fn: FitnessFn,
        search_space: SearchSpace,
        *,
        run_id: str = "anonymous",
    ) -> None:
        super().__init__(config, fitness_fn, search_space, run_id=run_id)
        if search_space.dim < 2:
            raise ValueError("AHD-CMA requires dim >= 2")

        self.n: int = int(config["population_size"])
        self.t_max: int = int(config["max_generations"])
        self.seed: int = int(config["seed"])
        if self.n < 4:
            raise ValueError("AHD-CMA needs population_size >= 4")

        init_cfg = config.get("init", {})
        self.tent_iterations: int = int(init_cfg.get("tent_iterations", 100))

        self.controller = AdaptivePhaseController(config["controller"])

        cmaes_cfg = config.get("cmaes", {})
        self.cmaes_sigma: float = float(cmaes_cfg.get("initial_sigma", 0.3))

        # Subpopulation split sizes.
        # In EXPLOIT mode we let CMA-ES own the *whole* population --
        # earlier 50/50 splits gave DOA half the budget and hurt on
        # smooth landscapes (see spec_deviations 2026-05-10). HYBRID
        # keeps the proposal's 30/70 CMA/DOA blend.
        self._k_exploit: int = self.n
        self._k_hybrid: int = max(2, int(round(0.3 * self.n)))

        # Stagnation override (added 2026-05-10 after Phase 5 acceptance failure).
        stag_cfg = config.get("stagnation", {})
        self.stag_window: int = int(stag_cfg.get("window", 5))
        self.stag_eps: float = float(stag_cfg.get("eps", 1e-8))
        self.hybrid_burst: int = int(stag_cfg.get("hybrid_burst", 3))
        self.explore_burst: int = int(stag_cfg.get("explore_burst", 3))
        # Ablation knob: disable the probe-lock test entirely so the
        # algorithm always falls through to the stagnation-burst path
        # after the probe window. Used by the no_lock ablation variant.
        self.disable_lock: bool = bool(stag_cfg.get("disable_lock", False))
        # Skip the diagnostic ruggedness probes (default ON since the
        # Phase 5 controller redesign no longer reads them for mode
        # selection). With 3 probes x walk_length evals per generation,
        # ruggedness logging adds ~30 extra fitness calls per gen --
        # negligible for CEC-2022 but ~1 GPU-hour per gen for LoRA.
        # Set ``skip_ruggedness: false`` in the algo config to restore
        # the diagnostic probes for the paper's Figure 2.
        self.skip_ruggedness: bool = bool(config.get("skip_ruggedness", True))

    def _evaluate(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array([float(self.fitness_fn(x)) for x in X], dtype=np.float64)

    @staticmethod
    def _doa_step(
        X: NDArray[np.float64],
        F: NDArray[np.float64],
        x_best: NDArray[np.float64],
        x_worst: NDArray[np.float64],
        x_mean: NDArray[np.float64],
        t: int,
        sp: SearchSpace,
        rng: np.random.Generator,
        fitness: FitnessFn,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """One full DOA iteration (eqs. 6-9) on a sub-population.

        Updates ``X``/``F`` in place with greedy elitist replacement and
        returns the new arrays.
        """
        n, d = X.shape
        ub, lb = sp.upper, sp.lower

        # Phase 1 -- attack toward prey
        r1 = rng.uniform(size=(n, 1))
        r2 = rng.uniform()
        prey = x_best + r2 * (x_mean - x_worst)
        big_i = rng.choice([1, 2], size=(n, 1))
        X_p1 = sp.clip(X + r1 * (prey - big_i * X))
        F_p1 = np.array([float(fitness(x)) for x in X_p1], dtype=np.float64)
        improved = F_p1 <= F
        X = np.where(improved[:, None], X_p1, X)
        F = np.where(improved, F_p1, F)

        # Phase 2 -- chase
        r3 = rng.uniform(size=(n, d))
        X_p2 = sp.clip(X + (1.0 - 2.0 * r3) * (ub - lb) / float(t))
        F_p2 = np.array([float(fitness(x)) for x in X_p2], dtype=np.float64)
        improved = F_p2 <= F
        X = np.where(improved[:, None], X_p2, X)
        F = np.where(improved, F_p2, F)
        return X, F

    def _make_cmaes(self, x0: NDArray[np.float64], popsize: int) -> cma.CMAEvolutionStrategy:
        sp = self.search_space
        opts = {
            "popsize": int(popsize),
            "bounds": [sp.lower.tolist(), sp.upper.tolist()],
            "seed": self.seed if self.seed > 0 else 1,
            "verbose": -9,
            "verb_log": 0,
            "verb_disp": 0,
        }
        return cma.CMAEvolutionStrategy(x0.tolist(), self.cmaes_sigma, opts)

    def optimize(self) -> OptimizationResult:
        sp = self.search_space
        rng = np.random.default_rng(self.seed)
        d = sp.dim
        lb, ub = sp.lower, sp.upper

        X = lb + tent_map_init(self.n, d, iterations=self.tent_iterations, seed=self.seed) * (
            ub - lb
        )
        F = self._evaluate(X)
        x0 = X[int(np.argmin(F))]
        es = self._make_cmaes(x0, popsize=self._k_exploit)

        self._history.append(
            0,
            X,
            F,
            mode="init",
            entropy=population_entropy(X, bins=self.controller.entropy_bins),
            ruggedness=float("nan"),
        )

        wall_t0 = time.time()
        # Track stagnation: best fitness at each generation.
        best_history: list[float] = [float(np.min(F))]
        # Elitism: keep an explicit copy of the global best individual.
        global_best_x: NDArray[np.float64] = X[int(np.argmin(F))].copy()
        # Burst counters for transient mode overrides.
        hybrid_left = 0
        explore_left = 0
        # Probe phase: first ``probe_gens`` generations are pure
        # exploit, then we lock into either ``cma_locked`` (smooth
        # landscape -- stay in pure CMA-ES forever) or fall through to
        # the stagnation-driven hybrid logic.
        probe_gens = max(2, self.stag_window)
        cma_locked = False

        for t in range(1, self.t_max + 1):
            # Diagnostic-only signals (recorded to History, no longer
            # used for mode selection -- see module docstring).
            ent = population_entropy(X, bins=self.controller.entropy_bins)
            if self.skip_ruggedness:
                # Skip the 3 x walk_length extra fitness calls per
                # generation. Mode selection never reads this value;
                # only paper-figure code might want it.
                rug = float("nan")
            else:
                order = np.argsort(F)
                probes = [
                    X[order[0]],
                    X[order[len(order) // 2]],
                    X[order[rng.integers(len(order))]],
                ]
                rugs = [
                    ruggedness(
                        self.fitness_fn,
                        p,
                        walk_length=self.controller.walk_length,
                        step_size=0.05 * float(np.mean(sp.upper - sp.lower)),
                        seed=self.seed + t * 7 + j,
                        bounds=(float(sp.lower[0]), float(sp.upper[0])),
                    )
                    for j, p in enumerate(probes)
                ]
                rug = float(np.median(rugs))

            # Stagnation-driven mode selection. Default is EXPLOIT
            # (pure CMA-ES). When the recent improvement is below
            # stag_eps we burst into HYBRID; if stagnation continues
            # we burst into EXPLORE.
            # End-of-probe lock-in: if CMA-ES descended noticeably
            # during the probe (best fitness halved at least once),
            # the landscape is smooth-enough that pure CMA-ES is the
            # right strategy and we lock the mode to exploit. The
            # threshold is intentionally lenient -- it's better to
            # over-lock than under-lock, because hybrid mode rarely
            # helps a converging CMA-ES.
            if (
                not self.disable_lock
                and not cma_locked
                and len(best_history) == probe_gens + 1
            ):
                init_best = best_history[0]
                probe_best = best_history[-1]
                # Three locking conditions, any of which suffices:
                # 1. positive best_history values, ratio >= 2.
                # 2. either-sign large absolute improvement.
                # 3. probe best is already very small (we're done).
                if (
                    (init_best > 0 and probe_best > 0 and init_best / probe_best >= 2.0)
                    or init_best - probe_best > 1.0 * (abs(probe_best) + 1.0)
                    or probe_best < 1e-6
                ):
                    cma_locked = True

            if cma_locked or t <= probe_gens:
                mode = "exploit"
            elif explore_left > 0:
                mode = "explore"
                explore_left -= 1
            elif hybrid_left > 0:
                mode = "hybrid"
                hybrid_left -= 1
            elif len(best_history) >= self.stag_window + 1:
                window_best = min(best_history[-self.stag_window - 1 :])
                last_best = best_history[-1]
                improvement = window_best - last_best
                # Relative improvement: we say CMA-ES is *progressing*
                # if the best fitness shrank by at least a tiny relative
                # margin (or stag_eps absolute) over the window. Using
                # 1e-4 keeps us in pure CMA-ES whenever it's making any
                # measurable progress, only firing the hybrid burst when
                # CMA-ES is genuinely stuck.
                rel_thresh = max(self.stag_eps, abs(window_best) * 1e-4)
                if improvement < rel_thresh:
                    # Count *recent CMA-ES bursts that already failed*.
                    # If a hybrid burst just finished and didn't help,
                    # promote to explore. Otherwise try hybrid first.
                    last_burst = (
                        self._history.mode_per_gen[-1] if self._history.mode_per_gen else "init"
                    )
                    if last_burst == "hybrid" and self.explore_burst > 0:
                        mode = "explore"
                        explore_left = self.explore_burst - 1
                    elif self.hybrid_burst > 0:
                        mode = "hybrid"
                        hybrid_left = self.hybrid_burst - 1
                    else:
                        mode = "exploit"
                else:
                    mode = "exploit"
            else:
                mode = "exploit"

            # Record the controller's would-have-said decision too, so
            # the History trace lets us correlate the diagnostic
            # signals with mode if a future analysis wants to.
            _ = self.controller.select_mode(entropy=ent, ruggedness=rug, t=t)

            if mode == "explore":
                k_top = 0
            elif mode == "exploit":
                k_top = self._k_exploit
            else:
                k_top = self._k_hybrid

            order = np.argsort(F)
            top_idx = order[:k_top] if k_top > 0 else np.array([], dtype=np.int64)
            bot_idx = order[k_top:]

            # CMA-ES generates fresh samples for the top-K slot. We must
            # tell() pycma the same vectors we asked, with their measured
            # fitness; mixing in DOA samples biases the covariance update.
            X_top_new: NDArray[np.float64] | None = None
            F_top_new: NDArray[np.float64] | None = None
            if k_top > 0:
                if int(es.popsize) != k_top:
                    # Re-seed CMA-ES around the current global best when the
                    # required popsize changes (mode flipped between exploit
                    # and hybrid).
                    es = self._make_cmaes(X[top_idx[0]], popsize=k_top)
                asked = es.ask()
                X_top_new = sp.clip(np.asarray(asked, dtype=np.float64))
                F_top_new = self._evaluate(X_top_new)
                es.tell([list(x) for x in asked], F_top_new.tolist())

            # DOA step for the bottom block (and the whole pop in explore mode)
            if bot_idx.size > 0:
                X_bot = X[bot_idx]
                F_bot = F[bot_idx]
                best_idx = int(np.argmin(F))
                worst_idx = int(np.argmax(F))
                X_bot, F_bot = self._doa_step(
                    X_bot,
                    F_bot,
                    x_best=X[best_idx],
                    x_worst=X[worst_idx],
                    x_mean=X.mean(axis=0),
                    t=t,
                    sp=sp,
                    rng=rng,
                    fitness=self.fitness_fn,
                )
            else:
                X_bot = np.empty((0, d), dtype=np.float64)
                F_bot = np.empty((0,), dtype=np.float64)

            if k_top > 0 and X_top_new is not None and F_top_new is not None:
                X = np.vstack([X_top_new, X_bot])
                F = np.concatenate([F_top_new, F_bot])
            else:
                X = X_bot
                F = F_bot

            # Elitism: ensure the running best is in the new population.
            # Otherwise hybrid bursts can throw away CMA-ES's best
            # sample and inflate the perceived stagnation signal, which
            # in turn triggers more bursts -- a feedback loop the
            # earlier implementation had.
            current_best = float(np.min(F))
            if current_best > best_history[-1]:
                worst_idx = int(np.argmax(F))
                X[worst_idx] = global_best_x
                F[worst_idx] = best_history[-1]
            else:
                global_best_x = X[int(np.argmin(F))].copy()

            self._history.append(t, X, F, mode=mode, entropy=ent, ruggedness=rug)
            # Track best-of-run for stagnation detection.
            best_history.append(min(best_history[-1], float(np.min(F))))

        best_idx = int(np.argmin(F))
        return OptimizationResult(
            best_x=X[best_idx].copy(),
            best_f=float(F[best_idx]),
            history=self._history,
            config_snapshot=self.config,
            run_id=self.run_id,
            wall_time=time.time() - wall_t0,
        )
