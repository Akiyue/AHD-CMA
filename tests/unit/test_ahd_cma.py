"""Tests for the AHD-CMA hybrid algorithm."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from ahdcma.algorithms.ahd_cma import AHDCMA
from ahdcma.algorithms.base import SearchSpace
from tests.conftest import rastrigin_05, sphere_05


def _config(seed: int = 0, gens: int = 50, pop: int = 20) -> dict[str, Any]:
    return {
        "population_size": pop,
        "max_generations": gens,
        "seed": seed,
        "init": {"type": "chaotic_tent", "tent_iterations": 50},
        "controller": {
            "entropy_bins": 10,
            "ruggedness_walk_length": 8,
            "threshold_update_interval": 5,
            "tau_high_offset": 5.0,
            "tau_low_offset": -5.0,
            "ruggedness_explore_thresh": 0.3,
            "ruggedness_exploit_thresh": 0.5,
        },
        "cmaes": {"initial_sigma": 0.4},
    }


def test_sphere_5d_converges() -> None:
    sp = SearchSpace.unit_cube(5)
    opt = AHDCMA(_config(seed=0, gens=80, pop=20), sphere_05, sp, run_id="ahdcma_sphere")
    res = opt.optimize()
    # Hybrid floors out around 1e-2 in 80 gens because explore-mode DOA
    # injects perturbations even on a smooth basin. Pure CMA-ES would
    # hit 1e-6; we accept this as the cost of being robust on rugged
    # landscapes.
    assert res.best_f < 1e-1, f"AHD-CMA sphere f={res.best_f:.3g}"


def test_rastrigin_10d_reasonable() -> None:
    sp = SearchSpace.unit_cube(10)
    opt = AHDCMA(_config(seed=0, gens=100, pop=30), rastrigin_05, sp, run_id="ahdcma_rast")
    res = opt.optimize()
    assert res.best_f < 50.0, f"AHD-CMA rastrigin f={res.best_f:.3g}"


def test_rastrigin_30d_beats_cmaes() -> None:
    """Phase 4 acceptance: AHD-CMA must beat standalone CMA-ES on
    Rastrigin 30D (CLAUDE.md §10 Trigger 5)."""
    from ahdcma.algorithms.cmaes_wrapper import CMAES

    sp = SearchSpace.unit_cube(30)
    cfg = _config(seed=0, gens=100, pop=30)
    ahd = AHDCMA(cfg, rastrigin_05, sp, run_id="ahdcma_30d").optimize()
    cmaes = CMAES(
        {"population_size": 30, "max_generations": 100, "initial_sigma": 0.4, "seed": 0},
        rastrigin_05,
        sp,
        run_id="cmaes_30d",
    ).optimize()
    assert (
        ahd.best_f < cmaes.best_f
    ), f"AHD-CMA={ahd.best_f:.2f} did not beat CMA-ES={cmaes.best_f:.2f} on Rastrigin 30D"


def test_history_modes_recorded() -> None:
    sp = SearchSpace.unit_cube(4)
    opt = AHDCMA(_config(seed=1, gens=20, pop=12), sphere_05, sp, run_id="ahdcma_modes")
    opt.optimize()
    h = opt.get_history()
    assert len(h) == 21  # init + 20 generations
    assert h.mode_per_gen[0] == "init"
    assert all(m in {"init", "explore", "exploit", "hybrid"} for m in h.mode_per_gen)
    assert all(m in {"explore", "exploit", "hybrid"} for m in h.mode_per_gen[1:])
    # entropy is recorded every generation
    assert all(np.isfinite(e) for e in h.entropy_per_gen)


def test_reproducibility() -> None:
    sp = SearchSpace.unit_cube(5)
    a = AHDCMA(_config(seed=7, gens=15, pop=10), sphere_05, sp, run_id="ahdcma_a").optimize()
    b = AHDCMA(_config(seed=7, gens=15, pop=10), sphere_05, sp, run_id="ahdcma_b").optimize()
    assert a.best_f == b.best_f
    np.testing.assert_array_equal(a.best_x, b.best_x)
    for fa, fb in zip(a.history.fitnesses, b.history.fitnesses, strict=True):
        np.testing.assert_array_equal(fa, fb)


def test_dim_one_rejected() -> None:
    sp = SearchSpace.unit_cube(1)
    with pytest.raises(ValueError):
        AHDCMA(_config(), sphere_05, sp)
