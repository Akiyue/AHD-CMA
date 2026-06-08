"""Sphere/Rastrigin/reproducibility tests for the Phase 7 baselines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from ahdcma.algorithms.base import OptimizationResult, Optimizer, SearchSpace
from ahdcma.algorithms.bohb import BOHB
from ahdcma.algorithms.gego import GEGO
from ahdcma.algorithms.grid_search import GridSearch
from ahdcma.algorithms.hyperband import Hyperband
from ahdcma.algorithms.ihaho import IHAHO
from ahdcma.algorithms.optuna_baseline import OptunaTPE
from ahdcma.algorithms.random_search import RandomSearch
from tests.conftest import rastrigin_05, sphere_05

BASELINES: list[type[Optimizer]] = [
    OptunaTPE,
    RandomSearch,
    GridSearch,
    Hyperband,
    BOHB,
    GEGO,
    IHAHO,
]


def _run(
    cls: type[Optimizer],
    *,
    dim: int,
    fitness: Any,
    pop: int = 15,
    gens: int = 30,
    seed: int = 0,
) -> OptimizationResult:
    cfg: dict[str, Any] = {
        "population_size": pop,
        "max_generations": gens,
        "seed": seed,
        "max_iter": 27,
        "eta": 3.0,
        "min_points_in_model": 5,
    }
    sp = SearchSpace.unit_cube(dim)
    return cls(cfg, fitness, sp, run_id=f"{cls.__name__}_test").optimize()


@pytest.mark.parametrize("cls", BASELINES)
def test_sphere_5d_finite(cls: type[Optimizer]) -> None:
    res = _run(cls, dim=5, fitness=sphere_05)
    assert np.isfinite(res.best_f)
    # Random/Grid won't necessarily get below 1e-2, but every algo
    # should at least beat the worst possible f≈1.25 on the unit cube.
    assert res.best_f < 1.0


@pytest.mark.parametrize("cls", BASELINES)
def test_rastrigin_10d_finite(cls: type[Optimizer]) -> None:
    res = _run(cls, dim=10, fitness=rastrigin_05, pop=20, gens=30)
    assert np.isfinite(res.best_f)


@pytest.mark.parametrize("cls", BASELINES)
def test_reproducibility(cls: type[Optimizer]) -> None:
    a = _run(cls, dim=5, fitness=sphere_05, pop=10, gens=15, seed=11)
    b = _run(cls, dim=5, fitness=sphere_05, pop=10, gens=15, seed=11)
    assert a.best_f == b.best_f
