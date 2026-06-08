"""Tests for population entropy."""

from __future__ import annotations

import numpy as np

from ahdcma.controller.entropy import population_entropy


def test_uniform_population_high_entropy() -> None:
    rng = np.random.default_rng(0)
    pop = rng.uniform(size=(500, 5))
    h = population_entropy(pop, bins=10)
    # Maximum is 5 * log2(10) ≈ 16.61. Uniform sample should be close.
    assert h > 14.0


def test_collapsed_population_zero_entropy() -> None:
    pop = np.full((50, 4), 0.5)
    h = population_entropy(pop, bins=10)
    assert h == 0.0


def test_partial_collapse_lower_than_uniform() -> None:
    rng = np.random.default_rng(1)
    uniform_pop = rng.uniform(size=(200, 3))
    clustered = rng.normal(loc=0.5, scale=0.02, size=(200, 3))
    clustered = np.clip(clustered, 0.0, 1.0)
    h_uniform = population_entropy(uniform_pop, bins=10)
    h_cluster = population_entropy(clustered, bins=10)
    assert h_cluster < h_uniform


def test_invalid_input() -> None:
    import pytest

    with pytest.raises(ValueError):
        population_entropy(np.zeros((5,)), bins=10)
    with pytest.raises(ValueError):
        population_entropy(np.zeros((5, 2)), bins=1)


def test_empty_population_returns_zero() -> None:
    h = population_entropy(np.zeros((0, 3)), bins=10)
    assert h == 0.0
