"""Tests for landscape ruggedness via random-walk autocorrelation."""

from __future__ import annotations

import numpy as np

from ahdcma.controller.ruggedness import random_walk_autocorrelation, ruggedness
from tests.conftest import rastrigin_05, sphere_05


def test_smooth_quadratic_high_autocorrelation() -> None:
    x0 = np.full(5, 0.5) + 0.1
    r1 = random_walk_autocorrelation(
        sphere_05,
        x0,
        walk_length=200,
        step_size=0.01,
        seed=0,
    )
    assert r1 > 0.5


def test_rugged_landscape_lower_autocorrelation() -> None:
    x0 = np.full(5, 0.3)
    r_smooth = random_walk_autocorrelation(sphere_05, x0, walk_length=200, step_size=0.05, seed=42)
    r_rugged = random_walk_autocorrelation(
        rastrigin_05, x0, walk_length=200, step_size=0.05, seed=42
    )
    assert r_rugged < r_smooth


def test_ruggedness_wrapper_in_unit_interval() -> None:
    x0 = np.full(3, 0.5)
    r = ruggedness(rastrigin_05, x0, walk_length=100, step_size=0.05, seed=0)
    assert 0.0 <= r <= 1.0


def test_constant_fitness_returns_zero() -> None:
    def constant(_: np.ndarray) -> float:
        return 1.0

    r1 = random_walk_autocorrelation(constant, np.zeros(3), walk_length=50, seed=0)
    assert r1 == 0.0


def test_invalid_walk_length() -> None:
    import pytest

    with pytest.raises(ValueError):
        random_walk_autocorrelation(sphere_05, np.zeros(3), walk_length=2, seed=0)


def test_reproducibility() -> None:
    x0 = np.full(4, 0.4)
    a = random_walk_autocorrelation(sphere_05, x0, walk_length=50, seed=99)
    b = random_walk_autocorrelation(sphere_05, x0, walk_length=50, seed=99)
    assert a == b
