"""Tests for chaotic Tent-map initialization."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from ahdcma.search_space.tent_map import tent_map_init


def test_shape_and_bounds() -> None:
    samples = tent_map_init(100, 11, iterations=50, seed=0)
    assert samples.shape == (100, 11)
    assert np.all(samples >= 0.0)
    assert np.all(samples <= 1.0)


def test_reproducible_same_seed() -> None:
    a = tent_map_init(50, 5, iterations=100, seed=123)
    b = tent_map_init(50, 5, iterations=100, seed=123)
    np.testing.assert_array_equal(a, b)


def test_different_seed_diverges() -> None:
    a = tent_map_init(50, 5, iterations=100, seed=1)
    b = tent_map_init(50, 5, iterations=100, seed=2)
    assert not np.array_equal(a, b)


def test_uniformity_versus_iid_uniform() -> None:
    """Tent-map samples should be at least as uniform as IID uniform draws.

    We compare the KS statistic (distance from the standard uniform CDF)
    on a per-dimension basis. Any single dimension can be unlucky, so we
    aggregate over dimensions and require the *median* KS distance of the
    Tent map to not exceed that of IID uniform by more than a small slack.
    """
    n, d = 1000, 8
    tent = tent_map_init(n, d, iterations=200, seed=42)

    rng = np.random.default_rng(42)
    iid = rng.uniform(size=(n, d))

    tent_ks = np.array([stats.kstest(tent[:, j], "uniform").statistic for j in range(d)])
    iid_ks = np.array([stats.kstest(iid[:, j], "uniform").statistic for j in range(d)])

    assert np.median(tent_ks) <= np.median(iid_ks) + 0.02


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        tent_map_init(0, 5, iterations=10, seed=0)
    with pytest.raises(ValueError):
        tent_map_init(5, 0, iterations=10, seed=0)
    with pytest.raises(ValueError):
        tent_map_init(5, 5, iterations=10, seed=0, mu=0.0)
    with pytest.raises(ValueError):
        tent_map_init(5, 5, iterations=10, seed=0, mu=1.0)
