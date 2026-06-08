"""Tests for ahdcma.stats.tests."""

from __future__ import annotations

import numpy as np
import pytest

from ahdcma.stats.tests import cliffs_delta, friedman_test, wilcoxon_pairwise


def test_wilcoxon_returns_low_pvalue_for_clear_winner() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(loc=10.0, size=30)
    better = base - 2.0  # always smaller
    df = wilcoxon_pairwise({"baseline": base, "better": better}, baseline_name="baseline")
    assert (df["algo"] == "better").any()
    row = df[df["algo"] == "better"].iloc[0]
    assert row["p_value"] < 1e-3
    assert row["win"] == 30


def test_wilcoxon_handles_equal_arrays() -> None:
    arr = np.arange(20, dtype=float)
    df = wilcoxon_pairwise({"a": arr, "b": arr.copy()}, baseline_name="a")
    row = df.iloc[0]
    assert row["p_value"] == 1.0
    assert row["win"] == 0
    assert row["tie"] == 20


def test_wilcoxon_unknown_baseline() -> None:
    with pytest.raises(KeyError):
        wilcoxon_pairwise({"a": np.zeros(5)}, baseline_name="missing")


def test_friedman_significant_when_one_dominates() -> None:
    rng = np.random.default_rng(1)
    n = 40
    a = rng.normal(size=n)
    b = rng.normal(size=n) + 0.1
    c = rng.normal(size=n) + 5.0
    stat, p = friedman_test({"a": a, "b": b, "c": c})
    assert stat > 0
    assert p < 1e-3


def test_friedman_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        friedman_test({"a": np.zeros(5), "b": np.zeros(7)})


def test_cliffs_delta_extremes() -> None:
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([10.0, 20.0, 30.0])
    assert cliffs_delta(a, b) == pytest.approx(-1.0)
    assert cliffs_delta(b, a) == pytest.approx(1.0)


def test_cliffs_delta_zero_for_identical() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0])
    assert cliffs_delta(a, a.copy()) == pytest.approx(0.0)
