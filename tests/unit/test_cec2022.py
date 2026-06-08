"""Unit tests for the CEC-2022 problem suite (official opfunu backend)."""

from __future__ import annotations

import numpy as np
import pytest

from ahdcma.fitness.cec2022 import (
    ALL_NAMES,
    SUPPORTED_DIMS,
    get_legacy_problem,
    get_problem,
)


@pytest.mark.parametrize("name", ALL_NAMES)
def test_each_problem_callable(name: str) -> None:
    prob = get_problem(name, dim=10)
    val = prob(np.zeros(10))
    assert np.isfinite(val)


@pytest.mark.parametrize("dim", [10, 20])
@pytest.mark.parametrize("name", ALL_NAMES)
def test_error_at_optimum_near_zero(name: str, dim: int) -> None:
    """The official CEC sanity check: error f(x*) - f_bias == 0 at the
    shift (global optimum). This validates that we apply the official
    rotation/shift/bias correctly."""
    prob = get_problem(name, dim=dim)
    err_at_opt = prob(prob.shift)
    assert abs(err_at_opt) < 1e-6
    # A random interior point should be no better than the optimum.
    rng = np.random.default_rng(0)
    err_random = prob(rng.uniform(prob.bound[0], prob.bound[1], size=dim))
    assert err_random >= err_at_opt - 1e-6


@pytest.mark.parametrize("name", ["F1_zakharov", "F5_levy", "F9_composition1"])
def test_matches_opfunu_minus_bias(name: str) -> None:
    """Our callable returns exactly opfunu's evaluate minus the bias."""
    from ahdcma.fitness.cec2022 import _OPFUNU_MAP, _build_opfunu

    prob = get_problem(name, dim=10)
    inst = _build_opfunu(_OPFUNU_MAP[name][0], 10)
    rng = np.random.default_rng(7)
    x = rng.uniform(-100, 100, size=10)
    np.testing.assert_allclose(prob(x), float(inst.evaluate(x)) - inst.f_bias, rtol=1e-9)


def test_metadata_exposed() -> None:
    prob = get_problem("F5_levy", dim=10)
    assert prob.bound == (-100.0, 100.0)
    assert prob.f_bias == 900.0
    assert "Levy" in prob.display_name
    assert prob.shift.shape == (10,)


def test_problem_deterministic_in_name_and_dim() -> None:
    a = get_problem("F5_levy", dim=10)
    b = get_problem("F5_levy", dim=10)
    np.testing.assert_array_equal(a.shift, b.shift)
    # Caching returns the same underlying opfunu instance.
    assert a(np.ones(10)) == b(np.ones(10))


def test_unknown_problem_raises() -> None:
    with pytest.raises(KeyError):
        get_problem("F99", dim=10)


def test_unsupported_dim_raises() -> None:
    # 30 is NOT an official CEC-2022 dimension.
    with pytest.raises(ValueError, match="only defined for dims"):
        get_problem("F1_zakharov", dim=30)


@pytest.mark.parametrize("dim", SUPPORTED_DIMS)
@pytest.mark.parametrize("name", ["F1_zakharov", "F5_levy", "F9_composition1"])
def test_supported_dimension_handling(name: str, dim: int) -> None:
    prob = get_problem(name, dim=dim)
    assert prob.shift.shape == (dim,)
    assert np.isfinite(prob(np.zeros(dim)))


def test_legacy_backend_still_works() -> None:
    """Legacy textbook problems remain reproducible for old result files."""
    lp = get_legacy_problem("F1_bent_cigar", dim=30)
    assert lp.shift.shape == (30,)
    # f(shift) == 0 for the textbook bent cigar (optimum at the shift).
    assert abs(lp(lp.shift)) < 1e-6
