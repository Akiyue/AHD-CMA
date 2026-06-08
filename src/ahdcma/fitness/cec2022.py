"""CEC-2022 benchmark suite (official instances via ``opfunu``).

Implements all 12 problem categories from the CEC-2022 single-objective
real-parameter benchmark using the **official** shift vectors, rotation
matrices, and bias values shipped with the ``opfunu`` package (class
family :mod:`opfunu.cec_based.cec2022`). See ``docs/spec_deviations.md``
2026-06-05 entry, which supersedes the earlier "shifts only, no
rotations" implementation.

The official suite is only defined for dimensions ``{2, 10, 20}``;
``get_problem`` raises for any other dimension. The competition reports
10D and 20D, which is what the experiment pipeline uses.

The 12 official function identities (note these differ from the earlier
textbook placeholders — the suite is *not* simply Sphere/Rastrigin):

* ``F1``  — Shifted/Rotated Zakharov               (bias 300)
* ``F2``  — Shifted/Rotated Rosenbrock             (bias 400)
* ``F3``  — Shifted/Rotated Expanded Schaffer F7   (bias 600)
* ``F4``  — Shifted/Rotated Non-Continuous Rastrigin (bias 800)
* ``F5``  — Shifted/Rotated Levy                   (bias 900)
* ``F6``  — Hybrid Function 1                       (bias 1800)
* ``F7``  — Hybrid Function 2                       (bias 2000)
* ``F8``  — Hybrid Function 3                       (bias 2200)
* ``F9``  — Composition Function 1                  (bias 2300)
* ``F10`` — Composition Function 2                  (bias 2400)
* ``F11`` — Composition Function 3                  (bias 2600)
* ``F12`` — Composition Function 4                  (bias 2700)

Each problem is exposed as a callable :class:`Cec2022Problem`. The call
returns the **error** ``f(x) - f_bias`` so that the global optimum has
value ``0`` (standard CEC reporting; keeps log-scale convergence plots
meaningful and makes results comparable to the published literature).
Use :func:`get_problem(name, dim)` for the canonical configuration; it
is cached so the (heavy) opfunu instance is built once per (name, dim).

The legacy textbook base functions are retained below for auditability
and to keep pre-2026-06-05 result files reproducible, but they are no
longer wired into :func:`get_problem`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

# ---- Base mathematical functions on shifted coordinates ---------------

# All base functions take z = x - shift and return f(z), with f(0) = 0.


def _bent_cigar(z: NDArray[np.float64]) -> float:
    return float(z[0] ** 2 + 1e6 * np.sum(z[1:] ** 2))


def _schwefel(z: NDArray[np.float64]) -> float:
    # Shifted Schwefel 2.26: f(0) = 0 by construction (subtract dim*418.9829).
    d = z.size
    y = z + 420.9687
    contrib = np.where(
        np.abs(y) <= 500.0,
        y * np.sin(np.sqrt(np.abs(y))),
        0.0,
    )
    return float(418.9829 * d - np.sum(contrib))


def _bi_rastrigin(z: NDArray[np.float64]) -> float:
    # Lunacek bi-Rastrigin (simplified): two parabolic basins joined by
    # the standard Rastrigin grid.
    d = z.size
    mu0 = 2.5
    s = 1.0 - 1.0 / (2.0 * np.sqrt(d + 20.0) - 8.2)
    mu1 = -np.sqrt((mu0 * mu0 - 1.0) / s)
    y = 2.0 * np.sign(z + mu0) * 0.5  # centred sign approximation
    term1 = float(np.sum((y - mu0) ** 2))
    term2 = float(d + s * np.sum((y - mu1) ** 2))
    term3 = float(10.0 * (d - np.sum(np.cos(2.0 * np.pi * z))))
    return min(term1, term2) + term3


def _rosenbrock(z: NDArray[np.float64]) -> float:
    # Standard Rosenbrock; f(0)=0 because we shift before passing in.
    return float(np.sum(100.0 * (z[1:] - z[:-1] ** 2) ** 2 + (z[:-1] - 1.0) ** 2))


def _rastrigin(z: NDArray[np.float64]) -> float:
    return float(10.0 * z.size + np.sum(z * z - 10.0 * np.cos(2.0 * np.pi * z)))


def _ackley(z: NDArray[np.float64]) -> float:
    d = z.size
    a, b, c = 20.0, 0.2, 2.0 * np.pi
    s1 = float(np.sum(z * z))
    s2 = float(np.sum(np.cos(c * z)))
    return float(-a * np.exp(-b * np.sqrt(s1 / d)) - np.exp(s2 / d) + a + np.e)


def _griewank(z: NDArray[np.float64]) -> float:
    s = float(np.sum(z * z) / 4000.0)
    p = float(np.prod(np.cos(z / np.sqrt(np.arange(1, z.size + 1)))))
    return s - p + 1.0


def _happy_cat(z: NDArray[np.float64]) -> float:
    d = z.size
    norm2 = float(np.sum(z * z))
    return float(abs(norm2 - d) ** 0.25 + (0.5 * norm2 + np.sum(z)) / d + 0.5)


def _hgbat(z: NDArray[np.float64]) -> float:
    d = z.size
    norm2 = float(np.sum(z * z))
    s = float(np.sum(z))
    return float(abs(norm2 * norm2 - s * s) ** 0.5 + (0.5 * norm2 + s) / d + 0.5)


# ---- Hybrid F6..F8 ----------------------------------------------------


def _split(z: NDArray[np.float64], proportions: list[float]) -> list[NDArray[np.float64]]:
    d = z.size
    sizes = [max(1, int(round(p * d))) for p in proportions]
    # Guarantee that the sizes sum to d.
    diff = d - sum(sizes)
    sizes[-1] += diff
    if any(s < 1 for s in sizes):
        # Edge case: very low dim. Pad and clip.
        sizes = [1] * len(proportions)
        sizes[-1] = d - (len(proportions) - 1)
    out, k = [], 0
    for s in sizes:
        out.append(z[k : k + s])
        k += s
    return out


def _hybrid_1(z: NDArray[np.float64]) -> float:
    a, b, c = _split(z, [0.4, 0.4, 0.2])
    return _bent_cigar(a) + _hgbat(b) + _rastrigin(c)


def _hybrid_2(z: NDArray[np.float64]) -> float:
    a, b, c, d_, e, f = _split(z, [0.1, 0.2, 0.2, 0.2, 0.1, 0.2])
    return _hgbat(a) + _griewank(b) + _rosenbrock(c) + _ackley(d_) + _schwefel(e) + _rastrigin(f)


def _hybrid_3(z: NDArray[np.float64]) -> float:
    a, b, c, d_, e = _split(z, [0.3, 0.2, 0.2, 0.1, 0.2])
    return _griewank(a) + _ackley(b) + _rosenbrock(c) + _rastrigin(d_) + _bent_cigar(e)


# ---- Composite F9..F12 ------------------------------------------------


def _gaussian_weights(z: NDArray[np.float64], sigmas: list[float]) -> NDArray[np.float64]:
    """Standard CEC composite Gaussian weights."""
    norms = np.array([float(np.sum(z * z)) for _ in sigmas], dtype=np.float64)
    raw = np.exp(-norms / (2.0 * np.array(sigmas, dtype=np.float64) ** 2 * z.size))
    if float(raw.sum()) <= 1e-300:
        return np.asarray(np.ones_like(raw) / raw.size, dtype=np.float64)
    return np.asarray(raw / raw.sum(), dtype=np.float64)


def _compose(
    z: NDArray[np.float64],
    components: list[Callable[[NDArray[np.float64]], float]],
    sigmas: list[float],
    biases: list[float],
    lambdas: list[float],
) -> float:
    w = _gaussian_weights(z, sigmas)
    vals = np.array(
        [comp(z * lam) + bias for comp, lam, bias in zip(components, lambdas, biases, strict=True)]
    )
    return float(np.dot(w, vals))


def _composite_1(z: NDArray[np.float64]) -> float:
    return _compose(
        z,
        [_rosenbrock, _ellipsoid, _rastrigin, _bent_cigar, _griewank],
        [10.0, 20.0, 30.0, 40.0, 50.0],
        [0.0, 200.0, 300.0, 100.0, 400.0],
        [1.0, 1e-6, 1.0, 1e-6, 0.05],
    )


def _composite_2(z: NDArray[np.float64]) -> float:
    return _compose(
        z,
        [_schwefel, _rastrigin, _hgbat, _griewank],
        [10.0, 20.0, 30.0, 40.0],
        [0.0, 200.0, 300.0, 100.0],
        [1.0, 1.0, 1.0, 0.05],
    )


def _composite_3(z: NDArray[np.float64]) -> float:
    return _compose(
        z,
        [_rosenbrock, _ackley, _schwefel, _rastrigin, _ellipsoid],
        [10.0, 20.0, 30.0, 40.0, 50.0],
        [0.0, 200.0, 300.0, 400.0, 200.0],
        [1.0, 1.0, 1.0, 1.0, 1e-6],
    )


def _composite_4(z: NDArray[np.float64]) -> float:
    return _compose(
        z,
        [_hgbat, _rastrigin, _schwefel, _griewank, _bent_cigar, _ellipsoid],
        [10.0, 10.0, 20.0, 30.0, 40.0, 50.0],
        [0.0, 100.0, 200.0, 300.0, 400.0, 500.0],
        [1.0, 1.0, 1.0, 0.05, 1e-6, 1e-6],
    )


def _ellipsoid(z: NDArray[np.float64]) -> float:
    weights = 10.0 ** (6.0 * np.arange(z.size) / max(z.size - 1, 1))
    return float(np.sum(weights * z * z))


# ---- Legacy textbook problems (retained for auditability) -------------
#
# These reproduce the pre-2026-06-05 "shifts only, no rotations"
# behaviour. They are NOT used by ``get_problem`` any more, but are kept
# so that result files produced before the opfunu switch remain
# reproducible and the change is auditable.

_LEGACY_PROBLEMS: dict[
    str, tuple[Callable[[NDArray[np.float64]], float], tuple[float, float]]
] = {
    "F1_bent_cigar": (_bent_cigar, (-100.0, 100.0)),
    "F2_schwefel": (_schwefel, (-100.0, 100.0)),
    "F3_bi_rastrigin": (_bi_rastrigin, (-100.0, 100.0)),
    "F4_rosenbrock": (_rosenbrock, (-100.0, 100.0)),
    "F5_rastrigin": (_rastrigin, (-100.0, 100.0)),
    "F6_hybrid1": (_hybrid_1, (-100.0, 100.0)),
    "F7_hybrid2": (_hybrid_2, (-100.0, 100.0)),
    "F8_hybrid3": (_hybrid_3, (-100.0, 100.0)),
    "F9_composite1": (_composite_1, (-100.0, 100.0)),
    "F10_composite2": (_composite_2, (-100.0, 100.0)),
    "F11_composite3": (_composite_3, (-100.0, 100.0)),
    "F12_composite4": (_composite_4, (-100.0, 100.0)),
}


def get_legacy_problem(name: str, dim: int) -> Cec2022Problem:
    """Return a pre-opfunu textbook problem (shifts only, no rotation).

    Retained for reproducing result files generated before the
    2026-06-05 switch to official opfunu instances. New experiments
    should use :func:`get_problem`.

    Parameters
    ----------
    name : str
        One of the legacy keys (e.g. ``"F1_bent_cigar"``).
    dim : int
        Problem dimensionality.

    Returns
    -------
    Cec2022Problem
        A callable problem returning the raw shifted objective value.
    """
    if name not in _LEGACY_PROBLEMS:
        raise KeyError(f"unknown legacy CEC-2022 problem: {name!r}")
    base_fn, bound = _LEGACY_PROBLEMS[name]
    seed_int = abs(hash((name, dim))) % (2**32)
    rng = np.random.default_rng(seed_int)
    lo, hi = bound
    shift = rng.uniform(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo), size=dim)
    return Cec2022Problem(
        name=name, dim=dim, shift=shift, bound=bound, _legacy_base=base_fn
    )


# ---- Public API: official CEC-2022 via opfunu -------------------------

#: Official CEC-2022 dimensions (the suite ships data only for these).
SUPPORTED_DIMS: tuple[int, ...] = (2, 10, 20)

#: Stable problem keys -> (opfunu class name, human-readable identity).
#: Keys use the official function identity, not the old textbook names.
_OPFUNU_MAP: dict[str, tuple[str, str]] = {
    "F1_zakharov": ("F12022", "Shifted/Rotated Zakharov"),
    "F2_rosenbrock": ("F22022", "Shifted/Rotated Rosenbrock"),
    "F3_schaffer_f7": ("F32022", "Shifted/Rotated Expanded Schaffer F7"),
    "F4_noncont_rastrigin": ("F42022", "Shifted/Rotated Non-Continuous Rastrigin"),
    "F5_levy": ("F52022", "Shifted/Rotated Levy"),
    "F6_hybrid1": ("F62022", "Hybrid Function 1"),
    "F7_hybrid2": ("F72022", "Hybrid Function 2"),
    "F8_hybrid3": ("F82022", "Hybrid Function 3"),
    "F9_composition1": ("F92022", "Composition Function 1"),
    "F10_composition2": ("F102022", "Composition Function 2"),
    "F11_composition3": ("F112022", "Composition Function 3"),
    "F12_composition4": ("F122022", "Composition Function 4"),
}

ALL_NAMES: tuple[str, ...] = tuple(_OPFUNU_MAP.keys())


@dataclass(frozen=True)
class Cec2022Problem:
    """A CEC-2022 problem callable as ``problem(x) -> float``.

    For official (opfunu-backed) problems the call returns the error
    ``f(x) - f_bias`` so the global optimum has value ``0``. Legacy
    textbook problems instead use ``_legacy_base`` on shifted
    coordinates and return the raw value.

    Attributes
    ----------
    name : str
        Stable problem key (see :data:`ALL_NAMES`).
    dim : int
        Problem dimensionality.
    shift : numpy.ndarray
        The official shift vector (optimum location), length ``dim``.
    bound : tuple[float, float]
        Lower/upper search bound, identical per dimension.
    f_bias : float
        The official bias added to the optimum (0 for legacy problems).
    display_name : str
        Human-readable function identity for figures/tables.
    """

    name: str
    dim: int
    shift: NDArray[np.float64]
    bound: tuple[float, float] = (-100.0, 100.0)
    f_bias: float = 0.0
    display_name: str = ""
    _opfunu: Any = field(default=None, repr=False, compare=False)
    _legacy_base: Callable[[NDArray[np.float64]], float] | None = field(
        default=None, repr=False, compare=False
    )

    def __call__(self, x: NDArray[np.float64]) -> float:
        xx = np.asarray(x, dtype=np.float64)
        if self._opfunu is not None:
            return float(self._opfunu.evaluate(xx)) - self.f_bias
        if self._legacy_base is not None:
            return float(self._legacy_base(xx - self.shift))
        raise RuntimeError(f"problem {self.name!r} has no backend bound")


@cache
def _build_opfunu(class_name: str, dim: int) -> Any:
    """Instantiate (and cache) an opfunu CEC-2022 problem instance.

    opfunu instances carry the official shift/rotation/bias data and are
    relatively heavy to construct, so we cache one per (class, dim).
    """
    from opfunu.cec_based import cec2022 as _c22

    cls = getattr(_c22, class_name)
    return cls(ndim=dim)


def get_problem(name: str, dim: int) -> Cec2022Problem:
    """Return the official CEC-2022 problem by name and dimension.

    Uses the official ``opfunu`` instance (shift + rotation + bias). The
    returned callable reports the error ``f(x) - f_bias`` so the optimum
    is ``0``.

    Parameters
    ----------
    name : str
        One of :data:`ALL_NAMES` (e.g. ``"F5_levy"``).
    dim : int
        Problem dimensionality; must be in :data:`SUPPORTED_DIMS`.

    Returns
    -------
    Cec2022Problem
        A callable, frozen problem with official shift/bias metadata.

    Raises
    ------
    KeyError
        If ``name`` is not a recognised CEC-2022 problem key.
    ValueError
        If ``dim`` is not an official CEC-2022 dimension.
    """
    if name not in _OPFUNU_MAP:
        raise KeyError(f"unknown CEC-2022 problem: {name!r}")
    if dim not in SUPPORTED_DIMS:
        raise ValueError(
            f"CEC-2022 is only defined for dims {SUPPORTED_DIMS}; got {dim}. "
            "(Official competition data ships only for these dimensions.)"
        )
    class_name, display = _OPFUNU_MAP[name]
    inst = _build_opfunu(class_name, dim)
    shift = np.asarray(inst.f_shift, dtype=np.float64).ravel()[:dim]
    lo, hi = float(inst.lb[0]), float(inst.ub[0])
    return Cec2022Problem(
        name=name,
        dim=dim,
        shift=shift,
        bound=(lo, hi),
        f_bias=float(inst.f_bias),
        display_name=display,
        _opfunu=inst,
    )
