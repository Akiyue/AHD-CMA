"""Online fitness-landscape ruggedness via random-walk autocorrelation.

Implementation of Weinberger (1990) random-walk landscape analysis. We
sample a length-``L`` random walk in the search space, evaluate the
fitness at every step, and compute the lag-1 autocorrelation ``r(1)`` of
the resulting fitness sequence. ``r(1)`` close to 1 → smooth landscape
(neighbouring evaluations are highly correlated, exploitation is
profitable). ``r(1)`` close to 0 → rugged (a perturbation barely
predicts the next fitness, exploration is needed).

Returned ruggedness is ``1 - r(1)`` clipped to ``[0, 1]`` so larger
values mean *more* rugged — convenient as a controller input.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

FitnessFn = Callable[[NDArray[np.float64]], float]


def random_walk_autocorrelation(
    fitness_fn: FitnessFn,
    x_start: NDArray[np.float64],
    *,
    walk_length: int = 10,
    step_size: float = 0.05,
    seed: int = 0,
    bounds: tuple[float, float] = (0.0, 1.0),
) -> float:
    """Lag-1 autocorrelation of a Gaussian random walk's fitness trace.

    Parameters
    ----------
    fitness_fn : FitnessFn
        ``f(x) -> float`` (the same callable used by the optimizer).
    x_start : NDArray[np.float64]
        Walk origin, shape ``(d,)``.
    walk_length : int
        Number of steps. Need ``>= 3`` to produce a meaningful r(1).
    step_size : float
        Standard deviation of the per-step Gaussian perturbation,
        applied per dimension.
    seed : int
        RNG seed for the walk.
    bounds : tuple[float, float]
        Reflective bounds applied at every step.

    Returns
    -------
    float
        ``r(1)`` in ``[-1, 1]``. Returns ``0.0`` if the walk's fitness
        sequence has zero variance.
    """
    if walk_length < 3:
        raise ValueError(f"walk_length must be >= 3, got {walk_length}")
    rng = np.random.default_rng(seed)
    lo, hi = bounds
    x = np.clip(np.asarray(x_start, dtype=np.float64), lo, hi).copy()

    fitness = np.empty(walk_length + 1, dtype=np.float64)
    fitness[0] = float(fitness_fn(x))
    for i in range(1, walk_length + 1):
        step = rng.normal(0.0, step_size, size=x.shape)
        x = np.clip(x + step, lo, hi)
        fitness[i] = float(fitness_fn(x))

    var = float(np.var(fitness))
    if var <= 1e-15:
        return 0.0
    mean = float(np.mean(fitness))
    a = fitness[:-1] - mean
    b = fitness[1:] - mean
    return float(np.mean(a * b) / var)


def ruggedness(
    fitness_fn: FitnessFn,
    x_start: NDArray[np.float64],
    *,
    walk_length: int = 10,
    step_size: float = 0.05,
    seed: int = 0,
    bounds: tuple[float, float] = (0.0, 1.0),
) -> float:
    """Convenience wrapper returning ``clip(1 - r(1), 0, 1)``.

    A smooth quadratic basin returns ~0; a Rastrigin-like surface
    returns close to 1. Useful as a direct controller signal.
    """
    r1 = random_walk_autocorrelation(
        fitness_fn,
        x_start,
        walk_length=walk_length,
        step_size=step_size,
        seed=seed,
        bounds=bounds,
    )
    return float(np.clip(1.0 - r1, 0.0, 1.0))
