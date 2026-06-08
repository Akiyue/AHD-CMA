"""Chaotic Tent-map initialization.

The Tent map is a piecewise-linear chaotic map on ``[0, 1]``::

    T(z) = z / mu              if z < mu
           (1 - z) / (1 - mu)   otherwise

For ``mu = 0.5`` the orbit is uniformly ergodic on ``[0, 1]`` and avoids
the period-2 trap of the logistic map. We iterate the map per dimension
to produce ``n`` quasi-uniform samples that lattice-cover the unit cube
better than IID uniform draws — useful for population initialization in
the AHD-CMA explore phase.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def tent_map_init(
    n: int,
    d: int,
    *,
    iterations: int = 100,
    seed: int,
    mu: float = 0.499,
) -> NDArray[np.float64]:
    """Return ``n`` chaotic Tent-map samples in ``[0, 1]^d``.

    Parameters
    ----------
    n : int
        Number of samples (rows). Must be positive.
    d : int
        Dimensionality (columns). Must be positive.
    iterations : int
        Burn-in iterations of the Tent map per dimension before recording.
        ~100 gives uncorrelated, well-mixed samples.
    seed : int
        Seed for the initial draw of the chaotic state ``z_0`` per dim.
    mu : float
        Tent-map parameter in ``(0, 1)``. We use ``0.499`` rather than the
        symmetric ``0.5`` because exact ``0.5`` collapses to a fixed point
        for any ``z_0`` representable as a finite binary fraction.

    Returns
    -------
    NDArray[np.float64]
        Array of shape ``(n, d)`` with all values in ``[0, 1]``.

    Notes
    -----
    Each dimension uses an independent chaotic orbit starting from a
    seed-derived ``z_0`` strictly inside ``(0, 1)``. The orbit is iterated
    ``iterations + n`` times; the final ``n`` states are returned.
    """
    if n <= 0 or d <= 0:
        raise ValueError(f"n and d must be positive, got n={n}, d={d}")
    if not 0.0 < mu < 1.0:
        raise ValueError(f"mu must be in (0, 1), got {mu}")

    rng = np.random.default_rng(seed)
    samples = np.empty((n, d), dtype=np.float64)
    z = rng.uniform(low=1e-3, high=1.0 - 1e-3, size=d)
    for _ in range(iterations):
        z = np.where(z < mu, z / mu, (1.0 - z) / (1.0 - mu))

    for i in range(n):
        z = np.where(z < mu, z / mu, (1.0 - z) / (1.0 - mu))
        samples[i] = z

    return np.clip(samples, 0.0, 1.0)
