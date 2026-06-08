"""Shared pytest fixtures for the AHD-CMA test suite.

Provides reusable benchmark functions on the unit cube ``[0, 1]^d``:

- :func:`sphere_05`  — sphere shifted to optimum at ``x = 0.5``;
- :func:`rastrigin_05` — Rastrigin shifted to optimum at ``x = 0.5``;

both assume the input lives in ``[0, 1]`` and rescale internally to a
symmetric box around 0 where the canonical formulas apply. Optima are
at ``x = 0.5`` with ``f = 0``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def sphere_05(x: NDArray[np.float64]) -> float:
    """Shifted sphere on ``[0, 1]^d``; minimum 0 at ``x = 0.5``."""
    z = np.asarray(x, dtype=np.float64) - 0.5
    return float(np.sum(z * z))


def rastrigin_05(x: NDArray[np.float64]) -> float:
    """Shifted Rastrigin on ``[0, 1]^d``; minimum 0 at ``x = 0.5``.

    We rescale the input from ``[0, 1]`` to ``[-5.12, 5.12]`` (the
    canonical Rastrigin domain) before applying the standard formula.
    """
    z = (np.asarray(x, dtype=np.float64) - 0.5) * 10.24
    return float(10.0 * z.size + np.sum(z * z - 10.0 * np.cos(2.0 * np.pi * z)))
