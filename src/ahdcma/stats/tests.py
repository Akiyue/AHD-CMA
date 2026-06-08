"""Statistical tests used in the paper's results section.

Three helpers, all operating on dictionaries mapping algorithm name to
1-D arrays of per-seed final fitness:

* :func:`wilcoxon_pairwise` — Wilcoxon signed-rank test of every
  algorithm against a chosen baseline; returns a DataFrame with
  ``algo, statistic, p_value, win, tie, loss``.
* :func:`friedman_test` — Friedman omnibus test across all algorithms.
* :func:`cliffs_delta` — non-parametric effect size (independent samples).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats


def wilcoxon_pairwise(
    results: dict[str, NDArray[np.float64]],
    baseline_name: str,
    *,
    alternative: str = "two-sided",
) -> pd.DataFrame:
    """Wilcoxon signed-rank test of every algorithm vs ``baseline_name``.

    Parameters
    ----------
    results : dict[str, NDArray[np.float64]]
        ``algo_name -> per_seed_fitness`` (all arrays must share length).
    baseline_name : str
        Key in ``results`` to compare every other algorithm against.
    alternative : str
        Passed to ``scipy.stats.wilcoxon`` (``"two-sided"``, ``"less"``,
        ``"greater"``).

    Returns
    -------
    pandas.DataFrame
        Rows per non-baseline algorithm. ``win`` counts seeds where
        ``algo`` had strictly *lower* fitness (better) than baseline.
    """
    if baseline_name not in results:
        raise KeyError(f"baseline {baseline_name!r} not in results")
    base = np.asarray(results[baseline_name], dtype=np.float64)
    rows = []
    for name, arr in results.items():
        if name == baseline_name:
            continue
        a = np.asarray(arr, dtype=np.float64)
        if a.shape != base.shape:
            raise ValueError(f"length mismatch for {name!r}: {a.shape} vs {base.shape}")
        diff = a - base
        if np.allclose(diff, 0.0):
            stat, p = 0.0, 1.0
        else:
            res = stats.wilcoxon(a, base, alternative=alternative, zero_method="wilcox")
            stat, p = float(res.statistic), float(res.pvalue)
        win = int(np.sum(a < base))
        tie = int(np.sum(a == base))
        loss = int(np.sum(a > base))
        rows.append(
            {
                "algo": name,
                "statistic": stat,
                "p_value": p,
                "win": win,
                "tie": tie,
                "loss": loss,
            }
        )
    return pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)


def friedman_test(results: dict[str, NDArray[np.float64]]) -> tuple[float, float]:
    """Friedman omnibus across all algorithms.

    Returns ``(statistic, p_value)``. Each algorithm contributes a
    column (length ``n_seeds``) of fitness values; ranks are computed
    per row (seed) and summed across rows.
    """
    arrays = [np.asarray(v, dtype=np.float64) for v in results.values()]
    if len({a.shape for a in arrays}) != 1:
        raise ValueError("all algorithms must have the same number of seeds")
    res = stats.friedmanchisquare(*arrays)
    return float(res.statistic), float(res.pvalue)


def cliffs_delta(
    sample1: Sequence[float] | NDArray[np.float64],
    sample2: Sequence[float] | NDArray[np.float64],
) -> float:
    """Cliff's delta effect size in ``[-1, 1]``.

    Positive means ``sample1`` tends to be greater than ``sample2``.
    """
    a = np.asarray(sample1, dtype=np.float64)
    b = np.asarray(sample2, dtype=np.float64)
    n_greater = int(np.sum(a[:, None] > b[None, :]))
    n_less = int(np.sum(a[:, None] < b[None, :]))
    total = a.size * b.size
    if total == 0:
        return 0.0
    return float((n_greater - n_less) / total)
