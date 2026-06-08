"""Convergence plots: median + 25-75 percentile band per algorithm.

The paper's Figure 1 shows convergence on representative benchmark
functions or LoRA tasks. Each algorithm's per-seed best-fitness curve
is reduced to a median line plus a shaded 25-75th percentile band.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray


def _stack_to_matrix(
    curves: Sequence[Sequence[float] | NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Pad ragged per-seed curves to a uniform length by repeating the last value."""
    if not curves:
        return np.empty((0, 0), dtype=np.float64)
    max_len = max(len(c) for c in curves)
    out = np.full((len(curves), max_len), np.nan, dtype=np.float64)
    for i, c in enumerate(curves):
        arr = np.asarray(c, dtype=np.float64)
        out[i, : arr.size] = arr
        if arr.size < max_len:
            out[i, arr.size :] = arr[-1] if arr.size > 0 else np.nan
    return out


def plot_convergence(
    histories: Mapping[str, Sequence[Sequence[float]]],
    save_path: str | Path,
    *,
    title: str = "Convergence",
    xlabel: str = "Generation",
    ylabel: str = "Best fitness",
    log_y: bool = False,
    figsize: tuple[float, float] = (6.5, 4.5),
    dpi: int = 300,
) -> None:
    """Save a convergence figure to ``save_path``.

    Parameters
    ----------
    histories : Mapping[str, Sequence[Sequence[float]]]
        ``algo_name -> list of per-seed best-fitness curves``.
    save_path : str or Path
        Output file. Both ``.pdf`` and ``.png`` siblings are written.
    title, xlabel, ylabel : str
        Axis decorations.
    log_y : bool
        Use a log scale on the y axis (useful for cigar-style problems).
    figsize, dpi : matplotlib options.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=figsize)
    cmap = plt.get_cmap("tab10")
    for i, (name, curves) in enumerate(histories.items()):
        mat = _stack_to_matrix(curves)
        if mat.size == 0:
            continue
        x = np.arange(mat.shape[1])
        med = np.nanmedian(mat, axis=0)
        q25 = np.nanpercentile(mat, 25, axis=0)
        q75 = np.nanpercentile(mat, 75, axis=0)
        color = cmap(i % 10)
        ax.plot(x, med, label=name, color=color, linewidth=2)
        ax.fill_between(x, q25, q75, color=color, alpha=0.18)
    if log_y:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    pdf_path = save_path.with_suffix(".pdf")
    png_path = save_path.with_suffix(".png")
    fig.savefig(pdf_path, dpi=dpi)
    fig.savefig(png_path, dpi=dpi)
    plt.close(fig)
