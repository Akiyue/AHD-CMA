"""Ablation bar plots and pairwise heatmaps for the paper.

Two helpers:

* :func:`plot_ablation_bars` — bar chart of mean ± std for each
  variant, with the full AHD-CMA highlighted.
* :func:`plot_pairwise_pvalue_heatmap` — Wilcoxon p-value heatmap for
  Figure 4.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray


def plot_ablation_bars(
    ablation_results: Mapping[str, Sequence[float]],
    save_path: str | Path,
    *,
    control_name: str = "full",
    title: str = "Ablation",
    ylabel: str = "Final fitness",
    figsize: tuple[float, float] = (7.0, 4.5),
    dpi: int = 300,
) -> None:
    """Save a bar chart with error bars; ``control_name`` is highlighted."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    names = list(ablation_results.keys())
    means = np.array([float(np.mean(v)) for v in ablation_results.values()])
    stds = np.array([float(np.std(v)) for v in ablation_results.values()])

    fig, ax = plt.subplots(figsize=figsize)
    colors = ["tab:orange" if n == control_name else "tab:blue" for n in names]
    ax.bar(range(len(names)), means, yerr=stds, color=colors, capsize=4)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path.with_suffix(".pdf"), dpi=dpi)
    fig.savefig(save_path.with_suffix(".png"), dpi=dpi)
    plt.close(fig)


def plot_pairwise_pvalue_heatmap(
    p_table: pd.DataFrame,
    save_path: str | Path,
    *,
    title: str = "Pairwise Wilcoxon p-values",
    figsize: tuple[float, float] = (6.5, 5.5),
    dpi: int = 300,
    annotate: bool = True,
    sig_threshold: float = 0.05,
) -> None:
    """Save a heatmap of pairwise p-values; ``p_table`` square, names on both axes."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    mat: NDArray[np.float64] = p_table.to_numpy(dtype=np.float64)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(np.log10(np.clip(mat, 1e-12, 1.0)), cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(p_table.columns)))
    ax.set_yticks(range(len(p_table.index)))
    ax.set_xticklabels(p_table.columns, rotation=45, ha="right")
    ax.set_yticklabels(p_table.index)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="log10 p-value")
    if annotate:
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                if not np.isfinite(v):
                    continue
                txt = f"{v:.3f}" if v >= sig_threshold else f"{v:.1e}*"
                ax.text(j, i, txt, ha="center", va="center", color="white", fontsize=7)
    fig.tight_layout()
    fig.savefig(save_path.with_suffix(".pdf"), dpi=dpi)
    fig.savefig(save_path.with_suffix(".png"), dpi=dpi)
    plt.close(fig)
