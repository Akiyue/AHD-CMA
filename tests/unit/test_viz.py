"""Smoke tests for the viz module — assert that figures and tables write."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

from ahdcma.viz.ablation import plot_ablation_bars, plot_pairwise_pvalue_heatmap
from ahdcma.viz.convergence import plot_convergence
from ahdcma.viz.tables import mean_std_table, wilcoxon_pvalue_table


def test_plot_convergence_writes_files(tmp_path: Path) -> None:
    histories = {
        "alpha": [list(np.linspace(10, 1, 30)) for _ in range(5)],
        "beta": [list(np.linspace(8, 0.5, 30) + np.random.uniform(0, 0.1, 30)) for _ in range(5)],
    }
    save = tmp_path / "fig"
    plot_convergence(histories, save)
    assert (tmp_path / "fig.pdf").exists()
    assert (tmp_path / "fig.png").exists()


def test_plot_ablation_bars_writes_files(tmp_path: Path) -> None:
    res = {
        "no_chaotic": np.random.normal(loc=2.0, size=30),
        "no_adaptive": np.random.normal(loc=1.7, size=30),
        "full": np.random.normal(loc=0.8, size=30),
    }
    save = tmp_path / "abl"
    plot_ablation_bars(res, save, control_name="full")
    assert (tmp_path / "abl.pdf").exists()


def test_pairwise_heatmap(tmp_path: Path) -> None:
    df = pd.DataFrame(
        np.random.uniform(size=(4, 3)),
        index=[f"F{i}" for i in range(4)],
        columns=["alpha", "beta", "gamma"],
    )
    save = tmp_path / "heat"
    plot_pairwise_pvalue_heatmap(df, save)
    assert (tmp_path / "heat.pdf").exists()


def test_mean_std_table(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "a": [(1.0, 0.1), (2.0, 0.2)],
            "b": [(0.5, 0.05), (1.8, 0.18)],
        },
        index=["F1", "F2"],
    )
    out_file = tmp_path / "mean_std.tex"
    text = mean_std_table(df, out_file)
    assert out_file.exists()
    assert "\\begin{table}" in text
    assert "\\textbf" in text  # at least one bolded best


def test_wilcoxon_pvalue_table(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "doa": [0.0001, 0.04, 0.5],
            "cmaes": [0.005, 0.06, 0.001],
        },
        index=["F1", "F5", "F9"],
    )
    out_file = tmp_path / "wilcoxon.tex"
    text = wilcoxon_pvalue_table(df, out_file)
    assert out_file.exists()
    assert "\\dagger" in text or "\\ddagger" in text
