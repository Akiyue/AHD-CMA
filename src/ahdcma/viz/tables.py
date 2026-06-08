"""Publication-grade LaTeX tables (booktabs).

Two builders:

* :func:`mean_std_table` — Table 1: mean ± std per (algorithm, function)
  with the row best bolded.
* :func:`wilcoxon_pvalue_table` — Table 2: pairwise p-values with daggers
  marking ``p < 0.05`` and ``p < 0.01``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _bold_min(row: pd.Series) -> pd.Series:
    """Return a row of LaTeX strings with the numerical minimum bolded."""
    numeric = row.copy()
    nan_mask = numeric.isna()
    if nan_mask.all():
        return pd.Series(["--"] * len(row), index=row.index)
    best_val = numeric[~nan_mask].min()
    out = []
    for v in row:
        if pd.isna(v):
            out.append("--")
        elif v == best_val:
            out.append(f"\\textbf{{{v:.3g}}}")
        else:
            out.append(f"{v:.3g}")
    return pd.Series(out, index=row.index)


def mean_std_table(
    df: pd.DataFrame,
    save_path: str | Path,
    *,
    caption: str = "Mean $\\pm$ std final fitness across seeds.",
    label: str = "tab:cec2022_mean_std",
) -> str:
    """Save a LaTeX booktabs table of mean ± std fitness.

    ``df`` rows = function names, columns = algorithm names, cell
    values = (mean, std) tuples or pre-formatted floats. Strings of
    the form ``"mean ± std"`` are also accepted.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if df.empty:
        save_path.write_text("% empty table\n")
        return ""

    # Build the parallel mean and ± std DataFrames so we can bold per row
    means = df.applymap(lambda c: c[0] if isinstance(c, tuple) else float(c))
    stds = df.applymap(lambda c: c[1] if isinstance(c, tuple) else 0.0)
    bolded = means.apply(_bold_min, axis=1)

    rendered = bolded.copy()
    for r in df.index:
        for c in df.columns:
            mean_str = bolded.at[r, c]
            std_val = stds.at[r, c]
            if mean_str != "--":
                rendered.at[r, c] = f"{mean_str} $\\pm$ {std_val:.2g}"

    body = rendered.to_latex(
        escape=False,
        column_format="l" + "c" * len(df.columns),
        bold_rows=False,
    )
    # Wrap in table* / booktabs decorations.
    out = (
        "\\begin{table}\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\centering\n"
        f"{body}\n"
        "\\end{table}\n"
    )
    save_path.write_text(out)
    return out


def wilcoxon_pvalue_table(
    p_df: pd.DataFrame,
    save_path: str | Path,
    *,
    caption: str = "Wilcoxon signed-rank p-values for AHD-CMA vs each baseline.",
    label: str = "tab:wilcoxon",
    threshold_dagger: float = 0.05,
    threshold_double_dagger: float = 0.01,
) -> str:
    """Render a p-value table; '$\\dagger$' and '$\\ddagger$' mark significance."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    def _mark(p: float) -> str:
        if not np.isfinite(p):
            return "--"
        if p < threshold_double_dagger:
            return f"{p:.1e} $\\ddagger$"
        if p < threshold_dagger:
            return f"{p:.1e} $\\dagger$"
        return f"{p:.3f}"

    rendered = p_df.applymap(_mark)
    body = rendered.to_latex(
        escape=False,
        column_format="l" + "c" * len(p_df.columns),
    )
    out = (
        "\\begin{table}\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\centering\n"
        f"{body}\n"
        "\\end{table}\n"
    )
    save_path.write_text(out)
    return out
