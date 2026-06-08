"""Lightweight save/load helpers for population state and tensors.

Use :func:`save_checkpoint` for any non-tensor optimization state
(populations, histories, RNG states). Tensor-heavy artefacts (model
weights, optimizer states) should be routed through :func:`save_torch`,
which delegates to :func:`torch.save`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib


def save_checkpoint(obj: Any, path: str | Path) -> None:
    """Persist ``obj`` to ``path`` via :mod:`joblib` (gzip-compressed).

    Parent directories are created if missing.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, target, compress=("gzip", 3))


def load_checkpoint(path: str | Path) -> Any:
    """Restore an object previously written by :func:`save_checkpoint`."""
    return joblib.load(Path(path))


def save_torch(obj: Any, path: str | Path) -> None:
    """Persist a tensor-bearing object (models, optimizer state) via ``torch.save``."""
    import torch

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, target)


def load_torch(path: str | Path, *, map_location: str | None = "cpu") -> Any:
    """Inverse of :func:`save_torch`. Defaults to CPU mapping for portability."""
    import torch

    return torch.load(Path(path), map_location=map_location, weights_only=False)
