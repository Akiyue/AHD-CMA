"""Tests for ahdcma.utils.checkpoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ahdcma.utils.checkpoint import (
    load_checkpoint,
    load_torch,
    save_checkpoint,
    save_torch,
)


def test_save_load_roundtrip_dict(tmp_path: Path) -> None:
    payload = {"a": 1, "b": np.arange(10), "c": [1.0, 2.0, 3.0]}
    p = tmp_path / "nested" / "ckpt.pkl"
    save_checkpoint(payload, p)
    assert p.exists()
    restored = load_checkpoint(p)
    assert restored["a"] == 1
    np.testing.assert_array_equal(restored["b"], payload["b"])
    assert restored["c"] == payload["c"]


def test_save_load_torch_tensor(tmp_path: Path) -> None:
    t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    p = tmp_path / "tensors" / "t.pt"
    save_torch({"weights": t}, p)
    restored = load_torch(p)
    torch.testing.assert_close(restored["weights"], t)
