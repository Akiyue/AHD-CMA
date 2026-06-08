"""Global seed setting for full reproducibility.

The :func:`set_global_seed` helper is the single entry point used by every
script in the project. It seeds Python's ``random``, NumPy, PyTorch (CPU and
all CUDA devices) and pins cuDNN to deterministic mode.
"""

from __future__ import annotations

import os
import random


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for fully deterministic runs.

    Parameters
    ----------
    seed : int
        Non-negative integer seed. The same value will be applied to
        ``random``, ``numpy.random``, ``torch.manual_seed``,
        ``torch.cuda.manual_seed_all`` and ``PYTHONHASHSEED``.

    Notes
    -----
    Also pins ``torch.backends.cudnn.deterministic = True`` and
    ``torch.backends.cudnn.benchmark = False``. Some CUDA kernels remain
    non-deterministic; setting ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` before
    process start closes that gap when strict determinism is required.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    import numpy as np

    np.random.seed(seed)

    try:
        import torch
    except ImportError:  # torch is required at runtime, but guard for tooling
        return

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
