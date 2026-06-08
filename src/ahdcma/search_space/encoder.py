"""Mixed-type LoRA hyperparameter encoding (d = 11).

Implements the encoding spelled out in Appendix §14 of
``Research_Proposal_AHD-CMA_LoRA_ViT.md``::

    x_1: rank r           [0,1] -> {1, 2, 4, 8, 16, 32, 64}                discrete
    x_2: alpha            [0,1] -> [1, 256]                                continuous (log)
    x_3: dropout          [0,1] -> [0.0, 0.5]                              continuous
    x_4: lr               [0,1] -> [1e-5, 1e-2]                            continuous (log)
    x_5: lr_schedule      [0,1] -> {cosine, linear, constant, polynomial}  categorical
    x_6..x_11: target_modules                                              binary (Q,K,V,O,FC1,FC2)

Constraint: at least one target module must be active. If the binary mask
yields the empty set we fall back to ``["q", "v"]``.

Encoding/decoding are designed so that ``encode(decode(x))`` is the
canonical representative of ``x`` (the encoded value lands at the centre
of the bin its decoded category occupies). Numeric round-trips on the
continuous coordinates are exact up to floating-point noise.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

R_OPTIONS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
SCHEDULE_OPTIONS: tuple[str, ...] = ("cosine", "linear", "constant", "polynomial")
TARGET_MODULE_OPTIONS: tuple[str, ...] = ("q", "k", "v", "o", "fc1", "fc2")

ALPHA_LO, ALPHA_HI = 1.0, 256.0
DROPOUT_LO, DROPOUT_HI = 0.0, 0.5
LR_LO, LR_HI = 1e-5, 1e-2

DIM = 11
DIM_NAMES: tuple[str, ...] = (
    "rank",
    "alpha",
    "dropout",
    "lr",
    "lr_schedule",
    "tgt_q",
    "tgt_k",
    "tgt_v",
    "tgt_o",
    "tgt_fc1",
    "tgt_fc2",
)


def _decode_categorical(value: float, n: int) -> int:
    """Map ``value in [0, 1]`` to an index in ``range(n)`` via centred rounding."""
    idx = int(np.floor(value * (n - 1) + 0.5))
    return int(np.clip(idx, 0, n - 1))


def _encode_categorical(idx: int, n: int) -> float:
    """Inverse of :func:`_decode_categorical` (centre of the bin)."""
    if n == 1:
        return 0.5
    return float(idx) / float(n - 1)


def _decode_log(value: float, lo: float, hi: float) -> float:
    log_lo, log_hi = np.log10(lo), np.log10(hi)
    return float(10.0 ** (log_lo + value * (log_hi - log_lo)))


def _encode_log(decoded: float, lo: float, hi: float) -> float:
    log_lo, log_hi = np.log10(lo), np.log10(hi)
    return float((np.log10(decoded) - log_lo) / (log_hi - log_lo))


def decode(x: NDArray[np.float64]) -> dict[str, Any]:
    """Decode a normalized vector ``x in [0, 1]^11`` into a LoRA config dict.

    Parameters
    ----------
    x : NDArray[np.float64]
        Vector of shape ``(11,)``. Values outside ``[0, 1]`` are clipped.

    Returns
    -------
    dict
        Keys: ``r`` (int), ``alpha`` (float), ``dropout`` (float), ``lr`` (float),
        ``schedule`` (str), ``target_modules`` (list[str]).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (DIM,):
        raise ValueError(f"expected shape ({DIM},), got {x.shape}")
    x = np.clip(x, 0.0, 1.0)

    r_idx = _decode_categorical(float(x[0]), len(R_OPTIONS))
    sched_idx = _decode_categorical(float(x[4]), len(SCHEDULE_OPTIONS))
    target_modules = [
        TARGET_MODULE_OPTIONS[i] for i in range(len(TARGET_MODULE_OPTIONS)) if x[5 + i] > 0.5
    ]
    if not target_modules:
        target_modules = ["q", "v"]

    return {
        "r": int(R_OPTIONS[r_idx]),
        "alpha": _decode_log(float(x[1]), ALPHA_LO, ALPHA_HI),
        "dropout": float(DROPOUT_LO + x[2] * (DROPOUT_HI - DROPOUT_LO)),
        "lr": _decode_log(float(x[3]), LR_LO, LR_HI),
        "schedule": SCHEDULE_OPTIONS[sched_idx],
        "target_modules": target_modules,
    }


def encode(config: Mapping[str, Any]) -> NDArray[np.float64]:
    """Encode a LoRA config dict into the 11-dim unit cube.

    The inverse of :func:`decode` for valid configs. Discrete and
    categorical coordinates are mapped to the centre of their bin so that
    ``decode(encode(c)) == c`` for every valid ``c``.
    """
    r = int(config["r"])
    if r not in R_OPTIONS:
        raise ValueError(f"r={r} is not in {R_OPTIONS}")
    schedule = str(config["schedule"])
    if schedule not in SCHEDULE_OPTIONS:
        raise ValueError(f"schedule={schedule!r} is not in {SCHEDULE_OPTIONS}")

    alpha = float(config["alpha"])
    if not (ALPHA_LO <= alpha <= ALPHA_HI):
        raise ValueError(f"alpha={alpha} out of [{ALPHA_LO}, {ALPHA_HI}]")
    dropout = float(config["dropout"])
    if not (DROPOUT_LO <= dropout <= DROPOUT_HI):
        raise ValueError(f"dropout={dropout} out of [{DROPOUT_LO}, {DROPOUT_HI}]")
    lr = float(config["lr"])
    if not (LR_LO <= lr <= LR_HI):
        raise ValueError(f"lr={lr} out of [{LR_LO}, {LR_HI}]")

    target_modules = list(config["target_modules"])
    unknown = set(target_modules) - set(TARGET_MODULE_OPTIONS)
    if unknown:
        raise ValueError(f"unknown target modules: {sorted(unknown)}")
    if not target_modules:
        raise ValueError("target_modules must be non-empty")

    x = np.empty(DIM, dtype=np.float64)
    x[0] = _encode_categorical(R_OPTIONS.index(r), len(R_OPTIONS))
    x[1] = _encode_log(alpha, ALPHA_LO, ALPHA_HI)
    x[2] = (dropout - DROPOUT_LO) / (DROPOUT_HI - DROPOUT_LO)
    x[3] = _encode_log(lr, LR_LO, LR_HI)
    x[4] = _encode_categorical(SCHEDULE_OPTIONS.index(schedule), len(SCHEDULE_OPTIONS))
    for i, module in enumerate(TARGET_MODULE_OPTIONS):
        x[5 + i] = 1.0 if module in target_modules else 0.0
    return x
