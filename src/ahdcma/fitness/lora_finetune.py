"""LoRA fine-tuning fitness function used by every optimizer.

The :func:`lora_fitness` callable wraps a HuggingFace ViT or DistilBERT
backbone with PEFT LoRA adapters, trains for ``num_steps`` mixed-
precision steps on the configured dataset, evaluates on the validation
split, and returns ``-accuracy`` (so the optimizer minimizes).

Supports the seven task configs listed in CLAUDE.md §5 Phase 6:

* CIFAR-100, Flowers-102, Food-101, DTD — vision (ViT-B/16, DeiT-S);
* SST-2, MRPC, RTE — NLP (DistilBERT base).

Multi-fidelity: ``num_steps`` is a parameter. Use small values (50-100)
for screening, larger values (500+) for promotion-quality evaluations.

GPU memory hygiene: every call wraps the training/eval loop in a
``try/finally`` that deletes the model and clears the CUDA cache, per
§9 pitfall #1 in CLAUDE.md.

Caching: the **dataset** is loaded once per process (HuggingFace
``datasets`` already caches on disk); the **pretrained backbone** is
cached at module level so back-to-back fitness calls don't re-download.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader

from ahdcma.search_space.encoder import (
    DIM,
    TARGET_MODULE_OPTIONS,
    decode,
)

os.environ.setdefault("HF_DATASETS_CACHE", "outputs/cache/hf_datasets")
os.environ.setdefault("TRANSFORMERS_CACHE", "outputs/cache/hf_models")
os.environ.setdefault("HF_HOME", "outputs/cache/hf_home")
os.environ.setdefault("WANDB_MODE", "offline")


@dataclass
class TaskConfig:
    """Per-task settings consumed by :func:`lora_fitness`."""

    name: str
    backbone: str
    backbone_type: str  # "vit", "deit", "distilbert"
    dataset_name: str
    dataset_config: str | None
    text_field: str | None
    text_field2: str | None
    label_field: str
    num_classes: int
    image_size: int = 224
    train_split: str = "train"
    val_split: str = "validation"
    val_size: int = 1000
    train_size: int | None = None  # cap for fast experiments
    batch_size: int = 32
    target_module_map: dict[str, str] | None = None  # alias -> real module name


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=4)
def _load_backbone(backbone: str, backbone_type: str, num_classes: int) -> Any:
    """Load and cache a frozen backbone (CPU); caller moves it to GPU."""
    if backbone_type in {"vit", "deit"}:
        from transformers import AutoModelForImageClassification

        model = AutoModelForImageClassification.from_pretrained(
            backbone,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )
        return model
    if backbone_type == "distilbert":
        from transformers import AutoModelForSequenceClassification

        return AutoModelForSequenceClassification.from_pretrained(
            backbone,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )
    raise ValueError(f"unknown backbone_type {backbone_type!r}")


def _resolve_target_modules(
    decoded_modules: list[str],
    backbone_type: str,
    custom_map: Mapping[str, str] | None = None,
) -> list[str]:
    """Map encoder aliases (q,k,v,o,fc1,fc2) to backbone-specific names."""
    default_map: dict[str, dict[str, str]] = {
        "vit": {
            "q": "query",
            "k": "key",
            "v": "value",
            "o": "output.dense",
            "fc1": "intermediate.dense",
            "fc2": "output.dense",
        },
        "deit": {
            "q": "query",
            "k": "key",
            "v": "value",
            "o": "output.dense",
            "fc1": "intermediate.dense",
            "fc2": "output.dense",
        },
        "distilbert": {
            "q": "q_lin",
            "k": "k_lin",
            "v": "v_lin",
            "o": "out_lin",
            "fc1": "lin1",
            "fc2": "lin2",
        },
    }
    table = dict(default_map[backbone_type])
    if custom_map:
        table.update(custom_map)
    resolved = []
    for alias in decoded_modules:
        if alias not in TARGET_MODULE_OPTIONS:
            continue
        resolved.append(table[alias])
    # Deduplicate while preserving order
    return list(dict.fromkeys(resolved))


def _build_lora_model(
    backbone: Any,
    decoded: dict[str, Any],
    backbone_type: str,
    custom_module_map: Mapping[str, str] | None = None,
) -> Any:
    """Inject LoRA adapters according to the decoded config."""
    from peft import LoraConfig, get_peft_model

    target_modules = _resolve_target_modules(
        decoded["target_modules"], backbone_type, custom_module_map
    )
    if not target_modules:
        target_modules = _resolve_target_modules(["q", "v"], backbone_type, custom_module_map)
    lora_cfg = LoraConfig(
        r=int(decoded["r"]),
        lora_alpha=int(round(decoded["alpha"])),
        lora_dropout=float(decoded["dropout"]),
        target_modules=target_modules,
        bias="none",
        task_type="SEQ_CLS" if backbone_type == "distilbert" else None,
    )
    return get_peft_model(backbone, lora_cfg)


def _make_lr_scheduler(optimizer: torch.optim.Optimizer, schedule: str, num_steps: int) -> Any:
    from torch.optim.lr_scheduler import (
        ConstantLR,
        CosineAnnealingLR,
        LinearLR,
        PolynomialLR,
    )

    if schedule == "cosine":
        return CosineAnnealingLR(optimizer, T_max=max(num_steps, 1))
    if schedule == "linear":
        return LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=max(num_steps, 1))
    if schedule == "constant":
        return ConstantLR(optimizer, factor=1.0, total_iters=max(num_steps, 1))
    if schedule == "polynomial":
        return PolynomialLR(optimizer, total_iters=max(num_steps, 1), power=2.0)
    raise ValueError(f"unknown schedule {schedule!r}")


def _build_vision_loaders(
    task: TaskConfig,
    *,
    seed: int,
) -> tuple[DataLoader, DataLoader]:
    from datasets import load_dataset
    from torchvision import transforms

    ds = (
        load_dataset(task.dataset_name, task.dataset_config)
        if task.dataset_config
        else (load_dataset(task.dataset_name))
    )
    train_ds = ds[task.train_split]
    val_split = task.val_split if task.val_split in ds else "test"
    val_ds = ds[val_split]

    if task.train_size is not None and len(train_ds) > task.train_size:
        train_ds = train_ds.shuffle(seed=seed).select(range(task.train_size))
    if task.val_size is not None and len(val_ds) > task.val_size:
        val_ds = val_ds.shuffle(seed=seed).select(range(task.val_size))

    img_field_candidates = ("img", "image", "Image", "pixel_values")
    img_field = next((c for c in img_field_candidates if c in train_ds.column_names), None)
    if img_field is None:
        raise KeyError(
            f"no image column found in {task.dataset_name}; columns={train_ds.column_names}"
        )

    tfm = transforms.Compose(
        [
            transforms.Resize((task.image_size, task.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

    def _collate(rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        images = []
        for row in rows:
            img = row[img_field]
            if hasattr(img, "convert"):
                img = img.convert("RGB")
            images.append(tfm(img))
        x = torch.stack(images)
        y = torch.tensor([row[task.label_field] for row in rows], dtype=torch.long)
        return {"pixel_values": x, "labels": y}

    train_loader = DataLoader(
        train_ds, batch_size=task.batch_size, shuffle=True, collate_fn=_collate, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=task.batch_size, shuffle=False, collate_fn=_collate, num_workers=0
    )
    return train_loader, val_loader


def _build_nlp_loaders(
    task: TaskConfig,
    *,
    seed: int,
) -> tuple[DataLoader, DataLoader, Any]:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    ds = (
        load_dataset(task.dataset_name, task.dataset_config)
        if task.dataset_config
        else (load_dataset(task.dataset_name))
    )
    train_ds = ds[task.train_split]
    val_split = task.val_split if task.val_split in ds else "test"
    val_ds = ds[val_split]
    if task.train_size is not None and len(train_ds) > task.train_size:
        train_ds = train_ds.shuffle(seed=seed).select(range(task.train_size))
    if task.val_size is not None and len(val_ds) > task.val_size:
        val_ds = val_ds.shuffle(seed=seed).select(range(task.val_size))

    tokenizer = AutoTokenizer.from_pretrained(task.backbone)

    def _collate(rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if task.text_field2 is not None:
            inputs = tokenizer(
                [row[task.text_field] for row in rows],
                [row[task.text_field2] for row in rows],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
        else:
            inputs = tokenizer(
                [row[task.text_field] for row in rows],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
        inputs["labels"] = torch.tensor([row[task.label_field] for row in rows], dtype=torch.long)
        return inputs

    train_loader = DataLoader(
        train_ds, batch_size=task.batch_size, shuffle=True, collate_fn=_collate, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=task.batch_size, shuffle=False, collate_fn=_collate, num_workers=0
    )
    return train_loader, val_loader, tokenizer


def lora_fitness(
    x: NDArray[np.float64],
    task: TaskConfig,
    *,
    num_steps: int,
    seed: int,
) -> float:
    """Return ``-validation_accuracy`` after a short LoRA fine-tune.

    Parameters
    ----------
    x : NDArray[np.float64]
        Encoded LoRA hyperparameter vector of length 11. Decoded via
        :func:`ahdcma.search_space.encoder.decode`.
    task : TaskConfig
        Task settings (backbone, dataset, splits, batch size).
    num_steps : int
        Number of optimiser steps to run before evaluating. Use small
        values for fast screening, larger for high-fidelity evals.
    seed : int
        Seed for dataset subsampling and PyTorch RNG.
    """
    if x.shape != (DIM,):
        raise ValueError(f"x must be shape ({DIM},); got {x.shape}")
    decoded = decode(x)

    from ahdcma.utils.seed import set_global_seed

    set_global_seed(seed)
    device = _device()

    model: Any = None
    try:
        backbone = _load_backbone(task.backbone, task.backbone_type, task.num_classes)
        model = _build_lora_model(backbone, decoded, task.backbone_type, task.target_module_map)
        model.to(device)

        if task.backbone_type in {"vit", "deit"}:
            train_loader, val_loader = _build_vision_loaders(task, seed=seed)
        else:
            train_loader, val_loader, _tokenizer = _build_nlp_loaders(task, seed=seed)

        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=float(decoded["lr"]),
        )
        scheduler = _make_lr_scheduler(optimizer, decoded["schedule"], num_steps)
        scaler = (
            torch.amp.GradScaler("cuda")
            if device.type == "cuda" and torch.cuda.is_bf16_supported() is False
            else None
        )

        model.train()
        step = 0
        train_iter = iter(train_loader)
        while step < num_steps:
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda" and torch.cuda.is_bf16_supported():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(**batch)
                    loss = out.loss
                loss.backward()
                optimizer.step()
            elif scaler is not None:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    out = model(**batch)
                    loss = out.loss
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(**batch)
                loss = out.loss
                loss.backward()
                optimizer.step()
            scheduler.step()
            step += 1

        # Validation
        model.eval()
        n_correct = 0
        n_total = 0
        with torch.no_grad():
            for batch in val_loader:
                batch_d = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                logits = model(**batch_d).logits
                preds = logits.argmax(dim=-1)
                n_correct += int((preds == batch_d["labels"]).sum().item())
                n_total += int(batch_d["labels"].numel())
        accuracy = n_correct / max(n_total, 1)
        return float(-accuracy)
    finally:
        if model is not None:
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
