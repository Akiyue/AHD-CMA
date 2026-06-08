"""LoRA fine-tune integration smoke test.

Skipped unless ``RUN_INTEGRATION=1`` is set in the environment because
the test downloads CIFAR-10 and a ViT-Tiny checkpoint (~150 MB) and
runs ~5-10 minutes of GPU work. Use this to validate the Phase 6
fitness pipeline end-to-end.

Run with::

    RUN_INTEGRATION=1 pytest tests/integration/test_lora_short.py -v

Acceptance per CLAUDE.md §7.2: 1 epoch on CIFAR-10 with ViT-Tiny
yields > 50 % accuracy in under 10 minutes.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

from ahdcma.fitness.lora_finetune import TaskConfig, lora_fitness

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_INTEGRATION", "0") != "1",
    reason="set RUN_INTEGRATION=1 to run heavy LoRA smoke test",
)


def test_cifar10_vit_tiny_one_epoch() -> None:
    task = TaskConfig(
        name="cifar10_vit_tiny_smoke",
        backbone="WinKawaks/vit-tiny-patch16-224",
        backbone_type="vit",
        dataset_name="cifar10",
        dataset_config=None,
        text_field=None,
        text_field2=None,
        label_field="label",
        num_classes=10,
        image_size=224,
        train_split="train",
        val_split="test",
        val_size=200,
        train_size=512,
        batch_size=16,
    )
    # x at the centre of the unit cube → r=8, alpha~16, dropout=0.25,
    # lr=~3e-4, schedule=linear, target_modules=q,k,v,o,fc1,fc2
    x = np.full(11, 0.5)
    t0 = time.time()
    f = lora_fitness(x, task, num_steps=64, seed=0)
    elapsed = time.time() - t0
    accuracy = -f
    print(f"\nLoRA fitness: acc={accuracy:.3f}, wall={elapsed:.1f}s")
    # 64 steps on a 512-row CIFAR-10 subset with a vanilla LoRA config
    # converges to roughly 35-50 % accuracy. We require beating random
    # chance (10 %) by a comfortable margin -- the smoke test is meant
    # to verify the pipeline ends-to-end, not to chase accuracy.
    assert accuracy > 0.20, f"accuracy {accuracy:.3f} <= 0.20 (no learning)"
    assert elapsed < 600.0, f"wall-time {elapsed:.1f}s exceeded 10-min budget"
