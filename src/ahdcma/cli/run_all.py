"""LoRA-tuning multi-algo / multi-task / multi-seed orchestrator.

Usage::

    python -m ahdcma.cli.run_all \\
        --algos ahdcma optuna doa \\
        --tasks cifar100_vit sst2_distilbert \\
        --seeds 0 1 2 3 4 \\
        --pop 8 --gens 10 --num-steps 50 \\
        --output outputs/runs/lora/round1

Per CLAUDE.md §5 Phase 8, the realistic Round 1 budget is 3 algos x 3
tasks x 5 seeds = 45 runs. Resume-safe: re-running skips combinations
where ``result.json`` already exists.
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import product
from pathlib import Path

from tqdm import tqdm

from ahdcma.cli.run_benchmark import ALGO_REGISTRY
from ahdcma.cli.run_task import run_lora_task


def main() -> None:
    p = argparse.ArgumentParser(description="LoRA orchestrator")
    p.add_argument("--algos", nargs="+", required=True, choices=sorted(ALGO_REGISTRY))
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--pop", type=int, default=8)
    p.add_argument("--gens", type=int, default=10)
    p.add_argument("--num-steps", type=int, default=100)
    p.add_argument("--output", default="outputs/runs/lora")
    args = p.parse_args()

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    combos = list(product(args.algos, args.tasks, args.seeds))
    total = len(combos)
    print(f"LoRA sweep: {total} runs")
    n_done = 0
    n_skipped = 0
    t0 = time.time()
    for algo, task, seed in tqdm(combos, desc="lora"):
        existing = list(out_root.glob(f"{algo}_{task}_seed{seed}_*/result.json"))
        if existing:
            n_skipped += 1
            continue
        try:
            summary = run_lora_task(
                algo,
                task,
                seed,
                pop=args.pop,
                gens=args.gens,
                num_steps=args.num_steps,
                output_dir=out_root,
            )
            n_done += 1
            tqdm.write(
                f"{summary['run_id']}: acc={summary['best_accuracy']:.3f} "
                f"({summary['wall_time']:.1f}s)"
            )
        except Exception as exc:
            tqdm.write(f"FAILED {algo}/{task}/s={seed}: {exc!r}")

    summary_path = out_root / "_sweep_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "total_combos": total,
                "n_done": n_done,
                "n_skipped": n_skipped,
                "wall_time": time.time() - t0,
                "args": vars(args),
            },
            indent=2,
        )
    )
    print(f"Done: {n_done} new + {n_skipped} skipped of {total}.")


if __name__ == "__main__":
    main()
