"""Full CEC-2022 sweep with checkpoint resume.

Iterates ``algorithms x functions x dims x seeds`` and writes one
``result.json`` per run under ``outputs/runs/cec2022/``. Skipped runs
where ``result.json`` already exists, so the script is idempotent --
re-running picks up where the last invocation stopped.

Default sweep size:
    16 algos x 12 functions x {10, 20} dims x 30 seeds = 11520 runs.

Dimensions are the official CEC-2022 values {10, 20}; the suite ships
shift/rotation data only for dims in {2, 10, 20}.

This is a §10 Trigger 1 long-compute job (measured ~3-9 hours on the
target hardware). Always pause for user approval before launch; the
``--smoke`` flag runs a reduced sweep to verify the harness.
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import product
from pathlib import Path

from tqdm import tqdm

from ahdcma.cli.run_benchmark import ALGO_REGISTRY, run_single
from ahdcma.fitness.cec2022 import ALL_NAMES


def main() -> None:
    p = argparse.ArgumentParser(description="Full CEC-2022 sweep")
    p.add_argument("--algos", nargs="+", default=sorted(ALGO_REGISTRY))
    p.add_argument("--funcs", nargs="+", default=list(ALL_NAMES))
    p.add_argument("--dims", nargs="+", type=int, default=[10, 20])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(30)))
    p.add_argument("--max-evals", type=int, default=30000)
    p.add_argument("--pop", type=int, default=30)
    p.add_argument("--output", default="outputs/runs/cec2022")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny smoke run: 2 algos x 2 funcs x 1 dim x 2 seeds, max-evals=600.",
    )
    args = p.parse_args()

    if args.smoke:
        algos = ["ahdcma", "cmaes"]
        funcs = ["F1_zakharov", "F5_levy"]
        dims = [10]
        seeds = [0, 1]
        max_evals = 600
    else:
        algos = args.algos
        funcs = args.funcs
        dims = args.dims
        seeds = args.seeds
        max_evals = args.max_evals

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    combos = list(product(algos, funcs, dims, seeds))
    total = len(combos)
    print(f"Sweep: {total} runs (smoke={args.smoke})")
    t0 = time.time()
    n_done = 0
    n_skipped = 0
    for algo, func, dim, seed in tqdm(combos, desc="cec2022"):
        # Skip if a result.json already exists for an equivalent run
        existing = list(out_root.glob(f"{algo}_{func}_d{dim}_seed{seed}_*/result.json"))
        if existing:
            n_skipped += 1
            continue
        # Backward-compat: pre-bug-fix runs lacked the d{dim} segment
        # and were always recorded as dim=10 (the first iteration value).
        if dim == 10:
            legacy = list(out_root.glob(f"{algo}_{func}_seed{seed}_*/result.json"))
            if legacy:
                n_skipped += 1
                continue
        try:
            summary = run_single(
                algo,
                func,
                dim,
                seed,
                max_evals=max_evals,
                pop=args.pop,
                output_dir=out_root,
            )
            n_done += 1
            tqdm.write(
                f"{summary['run_id']}: best_f={summary['best_f']:.4g} "
                f"({summary['wall_time']:.1f}s)"
            )
        except Exception as exc:
            tqdm.write(f"FAILED {algo}/{func}/d={dim}/s={seed}: {exc!r}")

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
    print(f"Sweep done: {n_done} new + {n_skipped} skipped of {total} total.")


if __name__ == "__main__":
    main()
