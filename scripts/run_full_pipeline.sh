#!/usr/bin/env bash
# Full experimental pipeline launcher (CLAUDE.md §5 Phase 8).
#
# Three rounds, each gated by §10 Trigger 1/2 user approval:
#
#   round 1  -- preliminary 3 algos × 3 tasks × 5 seeds  (~180 GPU-h)
#   round 2  -- full sweep 14 algos × 7 tasks × 5 seeds  (~1960 GPU-h)
#   round 3  -- statistical confirmation                  (~final 30-seed top-3)
#
# Usage:
#   bash scripts/run_full_pipeline.sh round 1
#   bash scripts/run_full_pipeline.sh round 2
#   bash scripts/run_full_pipeline.sh round 3
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON=".venv/bin/python"

case "${1:-}" in
    round)
        round="${2:-}"
        case "$round" in
            1)
                $PYTHON -m ahdcma.cli.run_all \
                    --algos ahdcma optuna doa \
                    --tasks cifar100_vit sst2_distilbert flowers102_vit \
                    --seeds 0 1 2 3 4 \
                    --pop 8 --gens 10 --num-steps 100 \
                    --output outputs/runs/lora/round1
                ;;
            2)
                $PYTHON -m ahdcma.cli.run_all \
                    --algos ahdcma doa cmaes pso gwo woa scso optuna random grid hyperband bohb gego ihaho \
                    --tasks cifar100_vit flowers102_vit food101_vit dtd_deit sst2_distilbert mrpc_distilbert rte_distilbert \
                    --seeds 0 1 2 3 4 \
                    --pop 8 --gens 10 --num-steps 200 \
                    --output outputs/runs/lora/round2
                ;;
            3)
                $PYTHON -m ahdcma.cli.run_all \
                    --algos ahdcma optuna bohb cmaes \
                    --tasks cifar100_vit flowers102_vit food101_vit dtd_deit sst2_distilbert mrpc_distilbert rte_distilbert \
                    --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 \
                    --pop 8 --gens 10 --num-steps 500 \
                    --output outputs/runs/lora/round3
                ;;
            *)
                echo "round must be 1 / 2 / 3"; exit 2 ;;
        esac
        ;;
    *)
        echo "usage: $0 round {1|2|3}"
        echo
        echo "Round budgets:"
        echo "  round 1: 3 algos × 3 tasks × 5 seeds = 45 runs (~180 GPU-h)"
        echo "  round 2: 14 algos × 7 tasks × 5 seeds = 490 runs (~1960 GPU-h)"
        echo "  round 3: 4 algos × 7 tasks × 30 seeds = 840 runs"
        exit 2
        ;;
esac
