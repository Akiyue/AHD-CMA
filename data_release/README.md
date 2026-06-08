# Released result data — AHD-CMA

This directory holds the complete set of result files generated and
analysed in the AHD-CMA paper, as compressed archives. They are
distributed as GitHub Release assets and on Zenodo (not committed to
the git history). Verify integrity against `SHA256SUMS.txt`:

```bash
sha256sum -c SHA256SUMS.txt
```

## Archives

| Archive | Runs | Contents |
|---|---|---|
| `cec2022_results.tar.gz`     | 11,520 | Official CEC-2022 sweep: 16 algorithms × 12 functions × {dim 10, 20} × 30 seeds. |
| `ablation_results.tar.gz`    | 1,800  | 5 controller variants × 12 functions × 30 seeds at dim 20. |
| `lora_results.tar.gz`        | 270+   | LoRA hyperparameter tuning (ViT-B/16 on CIFAR-100 & Flowers-102, DistilBERT on SST-2). |
| `sensitivity_results.tar.gz` | 150    | Controller hyperparameter sweep (W, B, k_top) at dim 20. |

## Layout

Each archive expands to `outputs/runs/<set>/<run_id>/result.json`. Every
`result.json` is one independent run with the schema:

```json
{
  "run_id": "ahdcma_F5_levy_d20_seed0_<timestamp>",
  "algo": "ahdcma", "func": "F5_levy", "dim": 20, "seed": 0,
  "best_f": 12.34,              // final error f(x) - f_bias (>= 0)
  "best_x": [...],              // best solution vector
  "wall_time": 9.7,            // seconds
  "n_generations": 1001,
  "config": {...},             // full algorithm config snapshot
  "best_fitness_curve": [...], // per-generation best error
  "mode_curve": [...]          // per-generation controller mode (AHD-CMA)
}
```

## Reproducing the paper's figures and tables

```bash
# 1. extract the archives into outputs/runs/
for a in *.tar.gz; do tar xzf "$a" -C ../outputs/runs/; done   # adjust path

# 2. regenerate every data-driven figure
python scripts/generate_paper_artifacts.py \
    --cec-root outputs/runs/cec2022_rotated \
    --ablation-root outputs/runs/ablation_rotated \
    --out paper/soft_computing/figures
```

CEC-2022 uses the official `opfunu` instances (shift + rotation + bias);
results report the error `f(x) - f_bias` so the optimum is 0.
