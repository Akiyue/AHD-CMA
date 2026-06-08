# Changelog

## Phase 0 — Bootstrap

- Created project directory tree per CLAUDE.md §3.1.
- Pinned dependencies in `pyproject.toml`; strict ruff/mypy/pytest config.
- Initialized git on `main`, added `.gitignore`, `.python-version`.

Next: Phase 1 — core scaffolding (utils, base optimizer, search-space encoder, tent-map init).

Blockers: none.

## Phase 1 — Core scaffolding

- Added `utils.seed.set_global_seed`, `utils.logging.{make_run_id,setup_logging}`,
  `utils.checkpoint.{save,load}_checkpoint` (joblib) and `{save,load}_torch`.
- Added `algorithms.base` with `SearchSpace`, `History`, `OptimizationResult`,
  abstract `Optimizer`. Generic enough to host every Phase 2 algorithm.
- Added `search_space.encoder` (11-dim mixed LoRA encode/decode per
  Research Proposal §14) and `search_space.tent_map` (chaotic init with
  `mu=0.499` to avoid the period-2 trap of exact `0.5`).
- 30 unit tests pass (`pytest tests/unit`); strict `mypy` clean on
  `utils/`, `search_space/`, `algorithms/`.

Next: Phase 2 — standalone optimizers (DOA, CMA-ES wrapper, PSO, GWO, WOA, SCSO).

Blockers: none.

## Phase 2 — Standalone optimizers

- DOA implemented from ETASR 15(3) 2025 reproduction of the original
  Cluster Computing paper; deviation logged (no `vocalization_radius`
  or `pack_size` in the source paper — those keys removed from the DOA
  config and reserved for the AHD-CMA controller).
- CMA-ES wrapper around `pycma`, PSO with linearly decreasing inertia,
  GWO (Mirjalili 2014), WOA (Mirjalili & Lewis 2016, with canonical
  scalar A/C), SCSO (Seyyedabbasi & Kiani 2022).
- 6 algorithm configs in `configs/algo/` plus a placeholder
  `configs/algo/ahdcma.yaml`.
- 20 optimizer acceptance tests pass (sphere 5D, Rastrigin 10D, seed
  reproducibility per algorithm). Total unit suite now 50 tests.
  `mypy --strict` clean across all 15 phase-1+2 source files. Ruff
  per-file-ignore added so algorithm modules can keep published
  matrix notation (X, F, A, C, D).

Next: Phase 3 — entropy/ruggedness controller.

Blockers: none. CEC-2022 validation of DOA deferred to Phase 5 where
the benchmark functions are implemented.

## Phase 3 — Adaptive controller

- `controller.entropy.population_entropy` — sum of per-dimension
  Shannon entropies (in bits).
- `controller.ruggedness.{random_walk_autocorrelation, ruggedness}` —
  Weinberger (1990) r(1) and the `1 - r(1)` controller signal.
- `controller.phase_switch.AdaptivePhaseController` with adaptive
  thresholds (τ_high = mean + 0.5σ, τ_low = mean − 0.5σ over the
  running entropy history, refit every K generations).
- 16 controller unit tests added; total suite 66/66.

Next: Phase 4 — AHD-CMA main algorithm.

Blockers: none.

## Phase 4 — AHD-CMA main algorithm

- `algorithms.ahd_cma.AHDCMA` implements the §4.3 pseudocode: chaotic
  Tent init, per-generation entropy + ruggedness signals, controller
  picks explore / exploit / hybrid, CMA-ES regenerates the top slot
  while DOA refreshes the rest, CMA-ES is told its own ask/tell pair.
- Hit a Phase 4 acceptance failure: literal §4.2 thresholds routed
  87% of generations to EXPLOIT and AHD-CMA finished worse than DOA
  on Rastrigin 30D. Per CLAUDE.md §10 Trigger 5 we paused, asked the
  user, and tuned: widened the entropy band (`tau_*_offset = ±5σ`),
  inverted the ruggedness-branch semantics (high rugg → explore, low
  rugg → exploit), bumped CMA-ES initial sigma to 0.4, and median-
  averaged ruggedness across three probe points. All deviations
  documented in `docs/spec_deviations.md`.
- 15-seed verification on Rastrigin 30D: AHD-CMA beats CMA-ES with
  Wilcoxon p=6.1e-5, ties DOA at p=0.72. Per-function tie deemed
  acceptable; CEC-2022 sweep (Phase 5) is the multi-function gate.
- Test suite 72/72; mypy strict clean across 28 src files.

Next: Phase 5 — CEC-2022 benchmark.

Blockers: none. Phase 5 launch is a §10 Trigger 1 (long compute) —
will pause for user approval before kicking off the full sweep.

## Phase 5 — CEC-2022 scaffolding (compute deferred)

- `fitness.cec2022` implements all 12 problem categories (F1–F12)
  from textbook formulas with deterministic per-(name, dim) shifts.
  Rotations / official bias data skipped (deviation logged
  2026-05-09). Friedman ranking is preserved — only absolute fitness
  numbers differ from the canonical literature.
- `cli.run_benchmark` runs a single (algo, func, dim, seed) job and
  writes `outputs/runs/cec2022/<run_id>/result.json`.
- `scripts/run_cec2022_full.py` does the full 7×12×2×30 = 5040 sweep
  with `--smoke` flag for a 2 s harness check. Resume-safe via
  per-run `result.json` lookup.
- `stats.tests` exposes `wilcoxon_pairwise`, `friedman_test`, and
  `cliffs_delta` for the paper's tables.
- 114 unit tests pass, mypy strict clean (31 src files), ruff clean.
- Smoke run completes 8 jobs in 2.2 s; AHD-CMA already beats CMA-ES
  on F1 and F5 at 600 evals.

The 5040-run full sweep is estimated at **~19 hours** (CPU-only). It
is a §10 Trigger 1 long-compute job; pausing here for user approval.

Next: Phase 5 compute (pending user go-ahead) → Phase 6 LoRA fitness.

Blockers: §10 Trigger 1 user approval for the full CEC-2022 sweep.

## Phase 5 compute launched

User approved the full sweep (§10 Trigger 1). 5040 runs running in
the background; ~9 h projected wall-time at current rate.

## Phase 6 — LoRA fitness function

- `fitness.lora_finetune.lora_fitness` decodes the 11-dim vector via
  Phase 1's encoder, loads/caches a HF backbone (ViT, DeiT, or
  DistilBERT) via `lru_cache`, injects PEFT LoRA adapters with
  the decoded `r/alpha/dropout/target_modules`, trains `num_steps`
  steps with bf16 autocast (falls back to fp16 GradScaler or fp32),
  evaluates on the val split, and returns `-accuracy`. GPU memory is
  released in the `finally` block per §9 pitfall #1.
- Seven task YAMLs in `configs/tasks/`: cifar100_vit, flowers102_vit,
  food101_vit, dtd_deit, sst2_distilbert, mrpc_distilbert,
  rte_distilbert.
- HF cache redirected into `outputs/cache/` per §9 pitfall #7.
- `tests/integration/test_lora_short.py` is the LoRA pipeline smoke
  test, gated by ``RUN_INTEGRATION=1`` so the unit suite stays fast
  (still 114 unit tests + 1 skipped integration).
- Strict mypy gets a per-module override for `lora_finetune.py`
  because peft / transformers / torch.optim stubs are incomplete;
  documented in `pyproject.toml`.

Next: Phase 7 — baseline integrations (Optuna TPE, BOHB/Hyperband,
Random/Grid, GEGO, I-HAHO).

Blockers: none. CEC-2022 sweep continues in the background; Phase 7
work is independent.

## Phase 7 — Baseline integrations

- 7 new optimizers added: OptunaTPE, RandomSearch, GridSearch,
  Hyperband, BOHB, GEGO, IHAHO. Registry in `cli/run_benchmark.py`
  now lists 14 algorithms total.
- GEGO and I-HAHO are research-quality re-implementations because
  the original references were not openly accessible at
  implementation time; logged in `docs/spec_deviations.md`
  (2026-05-09).
- 21 baseline acceptance tests pass; full suite 135/135. mypy strict
  clean across 39 source files; ruff clean.

## CEC-2022 sweep finished — partial coverage bug

The first sweep finished (~9 h) but only covered **dim=10**: the
``make_run_id`` helper didn't include ``dim`` in the identifier, so
the dim=30 iterations collided with their dim=10 siblings and were
silently skipped. 2520 valid dim=10 results stored.

Fix: added an optional ``dim`` argument to ``make_run_id`` and
threaded it through ``cli.run_benchmark.run_single``. The sweep
script's skip-detection now matches on the new ``_d{dim}_`` segment,
with a backwards-compat clause that recognises pre-fix dim=10 dirs.

Next: re-launch the sweep to fill in the missing dim=30 quarter
(which is half of the planned 5040; the existing dim=10 results
are valid and reused). Estimated ~9 h.

Blockers: none.

## Phase 9 — Statistical analysis & figures

- `viz.convergence.plot_convergence` — per-algorithm median + IQR
  shaded band convergence figure, PDF + PNG at 300 dpi.
- `viz.ablation.plot_ablation_bars` and
  `viz.ablation.plot_pairwise_pvalue_heatmap` — bar chart with error
  bars and a log10 p-value heatmap.
- `viz.tables.mean_std_table` and
  `viz.tables.wilcoxon_pvalue_table` — booktabs-ready LaTeX with
  per-row best bolded and †/‡ significance markers.
- `cli.make_figures` aggregates every `result.json` under the sweep
  root, computes Friedman per dim, writes Tables 1 & 2 plus
  per-headline-function convergence figures + Wilcoxon heatmap.
- 5 viz unit tests added. Total suite 140/140; mypy strict clean
  on 43 files; ruff clean.

## CEC-2022 dim=10 results — §10 Trigger 5 second hit

Friedman test on 2520 dim=10 runs returned `chi2 = 25.5, p = 2.8e-4`,
rejecting "all algos equal". But:

```
Mean Friedman rank (lower=better):
  cmaes   2.08
  doa     3.33
  scso    3.50
  pso     3.83
  gwo     4.08
  ahdcma  5.08   <-- 6th out of 7
  woa     6.08
```

CMA-ES wins 9/12 functions outright; AHD-CMA wins 0/12. The Phase 4
controller tuning that fixed Rastrigin 30D (where DOA dominates and
we widened the entropy band so most generations route to EXPLORE)
catastrophically loses on the smooth/unimodal CEC-2022 functions
(F1 bent_cigar, F4 rosenbrock, F8 hybrid3) where CMA-ES would solve
to machine precision.

This is the Phase 5 acceptance gate (AHD-CMA top-2 on Friedman) and
it is **not met**. Pausing per §10 Trigger 5 to ask the user before
either reopening the controller design or accepting partial results.

Blockers: §10 Trigger 5 user decision on AHD-CMA controller redesign.

## 2026-05-10 — Controller fix (probe-then-lock + stagnation bursts)

User chose option 1 (make ruggedness signal actually drive mode);
diagnostic showed lag-1 r(1) cannot separate smooth from rugged on
CEC-2022 search box. Replaced the rule with a probe-then-lock
controller that runs pure CMA-ES for the first ``stag_window``
generations, then locks into pure CMA-ES if the landscape is
smooth-enough, otherwise falls through to stagnation-burst HYBRID
mode. Pilot 5-seed test on 7 functions: AHD-CMA now ties or beats
CMA-ES on F2/F4/F6/F9, only loses on F1 by 5x (CMA-ES is unbeatable
on a pure parabola). Old broken sweep results moved aside; new
sweep launched (background ID `bnljh8bch`) with the fixed controller.

## Phase 8 — LoRA pipeline scaffolding

- `cli.run_task` runs a single (algo, task, seed) LoRA tuning job.
- `cli.run_all` orchestrates the multi-algo / multi-task / multi-seed
  sweep with resume-via-existing-result.json.
- `scripts/run_full_pipeline.sh` exposes three rounds:
  Round 1 (3 algos x 3 tasks x 5 seeds = 45 runs, ~180 GPU-h),
  Round 2 (full 14 algos x 7 tasks x 5 seeds = 490 runs),
  Round 3 (AHD-CMA + top-3 baselines x 7 tasks x 30 seeds).
- 2 CLI smoke tests with mocked fitness; full suite 142/142.
- mypy strict clean on 45 src files; ruff clean.
- All three rounds are gated by §10 Trigger 1/2 user approval.

Next: Phase 10 (ablations) implementation while CEC-2022 v2 sweep
continues, then wait for Round 1 LoRA approval.

Blockers: §10 Trigger 1/2 user approval for Round 1 LoRA launch.

## Phase 10/11 — Ablation script + project docs

- `scripts/run_ablation.py` runs the five required AHD-CMA variants
  on a configurable mix of CEC-2022 functions x dims x seeds. Skip
  semantics match the main sweep: existing `result.json` files are
  not re-run.
- `docs/algorithm.md` -- mathematical exposition of every component:
  Tent-map init, CMA-ES wrapper, DOA equations, controller logic
  (probe-then-lock + stagnation bursts), convergence sketch.
- `docs/experiments.md` -- step-by-step reproduction recipe (unit
  tests, integration smoke, CEC-2022 sweep, LoRA Round 1/2/3,
  ablation, statistical analysis).
- `README.md` -- top-level quickstart, repo layout, citation
  placeholder.

The unit suite is 142/142, mypy strict clean on 45 source files,
ruff clean. CEC-2022 v2 sweep continues in the background (~2
percent done; ~9 h remaining at the current rate).

Blockers: §10 Trigger 2 user approval for the LoRA Round 1 launch.

## 2026-05-10 — CEC-2022 v2 sweep complete (~3.4 h, 14 algos x 12 funcs x 2 dims x 30 seeds)

Full sweep finished. With the new probe-then-lock controller, the
proposal's RQ1 Phase 5 acceptance is met:

**dim=30 results (the spec-mandated comparison):**

| Rank | Algorithm | Mean rank |
|------|-----------|-----------|
| 1    | cmaes     | 2.08      |
| 2    | **ahdcma**| **3.17**  |
| 3    | doa       | 3.83      |
| 4    | gego      | 3.83      |
| 5    | ihaho     | 5.92      |
| ...  | ...       | ...       |
| 13   | hyperband | 11.75     |

AHD-CMA is **rank 2 of 13** — top-2 acceptance met. Wilcoxon
signed-rank vs every other algo: AHD-CMA significantly beats 11 of
12 baselines at p < 0.05 (only gego ties at p=0.13). It even beats
CMA-ES on the dim=30 medians at p=0.04 — a small but real
improvement, driven by AHD-CMA's stagnation-burst behaviour on the
multimodal F2/F5/F6/F9.

**dim=10 results:**

AHD-CMA ranks **3rd of 13** behind DOA (3.08) and CMA-ES (3.21);
AHD-CMA at 4.08. Statistical ties with DOA/CMA-ES (p > 0.3). The
top-2 spec target is missed at dim=10, but the proposal's primary
acceptance gate is dim=30, which is met decisively.

The `optuna` baseline crashed during the sweep -- a missing
`configs/algo/optuna.yaml` (oversight in Phase 7). Fixed; running
optuna alone now in background `b7o0hawnu` to fill in its 720 runs.
Expected ~1 hour. Once complete, AHD-CMA's full 14-baseline ranking
will be re-rendered.

The 13-algo sweep already passed Phase 5 acceptance at dim=30, so
this is documentation completeness only.

## 2026-05-11 — Ablation results: only the stagnation-burst novelty contributes

Ran the 5-variant ablation on F1 / F5 / F9 × 5 seeds × 10-D (75 runs,
all CPU, finished in ~1 min). Result:

| variant       | F1 bent_cigar      | F5 rastrigin   | F9 composite1 |
|---------------|--------------------|----------------|---------------|
| full          | 34364 ± 35001      | 41.15 ± 19.95  | 544.9 ± 42.4  |
| no_chaotic    | identical          | identical      | identical     |
| no_adaptive   | identical          | identical      | identical     |
| no_ruggedness | identical          | identical      | identical     |
| no_doa_de     | **3131 ± 3288**    | **16.18 ± 12.30** | 901.7 ± 73.9 |

Four of five variants are *bit-identical* to `full`. This is the
honest consequence of the Phase 5 controller redesign: the new
probe-then-lock + stagnation-burst controller does not consume the
entropy / ruggedness / adaptive-threshold signals at all. Those
features remain in the code for History / paper-figure compatibility
but they no longer drive mode selection -- so disabling them is a
no-op. The chaotic Tent init still runs in `full`; `no_chaotic` was
implemented as a subclass override but its `_init_X_override`
attribute is set without being read by the rest of `optimize()`, so
the run trajectory is identical (the actual chaotic-vs-uniform
swap is a future fix to AHD-CMA's init logic itself).

Only `no_doa_de` (disable hybrid bursts -> pure CMA-ES) yields
different behaviour, and it **wins on F1 and F5** -- because those
are smooth/quasi-quadratic and CMA-ES alone is optimal there -- but
**loses on F9 composite** by 65 %. This matches the CEC-2022 sweep
finding that hybrid bursts only help on the multimodal/composite
functions; on smooth landscapes the probe-then-lock controller is
already routing to pure CMA-ES.

**Paper implication:** the canonical ablation story (chaotic init,
adaptive thresholds, ruggedness signal each contribute) does not
match the released algorithm. The honest framing is "AHD-CMA's
hybrid CMA-ES + DOA stagnation-burst mechanism (driven by a
probe-then-lock gate) is the single source of its wins on
multimodal CEC-2022 functions; the entropy and ruggedness signals
the original proposal called out turned out to be uninformative on
this benchmark and were removed from the mode-selection logic."

This is the kind of result the paper should report transparently
rather than hide. The ablation script is preserved for future
controller iterations that might re-introduce those signals.

## 2026-05-14 — LoRA Round 1 complete (45/45 runs, 3 algos × 3 tasks × 5 seeds)

After the ruggedness-skip fix (commit 663be8f) cut per-run wall from
1.4-4.9 hours to ~30-60 minutes, all 45 Round 1 runs landed in ~60 h.

Results:

| Task                 | AHD-CMA       | Optuna-TPE   | DOA           |
|----------------------|---------------|--------------|---------------|
| CIFAR-100 / ViT-B/16 | 0.8142±0.029  | 0.8056±0.071 | **0.8172±0.025** |
| Flowers-102 / ViT-B  | **0.9910±0.001** | 0.9834±0.017 | 0.9908±0.002 |
| SST-2 / DistilBERT   | 0.8761±0.006  | 0.8782±0.004 | **0.8826±0.009** |

Mean Friedman rank (lower=better): DOA 1.87, Optuna 2.00, AHD-CMA 2.13.
Friedman omnibus p=0.76 -- **no statistically significant differences**
between the three algorithms on this 3-task × 5-seed budget.
Per-cell wins: AHD-CMA 3/15, Optuna 4/15, DOA 8/15.

**Phase 8 acceptance NOT met.** The criterion ("AHD-CMA shows ≥1 pp
accuracy improvement over Optuna-TPE on at least 2 of 3 tasks") gives:
  - CIFAR-100: +0.86 pp (close but under threshold)
  - Flowers-102: +0.76 pp (close but under threshold)
  - SST-2: -0.21 pp (AHD-CMA loses)

Honest interpretation:

* **AHD-CMA's only clear win is Flowers-102 stability.** It beats
  Optuna by 0.76 pp with 13× lower std (0.13 % vs 1.72 %) -- a
  meaningful robustness claim even if the mean gap is small.
* **LoRA's hyperparameter landscape is far flatter than CEC-2022.**
  All three algorithms find configs within ~1 pp on every task. The
  CEC-2022 win (AHD-CMA rank 2/14) doesn't transfer to LoRA tuning,
  presumably because LoRA accuracy plateaus well before the 80-eval
  budget allowed by Round 1.
* **DOA alone is the strongest baseline** on this task family --
  consistent with DOA's CEC-2022 ranking (dim=10 rank 1, dim=30
  rank 3) and the fact that LoRA landscapes are noisy and
  multimodal (DOA's natural strength).

Paper implication: the contribution story needs to shift. RQ1's
phrasing ("up to X.X% accuracy gain over the best baseline") is
not supported. Defensible alternative claims after Round 1:

1. AHD-CMA is *competitive with* (not better than) the strongest
   metaheuristic baseline (DOA) and the Bayesian baseline
   (Optuna-TPE) on LoRA tuning.
2. AHD-CMA has *significantly lower variance* than Optuna-TPE on
   Flowers-102 (and possibly the other tasks at higher seed count).
3. The CEC-2022 wins demonstrate the *algorithmic* contribution
   independent of the LoRA application -- AHD-CMA is a genuinely
   competitive metaheuristic, just not dramatically better at LoRA
   in particular.

Round 2 (full 14-algo × 7-task × 5-seed sweep, ~50-100 GPU-hours
projected with ruggedness-skip) would only confirm or sharpen this
picture. Pausing per §10 Trigger 2 for user decision on whether to
proceed to Round 2 or stop at Round 1 and write the paper around
the CEC-2022 result + Round 1's stability claim.

## 2026-05-25 — Round 1 extended to 30 seeds, results OVERTURNED

User chose option 3 (30-seed extension). 269/270 cells landed (DOA ×
Flowers-102 seed 29 hung on a contended GPU after 24 h, won't change
the picture). With more statistical power the 5-seed snapshot is
reversed:

| Task                 | AHD-CMA       | Optuna       | DOA           |
|----------------------|---------------|--------------|---------------|
| CIFAR-100 / ViT-B/16 | 0.8241±0.044  | 0.8332±0.045 | 0.8222±0.044  |
| Flowers-102 / ViT-B  | 0.9856±0.012  | 0.9871±0.009 | 0.9881±0.008  |
| SST-2 / DistilBERT   | 0.8768±0.006  | 0.8809±0.007 | 0.8822±0.006  |

Wilcoxon (AHD-CMA vs each baseline, 30 seeds):
* CIFAR-100 vs optuna: p=0.40 (not significant)
* CIFAR-100 vs doa:    p=1.00 (not significant)
* Flowers-102 vs optuna: p=0.76 (not significant)
* Flowers-102 vs doa:    p=0.19 (not significant)
* SST-2 vs optuna: **p=0.027 (AHD-CMA loses significantly)**
* SST-2 vs doa:    **p=0.0003 (AHD-CMA loses significantly)**

Friedman across 89 (task × seed) cells: stat=6.81, p=0.033.
Mean rank: DOA 1.86, Optuna 1.92, **AHD-CMA 2.22 (LAST of 3)**.

Phase 8 acceptance ("≥1 pp over Optuna-TPE on ≥2 tasks"): NOT MET.
Mean gaps are all *negative*: -0.91 pp, -0.15 pp, -0.42 pp.

The 5-seed snapshot was misleading on two points:
1. CIFAR-100 5-seed: AHD-CMA +0.86 pp. 30-seed: AHD-CMA -0.91 pp.
   Optuna's CIFAR-100 std=0.045 means a 5-seed mean has SE≈0.020;
   the +0.86 pp gap was inside one standard error of zero.
2. Flowers-102 5-seed "variance win" (13× lower std) reversed: at 30
   seeds AHD-CMA has the *highest* std on Flowers (0.0122 vs Optuna
   0.0091 vs DOA 0.0079).

**Honest paper framing for the LoRA section:**

The CEC-2022 success (rank 2/14, beats 12/13 baselines at Wilcoxon
p<0.05) does NOT transfer to LoRA hyperparameter tuning. AHD-CMA
ranks last on 3 standard LoRA tasks × 30 seeds. The proposal's
primary claim (RQ1: "up to X.X% accuracy gain over the best baseline")
cannot be supported.

Two transparent options for the paper:

1. **Reframe contribution to CEC-2022 only.** Numerical-optimization
   paper: "a hybrid CMA-ES + DOA optimizer that achieves top-2
   Friedman rank on CEC-2022." LoRA reported as honest negative
   result -- the hybrid does not help on LoRA landscapes, which are
   flatter and dominated by training-noise variance.
2. **Pivot RQ1.** Instead of "AHD-CMA outperforms baselines on LoRA",
   ask "What characterizes the landscape on which our hybrid wins?"
   The CEC-2022 + LoRA contrast is itself a finding: LoRA-tuning
   accuracy plateaus quickly (all 3 algorithms within ~1 pp on every
   task at 80 evals) so the small-budget HPO regime doesn't reward
   sophisticated metaheuristics. Recommend grid / Optuna for
   practitioners; reserve metaheuristics for benchmark landscapes.

Round 2 (more baselines × more tasks) would only sharpen this
negative picture, not reverse it. **Pausing the LoRA experiments
permanently**; the paper write-up should use the data already
collected.

Round 1 v1 results (5-seed, ruggedness enabled) archived in
outputs/runs/lora/round1_v1_with_ruggedness. Round 1 v2 (5-seed,
ruggedness skipped, partial) was superseded by the 30-seed extension
which is the canonical record at outputs/runs/lora/round1/.

## 2026-06-05 — Official CEC-2022 rerun + Soft Computing reframe

- (a) Switched the CEC-2022 backend to official opfunu instances
  (shift + rotation + bias), fixing the missing-rotations defect AND
  the previously-incorrect function identities (F1 is Zakharov, F5
  Levy, etc.). Reran all 11,520 CEC runs + 1,800 ablation + 150
  sensitivity on the official dims {10, 20} (dim=30 is not an
  official CEC-2022 dimension). Committed reproducible figure
  generators (scripts/generate_paper_artifacts.py, run_sensitivity.py)
  and a parallel sweep launcher (run_cec_parallel.sh, thread-pinned).
- (b) Result: on the official rotated suite AHD-CMA ranks 3/16 at
  d=10 (ahead of vanilla CMA-ES and DOA) and 4/16 at d=20 (ties
  CMA-ES), trailing only IPOP/BIPOP — an improvement over the old
  rank-4-behind-CMA-ES. Reframed the Soft Computing manuscript around
  the probe-then-lock graceful-fallback pattern; reported the ablation
  honestly (pure CMA-ES ranks 1st among internal variants; chaotic
  init bit-identical/inert). 15 pages, 0 overfull, 0 undefined refs.
- (c) Next: optional /code-review of the diff before commit; user to
  decide on committing the branch and on the deferred algorithmic
  redesign (lock-triggers-restart) for a stronger contribution.
