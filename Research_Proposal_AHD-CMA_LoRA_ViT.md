# Research Proposal

## Adaptive Hybrid Dhole–CMA-ES Optimizer for LoRA-based Parameter-Efficient Fine-Tuning of Vision Transformers under Compute Budget Constraints

**Working title (English):** *AHD-CMA: An Adaptive Hybrid Dhole and Covariance Matrix Adaptation Optimizer for LoRA Hyperparameter Tuning in Vision Transformers*

**Tác giả dự kiến:** [Tên bạn], [Co-author / Advisor]
**Ngày soạn thảo:** Tháng 5/2026
**Phiên bản:** v1.0

---

## 1. Abstract (~250 words, draft)

Fine-tuning pre-trained Vision Transformers (ViTs) with Low-Rank Adaptation (LoRA) has become a de facto strategy for parameter-efficient adaptation under limited compute resources. However, LoRA performance is highly sensitive to a discrete-continuous hyperparameter space — including rank `r`, scaling factor `alpha`, dropout rate, learning rate schedule, and the choice of target modules — for which existing tuning approaches (grid search, random search, Bayesian optimization) either incur prohibitive cost or get trapped in local optima. Metaheuristic algorithms offer a derivative-free alternative, but the literature is dominated by saturated combinations (PSO, GWO, WOA hybrids) that increasingly fail on high-dimensional, non-convex landscapes.

In this paper, we propose **AHD-CMA**, a novel adaptive hybrid metaheuristic that integrates the recently published Dhole Optimization Algorithm (DOA, 2025) with Covariance Matrix Adaptation Evolution Strategy (CMA-ES) through an entropy-driven phase-switching mechanism. Unlike sequential or naively concatenated hybrids, AHD-CMA dynamically allocates exploration (DOA's vocalization-based pack coordination) and exploitation (CMA-ES covariance updates) according to runtime population diversity entropy and online fitness-landscape ruggedness estimation. We further introduce a chaotic Tent-map initialization tailored for the mixed-type LoRA search space.

The proposed AHD-CMA is benchmarked on CEC-2022 and applied to LoRA hyperparameter optimization of ViT-Base/16 and DeiT-Small across CIFAR-100, Oxford Flowers-102, Food-101, and three GLUE NLP tasks. Experiments on a single consumer GPU (RTX 4090) demonstrate that AHD-CMA achieves up to **X.X% accuracy gain** over the best baseline (Optuna-TPE, BOHB, GEGO, I-HAHO) while reducing total wall-clock optimization time by **YY%**. Statistical significance is confirmed via Wilcoxon and Friedman tests across 30 independent runs. Source code will be released for reproducibility.

**Keywords:** Hybrid metaheuristic; Dhole Optimization Algorithm; CMA-ES; LoRA; Parameter-efficient fine-tuning; Vision Transformer; Hyperparameter optimization

---

## 2. Background and Motivation

### 2.1 The hyperparameter optimization problem in PEFT era

The shift from full fine-tuning to **Parameter-Efficient Fine-Tuning (PEFT)** — particularly LoRA (Hu et al., 2022) and its variants — has democratized adaptation of large pre-trained models on consumer-grade hardware. However, this efficiency gain comes with a trade-off: LoRA's behavior is **highly sensitive** to a non-trivial set of hyperparameters:

- **Rank `r`** ∈ {1, 2, 4, 8, 16, 32, 64} — discrete
- **Scaling `alpha`** ∈ [1, 256] — continuous
- **Dropout rate** ∈ [0.0, 0.5] — continuous
- **Learning rate** ∈ [1e-5, 1e-2] — continuous (log-scale)
- **LR schedule type** ∈ {cosine, linear, constant, polynomial} — categorical
- **Target modules** ⊆ {Q, K, V, O, FC1, FC2} — combinatorial subset
- **Weight decay** ∈ [0, 0.1] — continuous
- **Warmup steps ratio** ∈ [0, 0.2] — continuous

Total effective dimensionality: **8–14 mixed-type variables**, producing a search space cardinality of ~10¹⁰ for ViT-Base.

### 2.2 Why current approaches fall short

A 2025 systematic review on *Mathematics* (MDPI, Q1) identified that **high-dimensional optimization failures rose from 22% (2020) to 78% (2025)** — confirming that scaling dimensionality is the foremost unresolved challenge in ML optimization (Recent Advances Review, 2025).

| Approach | Limitation for LoRA tuning |
|---|---|
| Grid Search | Combinatorial explosion; infeasible beyond 5 dimensions |
| Random Search | No learning signal across iterations |
| Bayesian Optimization (TPE/GP) | Poor scaling with mixed-type variables; serial bottleneck |
| BOHB / Hyperband | Strong baseline but assumes monotonic LR-fidelity correlation, often violated for LoRA |
| Standalone metaheuristics (PSO, GWO, WOA) | Premature convergence in non-convex LoRA landscape |
| Existing hybrid metaheuristics (GWO-WOA-AOA, HHO-WHO, etc.) | Saturated literature; sequential coupling causes wasted computation |

### 2.3 Identified research gaps

**Gap 1 — Algorithmic novelty:** The literature on hybrid metaheuristics for deep learning hyperparameter tuning is heavily dominated by combinations of pre-2022 algorithms (PSO, GWO, WOA, HHO, SCA). Recent algorithms such as Dhole Optimization (Cluster Computing, July 2025) have **not yet been hybridized** with any complementary optimizer, leaving a clear first-mover opportunity.

**Gap 2 — Adaptive resource allocation:** Most hybrid metaheuristics fix exploration-exploitation balance a priori (e.g., 50% DOA iterations + 50% partner iterations). No prior work uses **runtime population entropy** combined with **online fitness landscape analysis** to dynamically allocate the budget between phases.

**Gap 3 — Application gap:** Vision Transformer + LoRA hyperparameter tuning via metaheuristic optimization is essentially unexplored — only sporadic papers (e.g., ViT + GWO + PSO on COVID severity, *Sci. Rep.* 2025) exist, none using PEFT specifically.

**Gap 4 — Theoretical rigor:** Most metaheuristic hybrids report empirical comparisons only, without convergence analysis or fitness landscape characterization. Reviewers at top Q1 journals (ESWA, KBS) increasingly require theoretical contributions.

---

## 3. Research Questions

- **RQ1:** Can a hybrid metaheuristic combining the recently introduced Dhole Optimization Algorithm with CMA-ES, governed by an entropy-driven phase-switching mechanism, outperform state-of-the-art HPO methods on LoRA tuning of Vision Transformers?

- **RQ2:** How does adaptive online estimation of fitness-landscape ruggedness affect the convergence speed and final accuracy of the hybrid optimizer compared to fixed-threshold variants?

- **RQ3:** Does the proposed AHD-CMA generalize across CV (image classification) and NLP (text classification) downstream tasks under a fixed compute budget on consumer-grade hardware?

- **RQ4:** What is the statistical significance and effect size of AHD-CMA's improvement over Bayesian optimization, BOHB, and recent hybrid metaheuristic baselines (GEGO, I-HAHO)?

---

## 4. Proposed Methodology

### 4.1 Overview of AHD-CMA

The proposed algorithm operates over three phases governed by a runtime adaptive controller:

1. **Initialization phase** — chaotic Tent-map sampling of LoRA hyperparameter space
2. **Exploration phase** — DOA's vocalization-driven pack coordination
3. **Exploitation phase** — CMA-ES covariance matrix adaptation
4. **Phase-switching controller** — entropy-driven, with online ruggedness adaptation

### 4.2 Mathematical formulation

**Search space definition:**

Let **x** = (x₁, x₂, ..., x_d) denote a candidate LoRA configuration where each x_i is normalized to [0, 1] via appropriate transformations:

- Continuous variables: identity normalization
- Discrete variables: rounded to nearest valid value
- Categorical variables: one-hot or ordinal encoding

The fitness function is the validation accuracy after K-step LoRA fine-tuning:

```
f(x) = -Acc_val(LoRA_FT(ViT, x, K_steps))
```

(minimized; negation converts accuracy to loss)

**Chaotic Tent-map initialization:**

```
For each individual i in population P:
    For each dimension j:
        z_{j,0} = uniform random in (0, 1)
        For t = 1 to T_init:
            z_{j,t} = 2 * z_{j,t-1}        if z_{j,t-1} < 0.5
            z_{j,t} = 2 * (1 - z_{j,t-1})  otherwise
        x_{i,j} = z_{j,T_init}
```

This produces more uniformly distributed initial points than pseudorandom uniform sampling, especially in high-dimensional spaces (Lozano et al., 2011).

**Population diversity entropy (decision metric):**

For population P at iteration t with N individuals in d-dimensional space:

```
H(P_t) = -∑_{j=1}^{d} ∑_{k=1}^{B} p_{j,k} * log(p_{j,k})
```

where p_{j,k} is the empirical probability of individuals falling in bin k of dimension j (B = 10 default bins).

**Online fitness landscape ruggedness:**

Estimated via random-walk autocorrelation (Weinberger, 1990):

```
r(s) = (1 / (M-s)) * ∑_{t=1}^{M-s} (f(x_t) - μ_f)(f(x_{t+s}) - μ_f) / σ²_f
```

A higher |r(1)| indicates a smoother landscape, suggesting the controller should bias toward exploitation.

**Phase-switching rule:**

```
At each generation t:
    Compute H(P_t) and r_t(1)
    
    Adaptive thresholds (online updated every K generations):
        τ_high = μ_H + 0.5 * σ_H        (computed from running stats)
        τ_low  = μ_H - 0.5 * σ_H
    
    If H(P_t) > τ_high AND |r_t(1)| < 0.3:
        Mode = EXPLORE  (DOA update for all individuals)
    Elif H(P_t) < τ_low OR |r_t(1)| > 0.6:
        Mode = EXPLOIT  (CMA-ES update for top-50% individuals,
                         DOA for bottom-50%)
    Else:
        Mode = HYBRID   (CMA-ES for top-30%, DOA for rest)
```

### 4.3 High-level pseudocode

```
ALGORITHM: AHD-CMA
INPUT:
    f: fitness function (validation accuracy of LoRA fine-tune)
    N: population size = 20
    G_max: max generations = 50
    d: search space dimensionality
    Search bounds: lb, ub
    K_adapt: threshold update interval = 5
    
1. P_0 = ChaoticTentInit(N, d, lb, ub)
2. Evaluate f(x_i) for all x_i in P_0
3. Initialize CMA-ES state: (mean μ, covariance C, step size σ)
4. Initialize threshold history H_history = []
5. 
6. FOR t = 1 to G_max:
7.     H_t = ComputeEntropy(P_t)
8.     H_history.append(H_t)
9.     r_t = ComputeRuggedness(P_t, walk_length=10)
10.    
11.    IF t mod K_adapt == 0:
12.        τ_high, τ_low = AdaptiveThresholds(H_history)
13.    
14.    Mode = SelectMode(H_t, r_t, τ_high, τ_low)
15.    
16.    SWITCH Mode:
17.        CASE EXPLORE:
18.            P_{t+1} = DOA_Update(P_t, f, vocalization_radius, pack_size)
19.        CASE EXPLOIT:
20.            top_half = TopK(P_t, K=N/2)
21.            P_{top}^new = CMAES_Update(top_half, μ, C, σ)
22.            P_{bot}^new = DOA_Update(P_t \ top_half, f)
23.            P_{t+1} = P_{top}^new ∪ P_{bot}^new
24.        CASE HYBRID:
25.            top_30 = TopK(P_t, K=0.3*N)
26.            P_{top}^new = CMAES_Update(top_30, μ, C, σ)
27.            P_{rest}^new = DOA_Update(P_t \ top_30, f)
28.            P_{t+1} = P_{top}^new ∪ P_{rest}^new
29.    
30.    Update CMA-ES state (μ, C, σ) using top-K from P_{t+1}
31.    
32.    IF EarlyStoppingCriterion(P_{t+1}):
33.        BREAK
34. 
35. RETURN argmin_x f(x) over all evaluated points
```

### 4.4 Convergence analysis (sketch)

We establish convergence by showing AHD-CMA satisfies the conditions of Solis & Wets (1981) generalized convergence theorem for stochastic global optimization:

- **Condition 1 (decreasing sequence):** f(x_t^*) ≥ f(x_{t+1}^*) holds by elitism in both DOA and CMA-ES update rules
- **Condition 2 (positive sampling probability):** chaotic initialization + DOA's vocalization perturbation ensures every measurable subset of the search space has non-zero probability of being sampled

A formal proof under mild regularity assumptions on f will be presented in Section IV-D of the paper, following the framework of Bäck & Schwefel (1993) for evolution strategies.

---

## 5. Experimental Design

### 5.1 Hardware setup

- **Primary GPU:** NVIDIA RTX 4090 (24 GB VRAM) or RTX 3090 (24 GB)
- **CPU:** modern multi-core (16+ cores recommended)
- **RAM:** 64 GB
- **Storage:** 1 TB NVMe SSD for dataset caching
- **Software stack:** PyTorch 2.x, HuggingFace Transformers + PEFT, timm, pycma, Optuna

### 5.2 Backbone models

| Model | Parameters | Domain |
|---|---|---|
| ViT-Base/16 (`google/vit-base-patch16-224-in21k`) | 86M | CV |
| DeiT-Small (`facebook/deit-small-patch16-224`) | 22M | CV |
| DistilBERT-base | 66M | NLP |
| Qwen2.5-1.5B (optional) | 1.5B | NLP/LLM |

All used as **frozen backbones** with LoRA adapters injected.

### 5.3 Datasets

**Computer Vision:**
- CIFAR-100 (60K images, 100 classes)
- Oxford Flowers-102 (8K images, 102 classes — fine-grained)
- Food-101 (101K images, 101 classes — large-scale)
- DTD (Describable Textures, 5K images, 47 classes — texture-focused)

**Natural Language Processing (GLUE subset):**
- SST-2 (binary sentiment)
- MRPC (paraphrase detection)
- RTE (textual entailment)

Rationale: covers different task complexities and dataset sizes, satisfies reviewer requirement for "diverse evaluation".

### 5.4 Baselines (mandatory for Q1 acceptance)

**Tier 1 — Classical HPO:**
1. Grid Search
2. Random Search

**Tier 2 — Bayesian / multi-fidelity:**
3. Optuna with TPE sampler
4. Hyperband
5. BOHB

**Tier 3 — Standalone metaheuristics:**
6. PSO
7. GWO
8. WOA
9. SCSO (Sand Cat Swarm Optimization, 2022)
10. DOA alone (Dhole Optimization, 2025) — to isolate the hybrid contribution
11. CMA-ES alone

**Tier 4 — Recent hybrid SOTA:**
12. GEGO (Golden Eagle + GA, 2026)
13. I-HAHO (Integrative Hybrid Aquila-Harris Optimizer, 2025)
14. HHO-WHO (Harris Hawks + Wild Horse, 2026)

### 5.5 Evaluation metrics

**Primary:**
- Validation accuracy (mean ± std over 30 independent runs)
- Test accuracy
- F1 (macro) for imbalanced datasets

**Computational:**
- Total optimization wall-clock time
- Number of function evaluations
- GPU-hours consumed
- Convergence speed (generations to within 95% of best fitness)

**Statistical:**
- Wilcoxon signed-rank test (pairwise comparisons)
- Friedman test (overall ranking across baselines)
- Effect size: Cliff's delta
- 95% confidence intervals

**Robustness:**
- Performance variance across 30 seeds
- Sensitivity to population size (N ∈ {10, 20, 30, 40})

### 5.6 Algorithm-specific tuning

To ensure fair comparison, all baselines are tuned via the **irace** automatic configuration tool on a separate validation set, following Dokeroglu et al. (2025) recommendation for unbiased metaheuristic benchmarking.

### 5.7 Ablation study

To isolate each contribution:
- AHD-CMA without chaotic init (random init instead)
- AHD-CMA without adaptive thresholds (fixed τ)
- AHD-CMA without ruggedness term (entropy-only switching)
- AHD-CMA with DOA + DE instead of DOA + CMA-ES
- AHD-CMA with different population sizes

---

## 6. Expected Contributions

| # | Contribution | Type |
|---|---|---|
| C1 | First hybrid combining DOA and CMA-ES for any application | Algorithmic |
| C2 | Entropy-driven phase-switching with online ruggedness adaptation | Methodological |
| C3 | Chaotic Tent-map initialization specifically designed for mixed-type LoRA search space | Methodological |
| C4 | First systematic study of metaheuristic optimization for ViT + LoRA hyperparameter tuning | Application |
| C5 | Theoretical convergence analysis under Solis-Wets framework | Theoretical |
| C6 | Open-source Python library (under MIT license) for reproducibility | Reproducibility |

---

## 7. Target Journals (ranked by strategic fit)

| Tier | Journal | IF (~) | Quartile | Acceptance | Time-to-decision |
|---|---|---|---|---|---|
| 1st choice | Engineering Applications of Artificial Intelligence | 7.5 | Q1 | ~17% | 8–14 weeks |
| 2nd choice | Cluster Computing | 4.4 | Q1 | ~25% | 10–16 weeks |
| 3rd choice | Applied Soft Computing | 8.7 | Q1 | ~18% | 12–20 weeks |
| Stretch | Expert Systems with Applications | 7.5 | Q1 | ~15% | 14–24 weeks |
| Backup | Knowledge-Based Systems | 7.2 | Q1 | ~16% | 10–18 weeks |

**Strategic note:** Submit to *EAAI* first because (i) review time is shorter, (ii) it explicitly welcomes hybrid metaheuristic + DL applications, (iii) impact factor is comparable to ESWA but acceptance is slightly higher.

---

## 8. Timeline (4–5 months)

### Month 1 — Foundation (Weeks 1–4)

**Week 1–2:**
- Deep literature review (~80–100 papers): hybrid metaheuristics, DOA, CMA-ES, LoRA, ViT
- Identify and download all baseline implementations
- Set up reproducible computing environment (Conda, Docker optional)

**Week 3–4:**
- Implement DOA from scratch following Cluster Computing 2025 paper
- Validate DOA implementation on CEC-2022 against published results
- Integrate pycma for CMA-ES

### Month 2 — Algorithm development (Weeks 5–8)

**Week 5–6:**
- Implement chaotic Tent-map initialization
- Implement entropy and ruggedness estimators
- Implement adaptive phase-switching controller

**Week 7–8:**
- Validate AHD-CMA on CEC-2022 benchmark suite (30 functions × 10D, 30D)
- Compare against PSO, GWO, WOA, DE, CMA-ES, DOA standalone
- Statistical validation (Wilcoxon, Friedman)

### Month 3 — Computer Vision experiments (Weeks 9–12)

**Week 9:** CIFAR-100 experiments (ViT-B + DeiT-S × 14 baselines × 30 runs)
**Week 10:** Oxford Flowers-102 experiments
**Week 11:** Food-101 experiments
**Week 12:** DTD + cross-dataset analysis + ablation study CV side

### Month 4 — NLP experiments + writing (Weeks 13–16)

**Week 13:** GLUE experiments (SST-2, MRPC, RTE) with DistilBERT
**Week 14:** Cross-domain analysis + statistical tests
**Week 15:** Begin writing (Introduction, Related Work, Methodology)
**Week 16:** Continue writing (Experiments, Results, Discussion)

### Month 5 — Polishing & submission (Weeks 17–20)

**Week 17:** Internal review with co-authors
**Week 18:** Address feedback, finalize figures/tables
**Week 19:** GitHub repo cleanup, documentation, supplementary material
**Week 20:** Submit to *Engineering Applications of AI*

---

## 9. Risk Assessment & Mitigation

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| DOA reference implementation has bugs | Medium | High | Validate on CEC-2022 first; contact original authors if needed |
| GPU compute insufficient for all experiments | Medium | High | Use Colab Pro+ as backup; reduce ViT-B to DeiT-S; subsample Food-101 |
| Not enough novelty for Q1 (reviewer rejection) | Low | High | Strong ablation + theoretical analysis; alternative target = Q2 then resubmit |
| Reviewer demands comparison with even newer 2026 metaheuristics | High | Medium | Pre-emptively include ≥2 algorithms from 2025–2026 |
| LoRA fine-tune is too noisy → unstable fitness landscape | Medium | Medium | Use 3-seed average per evaluation; longer warmup |
| Plagiarism flags due to standard pseudocode templates | Low | High | Original wording, custom notation, full attribution |
| Co-author conflicts on authorship order | Low | Medium | Establish CRediT-based contribution agreement upfront |

---

## 10. Common Pitfalls to Avoid (Q1-specific)

Based on patterns observed in recently rejected manuscripts at *ESWA*, *KBS*, *ASOC*:

1. **Metaphor-overload naming** — Sörensen (2015) critique. Use neutral mathematical names where possible.
2. **Insufficient baselines** — must include ≥2 Bayesian methods (TPE, BOHB)
3. **Single dataset evaluation** — minimum 4 datasets across 2 domains
4. **No statistical tests** — Wilcoxon + Friedman are mandatory
5. **Cherry-picked seeds** — report mean ± std over ≥30 runs
6. **Code not public** — GitHub link required for ESWA/KBS
7. **Ignoring No-Free-Lunch** — devote one paragraph addressing NFL implications
8. **Weak related work** — include ≥80 references, ~30% from past 2 years
9. **Missing convergence analysis** — at minimum, empirical curves with confidence bands

---

## 11. Key References to Read (priority list)

### Core algorithms (must read)

1. **DOA** — Original Dhole Optimization paper (Cluster Computing, July 2025)
2. **CMA-ES** — Hansen, N. (2016). "The CMA Evolution Strategy: A Tutorial." arXiv:1604.00772
3. **LoRA** — Hu, E. J. et al. (2022). "LoRA: Low-Rank Adaptation of Large Language Models." ICLR
4. **ViT** — Dosovitskiy et al. (2021). "An Image is Worth 16x16 Words." ICLR
5. **PEFT survey** — Han, Z. et al. (2024). "Parameter-Efficient Fine-Tuning for Large Models: A Comprehensive Survey." TMLR

### Hybrid metaheuristic landscape

6. Dokeroglu, T. et al. (2025). "A survey on pioneering metaheuristic algorithms between 2019 and 2024." arXiv:2501.14769
7. Recent Advances in Optimization Methods for Machine Learning: A Systematic Review. *Mathematics* 13(13), 2210 (2025)
8. GEGO paper (arXiv:2601.14672, January 2026)
9. I-HAHO paper (Vol. 16, No. 10, 2025)
10. McDermott, J. (2019). "When and Why Metaheuristics Researchers Can Ignore No Free Lunch Theorems." arXiv:1906.03280

### Theoretical foundations

11. Solis, F.J., Wets, R.J.B. (1981). "Minimization by random search techniques." *Math. Operations Research* 6(1)
12. Bäck, T., Schwefel, H.-P. (1993). "An overview of evolutionary algorithms for parameter optimization." *Evol. Comput.* 1(1)
13. Weinberger, E. (1990). "Correlated and uncorrelated fitness landscapes."

### LoRA optimization adjacent work

14. AdaRankGrad (arXiv:2410.17881, December 2024)
15. LORENZA (arXiv:2502.19571, February 2025)
16. Sparse-Tuning (arXiv:2405.14700, December 2025)
17. ALaST — Adaptive Layer Selection (arXiv:2408.08670)

### Statistical methodology

18. Derrac, J. et al. (2011). "A practical tutorial on the use of nonparametric statistical tests as a methodology for comparing evolutionary and swarm intelligence algorithms." *Swarm Evol. Comput.* 1(1)

> Total recommended reading: ~80–100 papers. The 18 above are the **minimum core**.

---

## 12. Plan B (contingency)

If DOA implementation proves problematic or results are unconvincing after Month 2:

**Alternative algorithm candidates** (also under-explored):
- **Greater Cane Rat Algorithm (GCRA)** — Heliyon, 2024; few hybrid applications
- **Quokka Swarm Optimization (QSO)** — 2024; limited DL applications
- **Puma Optimizer (PO)** — 2024; some hybrids exist (POSC, SPO) but not with CMA-ES

**Alternative partner** (instead of CMA-ES):
- **xNES (Exponential Natural Evolution Strategy)** — even less used in DL hybrids than CMA-ES
- **Differential Evolution with adaptive mutation** — fallback if CMA-ES integration is too complex

**Alternative application** (if ViT + LoRA has issues):
- LoRA fine-tuning for medical image classification (HAM10000, ISIC)
- LoRA for domain adaptation in NLP
- Mixture-of-LoRAs hyperparameter selection

---

## 13. Authorship & Resource Plan

**Anticipated authorship:**
- 1st author (you): algorithm design, implementation, experiments, writing
- 2nd author (advisor / co-supervisor): conceptual guidance, theoretical analysis, paper review
- 3rd author (collaborator, optional): GPU resources, NLP experiments

**Resources required:**
- 1× RTX 4090 / RTX 3090 (≥6 weeks dedicated runtime)
- Estimated ~$200 in cloud GPU as overflow (Vast.ai or RunPod)
- Anthropic / OpenAI API credits ($50–100) for paper-writing assistance only
- $0 publication fee at *EAAI* (subscription model); ~$2,500 if open access (optional)

---

## 14. Appendix: Search-space encoding details

**Mixed-type variable handling:**

```
LoRA Hyperparameter Encoding (d = 11 dimensions)

x_1: rank r           ∈ [0, 1] → discrete {1, 2, 4, 8, 16, 32, 64}
x_2: alpha            ∈ [0, 1] → continuous [1, 256] (log-scale)
x_3: dropout          ∈ [0, 1] → continuous [0.0, 0.5]
x_4: lr               ∈ [0, 1] → continuous [1e-5, 1e-2] (log-scale)
x_5: lr_schedule      ∈ [0, 1] → categorical {cosine, linear, constant, poly}
x_6–x_11: target_modules (binary mask over {Q, K, V, O, FC1, FC2})
```

**Decoding function:**

```python
def decode_lora_config(x):
    r_options = [1, 2, 4, 8, 16, 32, 64]
    schedule_options = ['cosine', 'linear', 'constant', 'polynomial']
    target_module_options = ['q', 'k', 'v', 'o', 'fc1', 'fc2']
    
    config = {
        'r': r_options[int(x[0] * (len(r_options) - 1) + 0.5)],
        'alpha': 10 ** (np.log10(1) + x[1] * (np.log10(256) - np.log10(1))),
        'dropout': 0.0 + x[2] * 0.5,
        'lr': 10 ** (np.log10(1e-5) + x[3] * (np.log10(1e-2) - np.log10(1e-5))),
        'schedule': schedule_options[int(x[4] * (len(schedule_options) - 1) + 0.5)],
        'target_modules': [target_module_options[i] 
                           for i in range(6) if x[5 + i] > 0.5]
    }
    
    # Constraint: at least one target module must be active
    if not config['target_modules']:
        config['target_modules'] = ['q', 'v']  # fallback
    
    return config
```

---

## End of Proposal

*Document version 1.0 — ready for advisor discussion and iteration.*
*Recommended next steps: (1) discuss with advisor, (2) lock in author list, (3) book GPU time, (4) begin Month 1 literature review.*
