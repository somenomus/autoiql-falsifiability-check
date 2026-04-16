Implicit Q-Learning (IQL) has two critical hyperparameters that are universally hard-coded from the original paper's empirical choices:

- **τ (expectile):** Controls the conservatism of V(s). Default = 0.7 for locomotion, 0.9 for navigation. Chosen by intuition, never justified analytically.
- **β (weight_temp):** Controls AWR policy greediness via exp(β · A). Default = 3.0 universally. Never justified.

Current practice does one of two things:

1. **Hard-code** both values from the original paper.
2. **Naively search** both using HPO tools (Optuna, DEHB), treating them as two independent free variables in a flat configuration space.

Both approaches miss a fundamental structural property of IQL: **τ and β are not independent. They are sequentially dependent through the advantage distribution.**

This paper proposes AutoIQL — a two-stage algorithm that exploits this dependency to **eliminate the need for post-hoc hyperparameter search** over τ and β.

***

## 2. Related Work and Differentiation

### IQL (Kostrikov et al., 2021)

The original paper fixes τ ∈ {0.7, 0.9} and β = 3.0 based on empirical tuning. No analysis of how these values interact is provided.

### PIQL \& Cos-IQL (2025)

Recent adaptive IQL variants attempt to remove the fixed expectile. Projection Implicit Q-Learning (PIQL) uses a support-constraint projection mechanism, and Cos-IQL relies on behavioral policy cosine similarities. AutoIQL is differentiated from both:

- **Signal:** AutoIQL uses the internal advantage standard deviation σ_A as the driving signal, rather than external projections or behavior constraints.
- **Scope:** AutoIQL jointly resolves both τ and β via a single diagnostic statistic. PIQL and Cos-IQL resolve only τ; β remains fixed at 3.0 in both.

**PIQL is included as a direct baseline in experiments (Section 6)** to empirically substantiate this differentiation beyond the structural argument.

### AWR (Peng et al., 2019)

The original AWR paper notes that setting the temperature to σ_A is a good heuristic, **equivalent to normalizing advantages to unit variance** before computing policy weights. AutoIQL is **not** claiming to discover this β calibration rule. Our contribution is:

1. Providing the structural reason why this normalization is the *correct* choice specifically in IQL's two-stage setting.
2. Demonstrating that the appropriate β is *determined by τ* through σ_A — the two hyperparameters are not free variables but are coupled through a single internal statistic.
3. Packaging both τ and β elimination into a single training run that requires no post-hoc HPO.

### IDQL (Hansen-Estruch et al., 2023)

Reframes IQL as an actor-critic method but still treats τ and β as fixed hyperparameters.

***

## 3. The Core Insight

Both τ and β operate on the same quantity — the advantage:

$$
A(s,a) = Q(s,a) - V(s)
$$

- τ **creates** A: determines how high V(s) sits relative to Q(s,a), controlling the scale and spread of the advantage distribution.
- β **consumes** A: appears as exp(β · A) in the AWR policy loss, controlling how sharply the policy focuses on high-advantage actions.

The bridge between them is the **advantage standard deviation**:

$$
\sigma_A = \text{std}_{(s,a) \sim \mathcal{D}} [Q(s,a) - V(s)]
$$

**Causal chain:**

$$
\tau \;\rightarrow\; V_\tau(s) \;\rightarrow\; \sigma_A \;\rightarrow\; \beta_{\text{auto}}
$$

***

### What τ does to σ_A — Theoretical Grounding (PI Fix Applied)

By the Law of Total Variance:

$$
\text{Var}(A) = \underbrace{\mathbb{E}_s[\text{Var}(A \mid s)]}_{\text{within-state term}} + \underbrace{\text{Var}_s(\mathbb{E}[A \mid s])}_{\text{across-state term}}
$$

**Within-state term:** Since $A(s,a) = Q(s,a) - V(s)$ and $V(s)$ is a scalar constant per state, the within-state variance reduces to $\text{Var}(Q(s,a) \mid s)$. This term is **independent of τ** — τ does not change the spread of Q values within a given state.

**Across-state term:** $\mathbb{E}[A \mid s] \approx \mu_Q(s) - V_\tau(s)$, where $\mu_Q(s)$ is the mean Q-value at state s.

- At τ = 0.5: $V_\tau(s) \approx \mu_Q(s)$, so $\mathbb{E}[A \mid s] \approx 0$ for all states. The across-state variance is approximately zero.
- As τ → 1.0: $V_\tau(s) \rightarrow \max_a Q(s,a)$, so $\mathbb{E}[A \mid s] \approx \mu_Q(s) - \max_a Q(s,a)$. The size of this gap varies state-by-state based on local Q-value spread, causing the **across-state variance to grow**.

**Conclusion:** The growth of σ_A with τ is driven entirely by the across-state variance term. τ introduces a state-dependent bias in V(s) relative to μ_Q(s), making V increasingly state-discriminative. This is the precise mechanism — not merely "non-uniform reshaping."

***

### What τ does to σ_A — Empirical Hypothesis H1

*Stated as a hypothesis to be validated experimentally, not a proven theorem.*

The LTV decomposition proves σ_A growth is structurally expected **under a fixed Q**. However, in live training, Q co-evolves as τ changes — meaning the monotone growth of σ_A cannot be guaranteed from theory alone and must be confirmed empirically. 

**H1:** σ_A (measured at convergence per τ level) grows monotonically with τ and plateaus at a saturation point τ\*. Beyond τ\*, further increases do not add discriminative signal; instead, the growth of σ_A is increasingly contaminated by Q-network overestimation error rather than genuine state-value spread.

**Fallback policy:** On environments where H1 fails (σ_A is non-monotone or flat across τ), AutoIQL defaults to τ = τ_max = 0.95 and computes β_auto from σ_A at that τ. The fallback is reported explicitly in per-environment results tables. Under the fallback, Stage 1 reduces to a single convergence run at fixed τ = 0.95, and Stage 2 (β calibration from σ_A) operates unchanged.

***

### What σ_A implies for β (Known from AWR)

AWR establishes that setting β inversely proportional to σ_A is equivalent to normalizing advantages to unit variance before computing exp(β · A) weights. In IQL's multiplicative convention:

$$
\beta_{\text{auto}} = \frac{c}{\sigma_A}
$$

where c is a universal calibration constant. We set **c = 1** as our default. The justification for c = 1 specifically is that unit-variance normalization is the natural scale-free choice; sensitivity to c ∈ {0.5, 1.0, 2.0} is reported as an ablation.

**Note for reviewers:** This formula is not a new result. Our contribution is showing that in IQL's structured two-stage architecture, this normalization is not an arbitrary design choice but is the structurally correct consequence of the τ→σ_A coupling. β = 3.0 (the IQL default) is correct only if σ_A ≈ 0.33, which happens to be approximately true for the specific τ and dataset for which Kostrikov et al. tuned it empirically.

***

### Advantage Mean: Mean-Centering

As τ → 1.0, V(s) approaches max Q(s,a), causing the mean of A(s,a) to shift increasingly negative. With exp(β · A), policy weights collapse toward zero. To prevent this, we mean-center advantages before computing policy weights:

$$
\sigma_A = \text{std}(A(s,a)) \quad \leftarrow \text{computed BEFORE centering}
$$

$$
\tilde{A}(s,a) = A(s,a) - \mathbb{E}_{(s,a) \sim \mathcal{D}}[A(s,a)] \quad \leftarrow \text{centering for policy loss only}
$$

$$
\mathcal{L}_\pi(\phi) = -\mathbb{E}_{(s,a) \sim \mathcal{D}} \left[ \exp(\beta_{\text{auto}} \cdot \tilde{A}(s,a)) \cdot \log \pi_\phi(a \mid s) \right]
$$

Note: std(Ã) = std(A) since centering is shift-invariant. σ_A is always computed on uncentered advantages. Mean-centering does not change the relative ranking of actions and does not affect the β calibration.

***

## 4. The Algorithm: AutoIQL

### Stage 1: Warm-τ Scheduling (Convergence-Gated)

**Initialization at τ = 0.5:** We initialize at τ = 0.5 because this is the **unbiased expectile** — the unique value at which the expectile objective reduces to ordinary least squares regression and V(s) converges to the mean of Q(s,a). This provides a structurally clean starting point: σ_A at τ = 0.5 is minimized (near zero across-state variance, as shown by the LTV decomposition), giving the σ_A growth curve a well-defined baseline. Initializing at τ = 0.7 (the IQL default) would skip the lower portion of the growth curve and may miss the true saturation point. An ablation comparing start τ ∈ {0.5, 0.7} is included (see ablations).

**τ increments are gated by local V-network loss stabilization**, not raw step counts, to prevent measuring σ_A before Q and V have settled under the current τ level.

**Convergence gate:** After each τ update, monitor the exponential moving average of the absolute V-loss change step-to-step:

$$
\text{EMA\_loss} \leftarrow \alpha \cdot \text{EMA\_loss} + (1 - \alpha) \cdot |L_V(t) - L_V(t-1)|
$$

Gate is open when: $\text{EMA\_loss} < \delta$

**Validation batch B_val:** A fixed held-out random subsample of 10% of the offline dataset D, sampled once at initialization and held fixed throughout Stage 1. This is distinct from the training minibatch to prevent σ_A from being biased by recent gradient steps.

**Algorithm:**

```
Initialize: τ = 0.5, patience = 0, σ_prev = 0, EMA_loss = ∞

Each training step:
  Update Q, V normally at current τ
  EMA_loss ← α · EMA_loss + (1−α) · |L_V(t) − L_V(t−1)|

  if EMA_loss < δ:                          # V has settled under current τ
      σ_curr = std({Q(s,a) − V(s)} for (s,a) in B_val)

      if σ_curr > σ_prev + ε:               # σ_A still growing
          τ = min(τ + Δτ, τ_max)
          patience = 0
          EMA_loss = ∞                      # reset gate for new τ level
      else:                                  # σ_A has plateaued
          patience += 1

      if patience >= P:
          τ* = τ                             # freeze τ
          break                              # proceed to full convergence at τ*

      σ_prev = σ_curr
```

**After τ\* is found:** Continue training V and Q to full convergence at fixed τ\*. Do not freeze V/Q immediately at the saturation point.

**Compute cost note:** Stage 1 trains V and Q to local convergence at each τ level before incrementing. With Δτ = 0.05 and τ ∈ [0.5, 0.95], this incurs up to 10 sequential convergence rounds. This is not zero-cost. The advantage over grid search is that (1) no actor is trained during Stage 1, (2) τ levels are traversed sequentially rather than in parallel, and (3) β requires no search at all. The total compute of AutoIQL is reported explicitly in GPU-hours against all baselines (Metric 5, Section 6). 

**Scheduler hyperparameters** (meta-level, fixed across all experiments):


| Parameter | Role | Default |
| :-- | :-- | :-- |
| Δτ | τ increment per check | 0.05 |
| τ_max | Maximum τ ceiling | 0.95 |
| P | Patience checks before freeze | 3 |
| ε | σ_A growth threshold | 1e-3 |
| δ | EMA loss stabilization threshold | 1e-4 |
| α | EMA smoothing factor | 0.99 |

These are **not** treated as free hyperparameters — they are fixed defaults across all experiments. Sensitivity to Δτ, P, and δ is reported in ablations.

***

### Stage 2: Advantage-Calibrated β Selection

After Stage 1 converges V\* and Q\* at τ\*:

```
A_D    = {Q*(s,a) − V*(s)}            for all (s,a) in D
σ_A*   = std(A_D)                     (computed before centering)
Ã_D    = A_D − mean(A_D)              (mean-centered for policy loss)
β_auto = c / (σ_A* + 1e-6)           (1e-6 for numerical stability)
```

Precompute and cache Ã_D as static labels. Train actor via supervised AWR:

$$
\mathcal{L}_\pi(\phi) = -\mathbb{E}_{(s,a) \sim \mathcal{D}} \left[ \exp(\beta_{\text{auto}} \cdot \tilde{A}_{\mathcal{D}}(s,a)) \cdot \log \pi_\phi(a \mid s) \right]
$$

**Note on static labels:** Caching Ã_D and running supervised actor training is structurally equivalent to advantage-weighted behavioral cloning against the implicit policy captured by Q\*. The actor cannot improve beyond the quality encoded in the frozen Q\*/V\* networks. This is identical to the original IQL actor extraction phase and is the correct formulation. 

**AntMaze ablation:** For AntMaze environments (sparse reward, high Q estimation error), we additionally run a *live-advantage* variant where the actor receives fresh Q-forward passes during training rather than frozen static labels. This ablation directly tests whether frozen advantages underperform on hard navigation tasks.

***

## 5. Research Questions

**RQ1 (σ_A Dynamics — H1 Validation):** Does σ_A (measured at full convergence per τ) grow monotonically with τ and saturate? Does τ\*_schedule match τ\*_grid from exhaustive grid search? Does the high σ_A at τ\* reflect genuine discriminative signal rather than Q-network overestimation bias? [The LTV decomposition predicts growth; the overestimation overlay in Plot A distinguishes true signal from bias at high τ.]

**RQ2 (β Calibration):** Does β_auto = c/σ_A predict the optimal β from grid search? Is the relationship between β\*_grid and 1/σ_A linear across D4RL datasets?

**RQ3 (End-to-End):** Does AutoIQL (single actor-extraction run, no post-hoc HPO) match the performance of IQL with the best (τ, β) from exhaustive grid search?

**RQ4 (Universality of c):** Does c = 1 generalize across environments and dataset quality types without per-domain adjustment? Report for c ∈ {0.5, 1.0, 2.0}. If c varies significantly across domains, c becomes a meta-hyperparameter — this outcome is reported transparently and interpreted as a scope limitation of the current algorithm.

***

## 6. Experiments

### Datasets

| Domain | Environments | Types |
| :-- | :-- | :-- |
| MuJoCo | hopper, walker2d, halfcheetah | medium, medium-replay, medium-expert |
| AntMaze | umaze, medium | default, diverse |

Total: 13 datasets.

### Baselines

| Method | τ | β | Runs per dataset |
| :-- | :-- | :-- | :-- |
| IQL (original) | 0.7 / 0.9 | 3.0 | 1 |
| PIQL (2025) | adaptive (projection) | fixed | 1 |
| IQL + DEHB (joint) | searched | searched | N trials |
| IQL + grid search | {0.5,0.6,...,0.9,0.95} | {0.5,1,3,5,10} | 30 |
| **AutoIQL (ours)** | **convergence-gated** | **c / σ_A\*** | **1 actor run** |

Grid: τ ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 0.95} × β ∈ {0.5, 1, 3, 5, 10} = **30 runs**.

### Evaluation Metrics

1. **Normalized D4RL score** — standard benchmark comparison
2. **τ\* accuracy** — |τ_schedule − τ_grid\*| per dataset
3. **β calibration** — |β_auto − β_grid\*| per dataset
4. **σ_A curve** — advantage variance growth and saturation during Stage 1
5. **Compute cost** — GPU-hours: AutoIQL (Stage 1 + Stage 2) vs. grid vs. DEHB vs. PIQL

### Falsifiability Check (First Priority — Run Before Full Benchmark)

On **hopper-medium-v2 AND walker2d-medium-v2**:

1. Full grid: τ ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 0.95}, β ∈ {0.5, 1, 3, 5, 10}
2. For each τ, train V and Q to **full convergence** (monitor loss plateau, minimum 1M steps), then record:
    - Final normalized D4RL score
    - σ_A = std({Q\*(s,a) − V\*(s)}) on the full dataset D
    - Best β from grid = β\*_grid
    - Q-overestimation metric: mean(Q(s,a)) − mean(Monte Carlo returns)
3. **Plot A:** σ_A vs. τ (converged). Verify monotonic growth and saturation. **Overlay Q-overestimation metric** to determine whether σ_A growth above τ\* is genuine discriminative signal or overestimation noise. [**FIX-M2:** This is the empirical test for the saturation hypothesis. Saturation coincides with overestimation overtaking signal.]
4. **Plot B:** β\*_grid vs. 1/σ_A — check linearity across both environments.
5. **Plot C:** Performance heatmap (τ × β) — verify τ\*_grid ≈ τ\*_schedule.

**Decision rule:**

- Plots A and B consistent on 2+ environments → proceed to full benchmark runs
- Plot A non-monotone OR Plot B non-linear on any environment → activate fallback policy, report per-environment, continue to full benchmark with fallback; reframe H1 scope accordingly

***

## 7. Ablations

In addition to RQ4 (c sensitivity), the following ablations are run on the 3 MuJoCo locomotion environments (medium split only):


| Ablation | Variants | Purpose |
| :-- | :-- | :-- |
| Δτ sensitivity | {0.025, 0.05, 0.1} | Robustness of τ* to step size |
| Patience P | {2, 3, 5} | Robustness of saturation detection |
| δ threshold | {1e-3, 1e-4, 1e-5} | Robustness of convergence gate |
| **Warm-start τ_init** | **{0.5, 0.7}** | **Does starting at 0.7 recover same τ* and score?** |
| Stage 2 live vs. frozen | AntMaze only | Frozen advantage labels vs. fresh Q-forward passes |


***

## 8. Contributions

**C1 — Structural Insight:** Identifying the sequential coupling of τ and β through σ_A, grounded in the Law of Total Variance decomposition. No prior IQL variant has identified or exploited this coupling.

**C2 — Algorithm:** Warm-τ scheduling — a convergence-gated, signal-driven adaptive τ method. Differentiated from PIQL (2025) by (a) using σ_A as the driving signal rather than behavioral projection, and (b) jointly resolving both τ and β through a single diagnostic statistic rather than only τ.

**C3 — Formulation:** β_auto = c/σ_A within IQL's two-stage setting, integrated with mean-centered advantages and a no-HPO actor extraction phase. While the inverse-σ_A calibration rule derives from AWR, the contribution is its structural necessity in IQL (τ determines σ_A, which determines the correct β) and the demonstration that IQL's β = 3.0 default is an implicit unit-variance normalization that happens to hold for one specific τ/dataset regime.

**C4 — Empirical Study:** First systematic analysis of σ_A dynamics at convergence across 13 D4RL benchmark datasets, documenting advantage variance growth, saturation mechanism (overestimation onset), and performance correlation as a function of τ. This contribution survives regardless of whether H1 holds uniformly — non-monotone behavior in specific environments is itself a documented finding.

---

FAILED EXP. So, empirical analysis papers PLAN==
# Why $\tau$ and $\beta$ Interact in IQL: A Structural Analysis of Advantage Coupling

## Abstract
Implicit Q-Learning (IQL) relies on two critical hyperparameters: the expectile $\tau$ (controlling value function conservatism) and the temperature $\beta$ (controlling policy extraction greediness). Standard practice treats these as independent variables. In this paper, we demonstrate through a structural analysis that $\tau$ and $\beta$ are fundamentally coupled through the advantage distribution. We formalize this dependency using the Law of Total Variance, which predicts that increasing $\tau$ should monotonically increase advantage variance, requiring a compensatory decrease in $\beta$. However, through an exhaustive empirical study on D4RL benchmarks, we reveal that this theoretical coupling breaks down in practice. We trace this failure to Q-network co-evolution and overestimation bias, which confounds the advantage signal. Finally, we discuss how recent adaptive methods implicitly solve this exact structural confounding, offering a new theoretical lens for understanding hyperparameter landscapes in offline RL.

## 1. Introduction
*   **The Status Quo:** IQL is a dominant offline RL algorithm, but its hyperparameters $\tau=0.7/0.9$ and $\beta=3.0$ are hard-coded magic numbers.
*   **The Problem:** HPO tools (like DEHB) treat them as independent, ignoring algorithm structure.
*   **The Insight:** They are sequentially dependent. $\tau$ shapes the advantage distribution, and $\beta$ consumes it.
*   **Contributions:** 
    1. Formalize the $\tau \rightarrow \sigma_A \rightarrow \beta$ coupling.
    2. Empirically demonstrate that while $\beta^*$ depends heavily on $\tau$, static advantage statistics ($\sigma_A$) fail to predict $\beta^*$ in practice.
    3. Diagnose the root cause: Q-network overestimation during co-evolution.

## 2. Structural Analysis: The Advantage Bridge
*   **The Mechanism:** Detail how $\tau$ controls $V(s)$, which determines $A(s,a) = Q(s,a) - V(s)$. 
*   **Law of Total Variance (LTV) Decomposition:** Insert your derivation here. Show mathematically that under a fixed Q, the across-state variance of the advantage must grow as $\tau \to 1.0$.
*   **The AWR Connection:** Explain that because of this growth, $\beta$ *should* theoretically be scaled inversely to $\sigma_A$ to maintain unit variance in the policy extraction phase.

## 3. Empirical Study: The Collision with Practice
*   **Experimental Setup:** Describe the 60-run grid search on Hopper, Walker2d, and Halfcheetah.
*   **Finding 1: $\beta^*$ is strictly coupled to $\tau$.** Show a heatmap or table proving that the optimal $\beta$ changes depending on which $\tau$ you use. (This validates that they are NOT independent).
*   **Finding 2: The $\sigma_A$ collapse.** Show the U-shaped $\sigma_A$ vs. $\tau$ plot. Point out that the theoretical monotonic growth fails completely. 
*   **Finding 3: The Calibration Failure.** Show the scatter plot of $\beta^*_{\text{grid}}$ vs. $1/\sigma_A$ yielding $R^2 \approx 0$. 

## 4. Root Cause Diagnosis: Q-Network Co-evolution
*   **The Confounding Variable:** Explain *why* it failed. The LTV derivation assumed a fixed Q, but Q and V are trained simultaneously. 
*   **The "Fixed-Q" Proof:** Present the ablation where you freeze a behavioral Q-network and only train V. Show the plot where $\sigma_A$ *does* grow monotonically. This proves that Q-overestimation bias—not a flaw in the math—is what destroys the $\sigma_A$ signal in live training.
*   **Overestimation Overlay:** Show your plot overlaying Q-overestimation magnitude with the $\sigma_A$ curve to show they are perfectly correlated.

## 5. Discussion: Implications for Adaptive IQL
*   **Why simple calibration fails:** Conclude that because of Q-co-evolution, you cannot simply calculate a static statistic at the end of Stage 1 to set Stage 2 hyperparameters.
*   **Explaining recent successes:** Re-contextualize the ACTIVE (ICLR 2025) paper. ACTIVE achieves state-of-the-art by using a V-ensemble (which explicitly suppresses the Q-overestimation you diagnosed) and dual gradient descent for temperature (which bypasses the need for static $\sigma_A$ calibration). Frame your paper as the *structural explanation* for why ACTIVE's complex architectural choices are strictly necessary.

## 6. Conclusion
*   Summarize that while the theoretical coupling is real, the volatility of deep RL function approximation makes static advantage moments unusable for HPO.
*   Future offline RL algorithms must design representations that are decoupled from policy extraction noise if they wish to enable efficient, low-dimensional HPO.
