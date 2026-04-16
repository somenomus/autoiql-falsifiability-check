

The original IQL paper (Kostrikov et al., 2021) introduces τ and β in two separate sections without any analysis of their interaction. However, their shared mathematical structure makes independence an implicit and unjustified assumption.

Both parameters operate on the same intermediate quantity, the advantage:

$$A(s,a) = Q_\theta(s,a) - V_\psi(s)$$

- τ *creates* the advantage via the V-network loss:
$$L_V(\psi) = \mathbb{E}_{(s,a)\sim\mathcal{D}}\!\left[L_\tau^2\!\left(Q_\theta(s,a)-V_\psi(s)\right)\right]$$
- β *consumes* the advantage via the policy extraction loss:
$$L_\pi(\phi) = -\mathbb{E}_{(s,a)\sim\mathcal{D}}\!\left[\exp\!\left(\beta \cdot A(s,a)\right)\log\pi_\phi(a|s)\right]$$

This means β scales a distribution whose shape is directly determined by τ. Changing τ without adjusting β is, structurally, changing the input scale to the exponential without rescaling the exponent.

**The IQL paper itself provides the formal mechanism (Lemma 2):**

 *"For all s, τ₁ < τ₂ ⟹ V_τ₁(s) ≤ V_τ₂(s)"*

Since V(s) is a per-state scalar in A(s,a) = Q(s,a) − V(s), this lemma directly implies that increasing τ shifts A(s,a) downward by a state-dependent amount, reshaping the entire advantage distribution. τ and β are not independent: they are coupled through A.

**AWR (Peng et al., 2019) paper:** Advantage-Weighted Regression (AWR) manages exploding gradients by using a fixed temperature $\beta$ combined with heuristic weight clipping. However, a more principled statistical approach is to set $\beta = \sigma_A$ (the advantage standard deviation), which mathematically normalizes the advantages to unit variance before exponentiation. The proposal is the structural application of this scale normalization within IQL: because $\tau$ determines $\sigma_A$, $\beta$ should be dynamically determined by $\tau$ through $\sigma_A$. The original IQL paper uses $\beta=3.0$ universally at both $\tau=0.7$ and $\tau=0.9$. This implies $\sigma_A \approx 0.33$ in both regimes, an assumption that is never verified. 

**So, The idea:**

$$\tau \;\rightarrow\; V_\tau(s) \;\rightarrow\; \sigma_A = \text{std}(Q-V) \;\rightarrow\; \beta_{\text{auto}} = \frac{c}{\sigma_A}$$

The theoretical grounding for the σ_A growth step comes from the Law of Total Variance under fixed Q: as τ increases, the across-state variance of A(s,a) grows because V(s) becomes increasingly state-discriminative. This was the prediction to be validated.

---

## What I Ran to feasibility check

Full grid search on **hopper-medium-v2** and **walker2d-medium-v2**:

- τ ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 0.95} × β ∈ {0.5, 1.0, 3.0, 5.0, 10.0} = **60 runs total**
- Each run: IQL trained to 1M steps, σ_A and D4RL score recorded at convergence

---

## Results

### σ_A vs. τ

The hypothesis was 'σ_A (measured at convergence per τ level) grows monotonically with τ and plateaus at a saturation point τ\*. Beyond τ\*, further increases do not add discriminative signal; instead, the growth of σ_A is increasingly contaminated by Q-network overestimation error rather than genuine state-value spread.' 

 

| ![Plot A walker2d-medium-v2](plots/plot_A_sigma_vs_tau_walker2d-medium-v2.png) | ![Plot A hopper-medium-v2](plots/plot_A_sigma_vs_tau_hopper-medium-v2.png) |
| ----------------------------------------------- | --------------------------------------------- |
|                                                 |                                               |

What it shows:

Blue line (left axis): The spread of the advantage distribution (σ_A = std of Q−V) measured after training converges at each τ level.

Red dashed line (right axis): How much the Q-network is overestimating returns (mean Q minus actual Monte Carlo returns).

Fails on both environments.  σ_A is highest at τ=0.5, not lowest. The curve is roughly U-shaped; the opposite of the monotone growth predicted by the LTV decomposition. The warm-τ scheduler would stall at τ=0.5, never advancing.

### β*_grid vs. 1/σ_A

The question was 'Does β_auto = c/σ_A predict the optimal β from grid search? Is the relationship between β\*_grid and 1/σ_A linear across D4RL datasets?'

| ![Plot B hopper-medium-v2](plots/plot_B_beta_vs_inv_sigma_hopper-medium-v2.png) | ![Plot B walker2d-medium-v2](plots/plot_B_beta_vs_inv_sigma_walker2d-medium-v2.png) |
| -------------------------------------------------- | ---------------------------------------------------- |
|                                                    |                                                      |

So, If β_auto = c/σ_A is a good rule, then environments with higher σ_A should prefer lower β, and that preference should be consistent and linear. Also shows a green dotted line for "β = 1/σ_A exactly" and a red fitted line with an R² score.

What it  shows: The dots are scattered with no pattern. 1/σ_A barely moves (all values clustered between 0.27–0.80) while β*_grid jumps all over (0.5 to 10.0). R² is essentially 0. The β calibration rule doesn't hold.
So, Fails on both environments. β_auto = 1/σ_A predicts values in [0.27, 0.80] across all settings, while β*_grid ranges from 0.5 to 10.0 with no linear relationship to 1/σ_A. The worst case: walker2d at τ=0.7, β*_grid = 10.0 vs. β_auto = 0.39.

---

## Root Cause

Plot A was supposed to show a rising curve that tells us when to stop, Plot B was supposed to show a straight line that tells us what β to use. A and B don't show what we expected.

The τ–β coupling through A(s,a) is mathematically real (Lemma 2 confirms τ directly reshapes A). What failed was the specific theoretical model of *how* τ affects σ_A.

The LTV decomposition predicted σ_A growth because it was derived under **fixed Q**. In practice, Q co-evolves with τ during training. At low τ, V(s) is trained as a near-mean estimator, Q is unconstrained and develops high variance, inflating σ_A. At high τ, V(s) approaches the in-support maximum, and IQL's conservative Bellman targets compress Q values toward V, suppressing the very spread the theory predicts should grow. The Q co-evolution effect is not captured by the LTV derivation and dominates the empirical outcome.

Importantly, **the coupling insight itself is preserved**: the grid data confirms that different τ values have different optimal β (β*_grid is not constant across τ rows), consistent with the theoretical premise. What failed is the specific σ_A-based mechanism for *predicting* β from τ.

![Diagnostic sigma hat hopper-medium-v2](plots/diagnostic_sigma_hat_hopper-medium-v2.png)
![Diagnostic sigma hat walker2d-medium-v2](plots/diagnostic_sigma_hat_walker2d-medium-v2.png)
The coefficient of variation diagnostic (σ̂_A = σ_A / mean|Q|) also shows a U-shape on both environments. This rules out Q-scale compression as the cause. The U-shape is structural: at low τ, the relaxed conservatism of V allows Q to develop broader, more overestimated value estimates, inflating σ_A regardless of scale normalization. The main assumption that σ_A is a clean monotone signal of V-discriminativeness; does not hold when Q co-evolves with τ during training.

**Possible Expansion or direction? Any other algorithm?**

---
