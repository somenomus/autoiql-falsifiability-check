# AutoIQL Falsifiability Check

This repository documents a failed offline RL research project around AutoIQL: an attempt to eliminate IQL hyperparameter search by treating `tau` and `beta` as sequentially coupled through the advantage distribution.

> Status
>
> - Hypothesis falsified on `hopper-medium-v2` and `walker2d-medium-v2`.
> - The structural coupling `tau -> A -> beta` is real.
> - The proposed calibration signal `sigma_A = std(Q - V)` is not reliable in live IQL training because `Q` and `V` co-evolve.

## Core idea

IQL uses two sensitive hyperparameters:

- `tau` (expectile), which shapes the value estimate `V(s)`
- `beta` (weight temperature), which controls how aggressively the actor upweights high-advantage actions

Both act on the same intermediate quantity:

$$
A(s,a) = Q_\theta(s,a) - V_\psi(s)
$$

The original AutoIQL hypothesis was:

$$
tau \rightarrow V_tau(s) \rightarrow sigma_A = std(Q - V) \rightarrow beta_{auto} = \frac{c}{sigma_A}
$$

If `sigma_A` grew monotonically with `tau`, then IQL could, in principle:

1. warm-schedule `tau` until the advantage spread saturates,
2. set `beta` automatically from `sigma_A`, and
3. avoid flat post-hoc HPO over both hyperparameters.

Under a fixed `Q`, a Law of Total Variance argument suggested this should happen. This repository is the empirical falsifiability check for that claim.

## What was run

- Environments: `hopper-medium-v2`, `walker2d-medium-v2`
- Grid: `tau in {0.5, 0.6, 0.7, 0.8, 0.9, 0.95}` and `beta in {0.5, 1.0, 3.0, 5.0, 10.0}`
- Total runs: `2 x 6 x 5 = 60`
- Each run: IQL trained for `1,000,000` steps
- Stack: `d3rlpy`, `gymnasium`, `mujoco`, `torch`, `h5py`, `numpy`, `pandas`, `matplotlib`

For each configuration, the code records:

- final normalized D4RL score,
- `sigma_A = std(Q*(s,a) - V*(s))`,
- `beta*_grid` from the full grid,
- Q-overestimation: `mean(Q) - mean(Monte Carlo return)`.

## Main result

The project failed in the most useful way: it falsified the proposed `sigma_A`-based calibration mechanism while preserving the underlying structural insight that `tau` and `beta` are not independent.

| Environment | Best grid config | Best D4RL score | `beta_auto = 1/sigma_A` at best `tau` |
| --- | --- | ---: | ---: |
| `hopper-medium-v2` | `tau=0.5, beta=1.0` | `65.91` | `0.64` |
| `walker2d-medium-v2` | `tau=0.6, beta=5.0` | `82.27` | `0.36` |

The core mismatch is obvious in the table above: the best `beta` values are not even close to what `1/sigma_A` would predict.

## Key findings

1. `sigma_A` is not monotone in `tau`.
   On both environments, the `sigma_A` curve is U-shaped rather than increasing. The warm-`tau` scheduler would stall at `tau=0.5`.

2. `beta*_grid` is not a linear function of `1/sigma_A`.
   The fitted relationship has near-zero explanatory power, and the predicted `beta_auto` values sit in a narrow range while the actual optimal `beta` jumps from `0.5` to `10.0`.

3. Normalizing by Q-scale does not rescue the signal.
   The diagnostic `sigma_hat_A = sigma_A / mean(|Q|)` is also U-shaped, so the failure is not just due to raw Q magnitude.

4. The coupling insight survives.
   The best `beta` still changes across `tau` values, which means `tau` and `beta` are structurally linked. What failed is the specific claim that `sigma_A` can serve as a clean calibration bridge during live training.

## Representative plots

### Plot A: `sigma_A` vs `tau` with Q-overestimation overlay

<p align="center">
  <img src="plots/plot_A_sigma_vs_tau_hopper-medium-v2.png" width="49%" alt="Plot A hopper-medium-v2" />
  <img src="plots/plot_A_sigma_vs_tau_walker2d-medium-v2.png" width="49%" alt="Plot A walker2d-medium-v2" />
</p>

Expected outcome: monotone growth and eventual saturation.

Observed outcome: `sigma_A` is highest near low `tau`, then dips, then rises again. The empirical curve contradicts the fixed-`Q` theoretical picture.

### Plot B: `beta*_grid` vs `1/sigma_A`

<p align="center">
  <img src="plots/plot_B_beta_vs_inv_sigma_hopper-medium-v2.png" width="49%" alt="Plot B hopper-medium-v2" />
  <img src="plots/plot_B_beta_vs_inv_sigma_walker2d-medium-v2.png" width="49%" alt="Plot B walker2d-medium-v2" />
</p>

Expected outcome: a stable linear relationship supporting `beta_auto = c / sigma_A`.

Observed outcome: no meaningful linear trend. In the worst case, `walker2d-medium-v2` at `tau=0.7` prefers `beta=10.0`, while `beta_auto` predicts about `0.39`.

### Diagnostic: normalized spread `sigma_hat_A = sigma_A / mean(|Q|)`

<p align="center">
  <img src="plots/diagnostic_sigma_hat_hopper-medium-v2.png" width="49%" alt="sigma hat diagnostic hopper-medium-v2" />
  <img src="plots/diagnostic_sigma_hat_walker2d-medium-v2.png" width="49%" alt="sigma hat diagnostic walker2d-medium-v2" />
</p>

This rules out the simple explanation that raw Q-scale alone caused the failure.

## Why it failed

The theoretical argument that motivated AutoIQL assumed a fixed `Q`. The actual training loop does not.

In practice, `Q` and `V` co-evolve:

- At low `tau`, `V(s)` behaves like a near-mean estimator while `Q` remains relatively unconstrained and can develop broad, overestimated values. That inflates `sigma_A`.
- At high `tau`, `V(s)` moves toward the in-support maximum, while IQL's conservative targets compress `Q` toward `V`. That suppresses the spread the fixed-`Q` derivation expected to grow.

So the failure is not that `tau` and `beta` are unrelated. The failure is that `sigma_A` is not a stable, single-number summary of that relationship once deep value learning dynamics are allowed to interfere.

## Per-environment summaries

<details>
<summary><strong>hopper-medium-v2</strong></summary>

**Best grid config:** `tau=0.5, beta=1.0 -> D4RL Score = 65.91`

### `sigma_A` vs `tau`

| `tau` | `sigma_A` | `1/sigma_A` | `beta_auto (c=1)` |
| --- | ---: | ---: | ---: |
| `0.5` | `1.5699` | `0.6370` | `0.6370` |
| `0.6` | `1.3546` | `0.7382` | `0.7382` |
| `0.7` | `1.2644` | `0.7909` | `0.7909` |
| `0.8` | `1.2500` | `0.8000` | `0.8000` |
| `0.9` | `1.2701` | `0.7874` | `0.7874` |
| `0.95` | `1.3860` | `0.7215` | `0.7215` |

### Best `beta` per `tau`

| `tau` | `beta*_grid` | Best score | `beta_auto(c=1)` |
| --- | ---: | ---: | ---: |
| `0.5` | `1.0` | `65.91` | `0.64` |
| `0.6` | `3.0` | `54.15` | `0.74` |
| `0.7` | `0.5` | `53.68` | `0.79` |
| `0.8` | `1.0` | `57.98` | `0.80` |
| `0.9` | `3.0` | `61.09` | `0.79` |
| `0.95` | `1.0` | `55.20` | `0.72` |

</details>

<details>
<summary><strong>walker2d-medium-v2</strong></summary>

**Best grid config:** `tau=0.6, beta=5.0 -> D4RL Score = 82.27`

### `sigma_A` vs `tau`

| `tau` | `sigma_A` | `1/sigma_A` | `beta_auto (c=1)` |
| --- | ---: | ---: | ---: |
| `0.5` | `3.2591` | `0.3068` | `0.3068` |
| `0.6` | `2.8055` | `0.3564` | `0.3564` |
| `0.7` | `2.5641` | `0.3900` | `0.3900` |
| `0.8` | `2.6837` | `0.3726` | `0.3726` |
| `0.9` | `2.7814` | `0.3595` | `0.3595` |
| `0.95` | `3.6739` | `0.2722` | `0.2722` |

### Best `beta` per `tau`

| `tau` | `beta*_grid` | Best score | `beta_auto(c=1)` |
| --- | ---: | ---: | ---: |
| `0.5` | `5.0` | `81.16` | `0.31` |
| `0.6` | `5.0` | `82.27` | `0.36` |
| `0.7` | `10.0` | `81.92` | `0.39` |
| `0.8` | `0.5` | `78.44` | `0.37` |
| `0.9` | `1.0` | `69.91` | `0.36` |
| `0.95` | `0.5` | `62.85` | `0.27` |

</details>

## Repository layout

```text
falsifiability_check.py       # Train and evaluate one (env, tau, beta) IQL run
plot_falsifiability.py        # Aggregate grid results and generate Plot A/B/C + summary
diagnostic_sigma_hat.py       # Check whether Q-scale normalization rescues monotonicity
submit_all_falsifiability.sh  # Submit the full 60-job SLURM grid
check_progress.sh             # Check which runs have finished
jobs/run_single.sh            # Single SLURM job launcher
jobs/plot.sh                  # SLURM wrapper for the diagnostic plot
plots/                        # Report, summary, and generated figures
IQL-plan.md                   # Original project plan and later reframing notes
failed report.md              # Narrative write-up of why the idea failed
```

Local-only heavy artifacts such as `data/`, `results/`, `logs/`, `d3rlpy_logs/`, and `RWR/` are intentionally excluded from git.

## Reproducing the experiments

This project was run in a local conda environment named `autoiql`. There is no checked-in environment file yet, so recreate the stack manually with the packages used by the scripts:

- `python`
- `torch`
- `d3rlpy >= 2.8`
- `gymnasium`
- `mujoco`
- `h5py`
- `numpy`
- `pandas`
- `matplotlib`

The training script downloads the D4RL HDF5 datasets automatically if they are not already present in `data/`.

Run a single configuration:

```bash
python falsifiability_check.py --env hopper-medium-v2 --tau 0.7 --beta 3.0 --seed 0
```

Submit the full SLURM grid:

```bash
bash submit_all_falsifiability.sh
```

Check progress:

```bash
bash check_progress.sh
```

Generate summary plots:

```bash
python plot_falsifiability.py --results_dir results --output_dir plots
python diagnostic_sigma_hat.py
```

## Original materials

This README is the repo-facing rewrite of the original project plan and post-mortem documents:

- [IQL-plan.md](IQL-plan.md)
- [plots/report.md](plots/report.md)
- [plots/falsifiability_summary.md](plots/falsifiability_summary.md)
- [failed report.md](failed%20report.md)

The plan started as a new algorithm proposal. After the falsifiability check, it became an empirical analysis of why the proposal fails under realistic IQL training dynamics.

## Takeaway

If there is one useful conclusion from this project, it is this:

The problem was not assuming that `tau` and `beta` interact. The problem was assuming that a static end-of-training statistic like `sigma_A` could summarize that interaction cleanly in the presence of deep value-learning feedback.

That makes this repository more useful as a negative result and structural analysis than as an algorithm release.