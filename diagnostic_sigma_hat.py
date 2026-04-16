"""
PI Diagnostic: σ̂_A = σ_A / mean(|Q|) — normalized advantage spread
====================================================================
Reads existing arrays.npz files (already saved by falsifiability_check.py).
No rerun needed.

Checks whether normalizing σ_A by Q-scale recovers monotone behaviour
that raw σ_A failed to show.

Usage:
  python diagnostic_sigma_hat.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ENVS   = ["hopper-medium-v2", "walker2d-medium-v2"]
TAUS   = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
BETAS  = [0.5, 1.0, 3.0, 5.0, 10.0]
SEED   = 0
RESULTS_DIR = "results"
PLOTS_DIR   = "plots"

os.makedirs(PLOTS_DIR, exist_ok=True)


def load_arrays(env_name, tau, beta, seed=0):
    run_name = f"{env_name}_tau{tau}_beta{beta}_seed{seed}"
    path = os.path.join(RESULTS_DIR, env_name, run_name, "arrays.npz")
    if not os.path.exists(path):
        return None
    return np.load(path)


def compute_sigma_hat(arrays):
    """σ̂_A = std(A) / mean(|Q|)  — PI's proposed normalized signal."""
    q = arrays["q_values"]
    a = arrays["advantages"]
    sigma_a    = float(np.std(a))
    mean_abs_q = float(np.mean(np.abs(q)))
    sigma_hat  = sigma_a / (mean_abs_q + 1e-6)
    return sigma_a, mean_abs_q, sigma_hat


print("=" * 60)
print("PI Diagnostic: σ̂_A = σ_A / mean(|Q|)")
print("=" * 60)

for env_name in ENVS:
    print(f"\n{'─'*50}")
    print(f"Environment: {env_name}")
    print(f"{'─'*50}")
    print(f"  τ     | σ_A    | mean|Q| | σ̂_A   | monotone?")
    print(f"  ------|--------|---------|--------|----------")

    rows = []
    for tau in TAUS:
        # Average across betas (sigma_A depends on tau through V, beta only affects actor)
        sigma_as, mean_abs_qs, sigma_hats = [], [], []
        for beta in BETAS:
            arr = load_arrays(env_name, tau, beta, SEED)
            if arr is None:
                continue
            sa, mq, sh = compute_sigma_hat(arr)
            sigma_as.append(sa)
            mean_abs_qs.append(mq)
            sigma_hats.append(sh)

        if not sigma_hats:
            print(f"  {tau:<6}  MISSING")
            continue

        sa  = float(np.mean(sigma_as))
        mq  = float(np.mean(mean_abs_qs))
        sh  = float(np.mean(sigma_hats))
        rows.append((tau, sa, mq, sh))
        print(f"  {tau:<6} | {sa:.4f} | {mq:>7.3f} | {sh:.4f} |")

    if len(rows) < 2:
        continue

    sigma_hats_list = [r[3] for r in rows]
    is_monotone = all(
        sigma_hats_list[i] <= sigma_hats_list[i+1] + 1e-4
        for i in range(len(sigma_hats_list) - 1)
    )
    print(f"\n  σ̂_A monotonically increasing: {is_monotone}")
    if is_monotone:
        print("  ✓ PASS — normalization recovers monotone signal. Stage 1 fixable.")
    else:
        print("  ✗ FAIL — U-shape persists after normalization. Scale is not the cause.")

    # ── Plot ──
    taus_plot   = [r[0] for r in rows]
    sa_vals     = [r[1] for r in rows]
    sh_vals     = [r[3] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"PI Diagnostic: σ_A vs σ̂_A — {env_name}", fontsize=13)

    axes[0].plot(taus_plot, sa_vals, "o-", color="tab:blue", linewidth=2, markersize=8)
    axes[0].set_title("Raw σ_A (original)", fontsize=11)
    axes[0].set_xlabel("τ"); axes[0].set_ylabel("σ_A")
    axes[0].grid(True, alpha=0.3)
    for x, y in zip(taus_plot, sa_vals):
        axes[0].annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), fontsize=8, ha="center")

    color = "tab:green" if is_monotone else "tab:red"
    axes[1].plot(taus_plot, sh_vals, "s-", color=color, linewidth=2, markersize=8)
    axes[1].set_title(f"σ̂_A = σ_A / mean|Q|  [{'PASS' if is_monotone else 'FAIL'}]", fontsize=11)
    axes[1].set_xlabel("τ"); axes[1].set_ylabel("σ̂_A")
    axes[1].grid(True, alpha=0.3)
    for x, y in zip(taus_plot, sh_vals):
        axes[1].annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 8), fontsize=8, ha="center")

    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, f"diagnostic_sigma_hat_{env_name}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved: {out}")

print("\n" + "=" * 60)
print("Done. Check plots/ for side-by-side comparison.")
print("=" * 60)
