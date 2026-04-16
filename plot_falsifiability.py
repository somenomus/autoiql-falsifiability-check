"""
AutoIQL Falsifiability Check — Aggregation & Plotting
======================================================
Collects results from all (tau, beta) grid runs and generates:
  Plot A: sigma_A vs tau (with Q-overestimation overlay)
  Plot B: beta*_grid vs 1/sigma_A (linearity check)
  Plot C: Performance heatmap (tau x beta)

Usage:
  python plot_falsifiability.py --results_dir results --envs hopper-medium-v2 walker2d-medium-v2
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd


TAU_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
BETA_GRID = [0.5, 1.0, 3.0, 5.0, 10.0]


def load_all_results(results_dir: str, env_name: str, seed: int = 0) -> pd.DataFrame:
    """Load all grid search results for one environment."""
    rows = []
    for tau in TAU_GRID:
        for beta in BETA_GRID:
            run_name = f"{env_name}_tau{tau}_beta{beta}_seed{seed}"
            result_file = os.path.join(results_dir, env_name, run_name, "results.json")
            
            if os.path.exists(result_file):
                with open(result_file, "r") as f:
                    data = json.load(f)
                rows.append(data)
            else:
                print(f"  WARNING: Missing {result_file}")
    
    if not rows:
        print(f"  No results found for {env_name}")
        return pd.DataFrame()
    
    df = pd.DataFrame(rows)
    print(f"  Loaded {len(df)}/{len(TAU_GRID)*len(BETA_GRID)} results for {env_name}")
    return df


def plot_a_sigma_vs_tau(df: pd.DataFrame, env_name: str, out_dir: str):
    """
    Plot A: sigma_A vs tau (converged), with Q-overestimation overlay.
    For each tau, take the sigma_A averaged across betas (since sigma_A
    only depends on tau through V, not on beta which only affects the actor).
    """
    fig, ax1 = plt.subplots(figsize=(8, 5))
    
    # sigma_A vs tau (averaged across betas)
    sigma_by_tau = df.groupby("tau").agg(
        sigma_a_mean=("sigma_a", "mean"),
        sigma_a_std=("sigma_a", "std"),
        q_overest_mean=("q_overestimation", "mean"),
        q_overest_std=("q_overestimation", "std"),
    ).reset_index()
    
    color_sigma = "tab:blue"
    ax1.set_xlabel("τ (expectile)", fontsize=12)
    ax1.set_ylabel("σ_A (advantage std)", color=color_sigma, fontsize=12)
    ax1.errorbar(
        sigma_by_tau["tau"], sigma_by_tau["sigma_a_mean"],
        yerr=sigma_by_tau["sigma_a_std"],
        color=color_sigma, marker="o", linewidth=2, markersize=8,
        capsize=4, label="σ_A"
    )
    ax1.tick_params(axis="y", labelcolor=color_sigma)
    
    # Q-overestimation overlay
    ax2 = ax1.twinx()
    color_q = "tab:red"
    ax2.set_ylabel("Q-overestimation", color=color_q, fontsize=12)
    ax2.errorbar(
        sigma_by_tau["tau"], sigma_by_tau["q_overest_mean"],
        yerr=sigma_by_tau["q_overest_std"],
        color=color_q, marker="s", linewidth=2, markersize=8,
        linestyle="--", capsize=4, label="Q-overest"
    )
    ax2.tick_params(axis="y", labelcolor=color_q)
    
    fig.suptitle(f"Plot A: σ_A and Q-Overestimation vs τ\n{env_name}", fontsize=13)
    
    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()
    
    path = os.path.join(out_dir, f"plot_A_sigma_vs_tau_{env_name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")
    
    # Check monotonicity
    sigmas = sigma_by_tau["sigma_a_mean"].values
    is_monotone = all(sigmas[i] <= sigmas[i+1] + 1e-6 for i in range(len(sigmas)-1))
    print(f"  σ_A monotonically increasing: {is_monotone}")
    print(f"  σ_A values: {dict(zip(sigma_by_tau['tau'], sigmas))}")
    
    return sigma_by_tau


def plot_b_beta_vs_inv_sigma(df: pd.DataFrame, env_name: str, out_dir: str, sigma_by_tau: pd.DataFrame):
    """
    Plot B: beta*_grid vs 1/sigma_A — check linearity.
    For each tau level, find the best beta and plot against 1/sigma_A at that tau.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # For each tau, find best beta (highest D4RL score)
    best_betas = []
    for tau in TAU_GRID:
        tau_df = df[df["tau"] == tau]
        if len(tau_df) == 0:
            continue
        best_row = tau_df.loc[tau_df["mean_d4rl_score"].idxmax()]
        sigma_row = sigma_by_tau[sigma_by_tau["tau"] == tau]
        if len(sigma_row) == 0:
            continue
        sigma_a = sigma_row["sigma_a_mean"].values[0]
        best_betas.append({
            "tau": tau,
            "beta_star": best_row["beta"],
            "score": best_row["mean_d4rl_score"],
            "sigma_a": sigma_a,
            "inv_sigma_a": 1.0 / (sigma_a + 1e-6),
        })
    
    if not best_betas:
        print(f"  No data for Plot B")
        return
    
    bb_df = pd.DataFrame(best_betas)
    
    ax.scatter(bb_df["inv_sigma_a"], bb_df["beta_star"], s=100, c="tab:blue", zorder=5)
    
    # Annotate with tau values
    for _, row in bb_df.iterrows():
        ax.annotate(f"τ={row['tau']}", (row["inv_sigma_a"], row["beta_star"]),
                     textcoords="offset points", xytext=(8, 5), fontsize=9)
    
    # Fit linear regression
    from numpy.polynomial.polynomial import polyfit
    coeffs = polyfit(bb_df["inv_sigma_a"], bb_df["beta_star"], 1)
    x_fit = np.linspace(bb_df["inv_sigma_a"].min() * 0.9, bb_df["inv_sigma_a"].max() * 1.1, 100)
    y_fit = coeffs[0] + coeffs[1] * x_fit
    ax.plot(x_fit, y_fit, "r--", alpha=0.7, label=f"Linear fit: β* = {coeffs[1]:.2f}/σ_A + {coeffs[0]:.2f}")
    
    # Also plot β_auto = c/σ_A line (c=1)
    ax.plot(x_fit, x_fit, "g:", alpha=0.7, linewidth=2, label="β_auto = 1/σ_A (c=1)")
    
    # R² value
    from numpy import corrcoef
    r = corrcoef(bb_df["inv_sigma_a"], bb_df["beta_star"])[0, 1]
    r_squared = r ** 2
    
    ax.set_xlabel("1/σ_A", fontsize=12)
    ax.set_ylabel("β*_grid (best β from grid search)", fontsize=12)
    ax.set_title(f"Plot B: β*_grid vs 1/σ_A — Linearity Check\n{env_name} (R²={r_squared:.3f})", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    
    path = os.path.join(out_dir, f"plot_B_beta_vs_inv_sigma_{env_name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")
    print(f"  R² = {r_squared:.4f}")
    print(f"  Best betas: {dict(zip(bb_df['tau'], bb_df['beta_star']))}")


def plot_c_performance_heatmap(df: pd.DataFrame, env_name: str, out_dir: str):
    """
    Plot C: Performance heatmap (tau x beta).
    """
    fig, ax = plt.subplots(figsize=(9, 6))
    
    # Create heatmap matrix
    score_matrix = np.full((len(TAU_GRID), len(BETA_GRID)), np.nan)
    
    for i, tau in enumerate(TAU_GRID):
        for j, beta in enumerate(BETA_GRID):
            row = df[(df["tau"] == tau) & (df["beta"] == beta)]
            if len(row) > 0:
                score_matrix[i, j] = row["mean_d4rl_score"].values[0]
    
    # Find best cell
    best_idx = np.unravel_index(np.nanargmax(score_matrix), score_matrix.shape)
    best_tau = TAU_GRID[best_idx[0]]
    best_beta = BETA_GRID[best_idx[1]]
    best_score = score_matrix[best_idx]
    
    im = ax.imshow(score_matrix, cmap="RdYlGn", aspect="auto", origin="lower")
    
    # Add text annotations
    for i in range(len(TAU_GRID)):
        for j in range(len(BETA_GRID)):
            val = score_matrix[i, j]
            if not np.isnan(val):
                color = "white" if val < (np.nanmax(score_matrix) + np.nanmin(score_matrix)) / 2 else "black"
                weight = "bold" if (i, j) == best_idx else "normal"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                        color=color, fontsize=10, fontweight=weight)
    
    ax.set_xticks(range(len(BETA_GRID)))
    ax.set_xticklabels([str(b) for b in BETA_GRID])
    ax.set_yticks(range(len(TAU_GRID)))
    ax.set_yticklabels([str(t) for t in TAU_GRID])
    ax.set_xlabel("β (weight_temp)", fontsize=12)
    ax.set_ylabel("τ (expectile)", fontsize=12)
    ax.set_title(f"Plot C: D4RL Score Heatmap (τ × β)\n{env_name} | Best: τ={best_tau}, β={best_beta} → {best_score:.1f}",
                 fontsize=13)
    
    fig.colorbar(im, ax=ax, label="D4RL Score")
    fig.tight_layout()
    
    path = os.path.join(out_dir, f"plot_C_heatmap_{env_name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")
    print(f"  Best: tau={best_tau}, beta={best_beta}, score={best_score:.2f}")


def generate_summary_table(all_results: dict, out_dir: str):
    """Generate a summary markdown table."""
    lines = ["# AutoIQL Falsifiability Check — Summary\n"]
    
    for env_name, df in all_results.items():
        if df.empty:
            continue
        
        lines.append(f"\n## {env_name}\n")
        
        # Best configuration
        best_row = df.loc[df["mean_d4rl_score"].idxmax()]
        lines.append(f"**Best grid config:** τ={best_row['tau']}, β={best_row['beta']} → "
                      f"D4RL Score = {best_row['mean_d4rl_score']:.2f}\n")
        
        # sigma_A at each tau
        sigma_by_tau = df.groupby("tau")["sigma_a"].mean()
        lines.append("### σ_A vs τ\n")
        lines.append("| τ | σ_A | 1/σ_A | β_auto (c=1) |")
        lines.append("|---|-----|-------|-------------|")
        for tau, sigma in sigma_by_tau.items():
            beta_auto = 1.0 / (sigma + 1e-6)
            lines.append(f"| {tau} | {sigma:.4f} | {1.0/(sigma+1e-6):.4f} | {beta_auto:.4f} |")
        
        # Best beta per tau
        lines.append("\n### Best β per τ\n")
        lines.append("| τ | β*_grid | Best Score | β_auto(c=1) |")
        lines.append("|---|---------|-----------|------------|")
        for tau in TAU_GRID:
            tau_df = df[df["tau"] == tau]
            if len(tau_df) == 0:
                continue
            best = tau_df.loc[tau_df["mean_d4rl_score"].idxmax()]
            sigma = sigma_by_tau.get(tau, 0)
            beta_auto = 1.0 / (sigma + 1e-6) if sigma > 0 else 0
            lines.append(f"| {tau} | {best['beta']} | {best['mean_d4rl_score']:.2f} | {beta_auto:.2f} |")
        
        lines.append("")
    
    summary = "\n".join(lines)
    path = os.path.join(out_dir, "falsifiability_summary.md")
    with open(path, "w") as f:
        f.write(summary)
    print(f"\nSummary saved to {path}")


def main():
    parser = argparse.ArgumentParser(description="AutoIQL Falsifiability Plotting")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--envs", nargs="+", default=["hopper-medium-v2", "walker2d-medium-v2"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="plots")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    all_results = {}
    
    for env_name in args.envs:
        print(f"\n{'='*50}")
        print(f"Processing: {env_name}")
        print(f"{'='*50}")
        
        df = load_all_results(args.results_dir, env_name, args.seed)
        all_results[env_name] = df
        
        if df.empty:
            continue
        
        # Plot A
        print("\n  Generating Plot A (σ_A vs τ)...")
        sigma_by_tau = plot_a_sigma_vs_tau(df, env_name, args.output_dir)
        
        # Plot B
        print("\n  Generating Plot B (β*_grid vs 1/σ_A)...")
        plot_b_beta_vs_inv_sigma(df, env_name, args.output_dir, sigma_by_tau)
        
        # Plot C
        print("\n  Generating Plot C (Performance heatmap)...")
        plot_c_performance_heatmap(df, env_name, args.output_dir)
    
    # Summary table
    generate_summary_table(all_results, args.output_dir)
    
    print("\n" + "="*50)
    print("All plots generated successfully!")
    print("="*50)


if __name__ == "__main__":
    main()
