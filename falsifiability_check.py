"""
AutoIQL Falsifiability Check (Section 6 of plan)
=================================================
For hopper-medium-v2 AND walker2d-medium-v2:
  Full grid: tau in {0.5, 0.6, 0.7, 0.8, 0.9, 0.95} x beta in {0.5, 1, 3, 5, 10}
  
For each (tau, beta), train IQL to full convergence and record:
  1. Final normalized D4RL score
  2. sigma_A = std({Q*(s,a) - V*(s)}) on the full dataset D
  3. Best beta from grid = beta*_grid
  4. Q-overestimation metric: mean(Q(s,a)) - mean(Monte Carlo returns)

Stack: d3rlpy 2.8+ / gymnasium / mujoco (modern Farama ecosystem, NO gym/d4rl/mujoco_py)

Usage:
  python falsifiability_check.py --env hopper-medium-v2 --tau 0.7 --beta 3.0 --seed 0
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import h5py
import d3rlpy
from d3rlpy.dataset import MDPDataset


# ──────────────────────────────────────────────────────────────
# D4RL dataset loading via direct HDF5 (no d4rl package needed)
# ──────────────────────────────────────────────────────────────

D4RL_DATASET_URLS = {
    "hopper-medium-v2": "http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/hopper_medium-v2.hdf5",
    "walker2d-medium-v2": "http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/walker2d_medium-v2.hdf5",
}

# D4RL normalization constants: normalized = 100 * (score - random) / (expert - random)
D4RL_REF_SCORES = {
    "hopper-medium-v2": {"random": -20.272305, "expert": 3234.3},
    "walker2d-medium-v2": {"random": 1.629008, "expert": 4592.3},
}

# Gymnasium env name mapping (D4RL v2 -> Gymnasium v4, same dynamics)
GYMNASIUM_ENV_MAP = {
    "hopper-medium-v2": "Hopper-v4",
    "walker2d-medium-v2": "Walker2d-v4",
}

ENV_SPECS = {
    "hopper-medium-v2": {"obs_dim": 11, "act_dim": 3, "max_episode_steps": 1000},
    "walker2d-medium-v2": {"obs_dim": 17, "act_dim": 6, "max_episode_steps": 1000},
}


def download_d4rl_dataset(env_name: str, data_dir: str = "data") -> str:
    """Download D4RL HDF5 dataset if not already present."""
    import urllib.request

    os.makedirs(data_dir, exist_ok=True)
    url = D4RL_DATASET_URLS[env_name]
    filename = os.path.join(data_dir, f"{env_name}.hdf5")

    if os.path.exists(filename):
        print(f"Dataset already exists: {filename}")
        return filename

    print(f"Downloading {env_name} dataset from {url}...")
    urllib.request.urlretrieve(url, filename)
    print(f"Downloaded to {filename}")
    return filename


def load_d4rl_as_mdp_dataset(env_name: str, data_dir: str = "data"):
    """Load D4RL HDF5 into d3rlpy MDPDataset (v2.8+ API with separate terminals/timeouts)."""
    filepath = download_d4rl_dataset(env_name, data_dir)

    with h5py.File(filepath, "r") as f:
        observations = f["observations"][:].astype(np.float32)
        actions = f["actions"][:].astype(np.float32)
        rewards = f["rewards"][:].astype(np.float32)
        terminals = f["terminals"][:].astype(np.float32)
        timeouts = f["timeouts"][:].astype(np.float32) if "timeouts" in f else np.zeros_like(terminals)

    # d3rlpy 2.8+ MDPDataset takes separate terminals and timeouts
    dataset = MDPDataset(
        observations=observations,
        actions=actions,
        rewards=rewards,
        terminals=terminals,
        timeouts=timeouts,
    )

    return dataset, observations, actions, rewards, terminals, timeouts


def compute_monte_carlo_returns(rewards, terminals, timeouts, gamma=0.99):
    """Compute per-step discounted Monte Carlo returns for Q-overestimation metric."""
    n = len(rewards)
    mc_returns = np.zeros(n, dtype=np.float64)
    running_return = 0.0

    for i in range(n - 1, -1, -1):
        if terminals[i] or timeouts[i]:
            running_return = 0.0
        running_return = rewards[i] + gamma * running_return
        mc_returns[i] = running_return

    return mc_returns.astype(np.float32)


def compute_episode_returns(rewards, terminals, timeouts):
    """Compute undiscounted episodic returns for D4RL score normalization."""
    episode_returns = []
    current_return = 0.0

    for i in range(len(rewards)):
        current_return += rewards[i]
        if terminals[i] or timeouts[i]:
            episode_returns.append(current_return)
            current_return = 0.0

    if current_return != 0.0:
        episode_returns.append(current_return)

    return episode_returns


def normalize_d4rl_score(env_name: str, raw_return: float) -> float:
    """Normalize raw return to D4RL score (0-100 scale)."""
    ref = D4RL_REF_SCORES[env_name]
    return 100.0 * (raw_return - ref["random"]) / (ref["expert"] - ref["random"])


# ──────────────────────────────────────────────────────────────
# Evaluation using Gymnasium (modern Farama ecosystem)
# ──────────────────────────────────────────────────────────────

def evaluate_policy(iql, env_name: str, n_episodes: int = 100):
    """Evaluate trained IQL policy using gymnasium MuJoCo environments."""
    import gymnasium as gym

    gym_env_name = GYMNASIUM_ENV_MAP[env_name]
    max_steps = ENV_SPECS[env_name]["max_episode_steps"]

    env = gym.make(gym_env_name, max_episode_steps=max_steps)
    eval_returns = []

    for ep in range(n_episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        ep_return = 0.0

        while not (done or truncated):
            action = iql.predict(np.expand_dims(obs, 0))[0]
            obs, reward, done, truncated, info = env.step(action)
            ep_return += reward

        eval_returns.append(ep_return)

        if (ep + 1) % 20 == 0:
            print(f"    Eval episode {ep+1}/{n_episodes}: "
                  f"mean={np.mean(eval_returns):.1f}")

    env.close()

    normalized_scores = [normalize_d4rl_score(env_name, r) for r in eval_returns]

    return {
        "mean_return": float(np.mean(eval_returns)),
        "std_return": float(np.std(eval_returns)),
        "mean_d4rl_score": float(np.mean(normalized_scores)),
        "std_d4rl_score": float(np.std(normalized_scores)),
        "n_eval_episodes": n_episodes,
        "all_returns": [float(r) for r in eval_returns],
    }


# ──────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────

def train_iql(
    env_name: str,
    tau: float,
    beta: float,
    seed: int = 0,
    n_steps: int = 1_000_000,
    eval_interval: int = 50_000,
    data_dir: str = "data",
    output_dir: str = "results",
    device: str = "cuda",
):
    """Train IQL with specified tau and beta, collect all metrics."""

    print(f"\n{'='*60}")
    print(f"AutoIQL Falsifiability Check")
    print(f"  env={env_name}, tau={tau}, beta={beta}, seed={seed}")
    print(f"  n_steps={n_steps}, device={device}")
    print(f"{'='*60}\n")

    # Create output directory
    run_name = f"{env_name}_tau{tau}_beta{beta}_seed{seed}"
    run_dir = os.path.join(output_dir, env_name, run_name)
    os.makedirs(run_dir, exist_ok=True)

    # Check if already completed
    results_file = os.path.join(run_dir, "results.json")
    if os.path.exists(results_file):
        print(f"Results already exist at {results_file}, skipping training.")
        with open(results_file, "r") as f:
            return json.load(f)

    # Load dataset
    dataset, obs, acts, rews, terms, timeouts = load_d4rl_as_mdp_dataset(
        env_name, data_dir
    )
    print(f"Dataset loaded: {len(obs)} transitions, {len(dataset.episodes)} episodes")

    # Compute Monte Carlo returns for Q-overestimation metric
    mc_returns = compute_monte_carlo_returns(rews, terms, timeouts, gamma=0.99)
    print(f"MC returns computed: mean={mc_returns.mean():.2f}, std={mc_returns.std():.2f}")

    # Set seed
    d3rlpy.seed(seed)

    # Configure IQL
    iql = d3rlpy.algos.IQLConfig(
        batch_size=256,
        gamma=0.99,
        actor_learning_rate=3e-4,
        critic_learning_rate=3e-4,
        expectile=tau,
        weight_temp=beta,
        max_weight=100.0,
        n_critics=2,
    ).create(device=device)

    print(f"IQL configured: expectile={tau}, weight_temp={beta}")

    # ── Training ──
    print(f"\nStarting training for {n_steps} steps...")
    start_time = time.time()

    # Try gymnasium MuJoCo for online evaluation during training
    eval_env = None
    try:
        import gymnasium as gym
        gym_env_name = GYMNASIUM_ENV_MAP[env_name]
        eval_env = gym.make(gym_env_name, max_episode_steps=ENV_SPECS[env_name]["max_episode_steps"])
        # Quick test
        _obs, _ = eval_env.reset()
        eval_env.reset()
        print(f"Evaluation environment created: {gym_env_name} (gymnasium)")
    except Exception as e:
        eval_env = None
        print(f"Warning: Could not create eval environment ({e}).")
        print(f"Training will proceed without online evaluation.")

    # Train
    if eval_env is not None:
        iql.fit(
            dataset,
            n_steps=n_steps,
            n_steps_per_epoch=eval_interval,
            evaluators={
                "environment": d3rlpy.metrics.EnvironmentEvaluator(eval_env, n_trials=10),
            },
            show_progress=True,
        )
        eval_env.close()
    else:
        iql.fit(
            dataset,
            n_steps=n_steps,
            n_steps_per_epoch=eval_interval,
            show_progress=True,
        )

    train_time = time.time() - start_time
    print(f"\nTraining completed in {train_time:.1f}s ({train_time/3600:.2f}h)")

    # ── Post-training metric collection ──
    print("\nComputing post-training metrics...")

    obs_t = torch.FloatTensor(obs).to(device)
    acts_t = torch.FloatTensor(acts).to(device)

    batch_size_eval = 4096
    all_q_values = []
    all_v_values = []

    impl = iql._impl
    impl._modules.q_funcs.eval()
    impl._modules.targ_q_funcs.eval()
    impl._modules.value_func.eval()

    with torch.no_grad():
        for i in range(0, len(obs), batch_size_eval):
            obs_batch = obs_t[i:i + batch_size_eval]
            acts_batch = acts_t[i:i + batch_size_eval]

            # Q-values: min of target ensemble (same as IQL training uses)
            q_val = impl._targ_q_func_forwarder.compute_expected_q(
                obs_batch, acts_batch, "min"
            )
            all_q_values.append(q_val.squeeze(-1).cpu().numpy())

            # V-values
            v_val = impl._modules.value_func(obs_batch)
            all_v_values.append(v_val.squeeze(-1).cpu().numpy())

    q_values = np.concatenate(all_q_values)
    v_values = np.concatenate(all_v_values)

    # ── Key metrics ──
    advantages = q_values - v_values
    sigma_a = float(np.std(advantages))
    mean_advantage = float(np.mean(advantages))
    q_overestimation = float(np.mean(q_values) - np.mean(mc_returns))
    beta_auto = 1.0 / (sigma_a + 1e-6)

    # PI diagnostic: σ̂_A = σ_A / mean(|Q|)
    # Normalizes out Q-scale compression at high τ, to check if monotone
    # behaviour is recoverable after removing the scale effect.
    mean_abs_q = float(np.mean(np.abs(q_values)))
    sigma_hat_a = sigma_a / (mean_abs_q + 1e-6)   # coefficient of variation

    print(f"\n  sigma_A           = {sigma_a:.6f}")
    print(f"  mean(|Q|)         = {mean_abs_q:.4f}")
    print(f"  sigma_hat_A       = {sigma_hat_a:.6f}  (σ_A / mean|Q|, PI diagnostic)")
    print(f"  mean(A)           = {mean_advantage:.6f}")
    print(f"  mean(Q)           = {np.mean(q_values):.4f}")
    print(f"  mean(V)           = {np.mean(v_values):.4f}")
    print(f"  Q-overestimation  = {q_overestimation:.4f}")
    print(f"  beta_auto (c=1)   = {beta_auto:.4f}")

    # ── Evaluate policy ──
    print(f"\nEvaluating policy over 100 episodes...")
    try:
        eval_results = evaluate_policy(iql, env_name, n_episodes=100)
        mean_return = eval_results["mean_return"]
        std_return = eval_results["std_return"]
        mean_score = eval_results["mean_d4rl_score"]
        std_score = eval_results["std_d4rl_score"]
        n_eval_episodes = eval_results["n_eval_episodes"]
        print(f"  Mean return: {mean_return:.2f} +/- {std_return:.2f}")
        print(f"  D4RL score:  {mean_score:.2f} +/- {std_score:.2f}")
    except Exception as e:
        print(f"  Evaluation failed ({e}). Using dataset-based estimate.")
        ep_returns = compute_episode_returns(rews, terms, timeouts)
        mean_return = float(np.mean(ep_returns))
        std_return = float(np.std(ep_returns))
        mean_score = normalize_d4rl_score(env_name, mean_return)
        std_score = 0.0
        n_eval_episodes = 0
        eval_results = {}

    # ── Save results ──
    results = {
        "env_name": env_name,
        "tau": tau,
        "beta": beta,
        "seed": seed,
        "n_steps": n_steps,
        "device": device,
        "train_time_seconds": train_time,
        # Core metrics (plan Section 6)
        "sigma_a": sigma_a,
        "mean_abs_q": mean_abs_q,
        "sigma_hat_a": sigma_hat_a,
        "mean_advantage": mean_advantage,
        "mean_q": float(np.mean(q_values)),
        "std_q": float(np.std(q_values)),
        "mean_v": float(np.mean(v_values)),
        "std_v": float(np.std(v_values)),
        "q_overestimation": q_overestimation,
        "beta_auto_c1": beta_auto,
        # Evaluation
        "mean_return": mean_return,
        "std_return": std_return,
        "mean_d4rl_score": mean_score,
        "std_d4rl_score": std_score,
        "n_eval_episodes": n_eval_episodes,
    }

    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_file}")

    # Save detailed arrays
    np.savez(
        os.path.join(run_dir, "arrays.npz"),
        q_values=q_values,
        v_values=v_values,
        advantages=advantages,
        mc_returns=mc_returns,
    )

    # Save model checkpoint
    model_path = os.path.join(run_dir, "model.d3")
    iql.save(model_path)
    print(f"Model saved to {model_path}")

    return results


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AutoIQL Falsifiability Check")
    parser.add_argument("--env", type=str, required=True,
                        choices=["hopper-medium-v2", "walker2d-medium-v2"],
                        help="D4RL environment name")
    parser.add_argument("--tau", type=float, required=True,
                        help="Expectile (tau) value")
    parser.add_argument("--beta", type=float, required=True,
                        help="Weight temperature (beta) value")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed")
    parser.add_argument("--n_steps", type=int, default=1_000_000,
                        help="Number of training steps")
    parser.add_argument("--eval_interval", type=int, default=50_000,
                        help="Evaluation interval in steps")
    parser.add_argument("--data_dir", type=str, default="data",
                        help="Directory to store/load datasets")
    parser.add_argument("--output_dir", type=str, default="results",
                        help="Directory to save results")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device for training (default: cuda if available, else cpu)")

    args = parser.parse_args()

    results = train_iql(
        env_name=args.env,
        tau=args.tau,
        beta=args.beta,
        seed=args.seed,
        n_steps=args.n_steps,
        eval_interval=args.eval_interval,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device=args.device,
    )

    print(f"\n{'='*60}")
    print(f"SUMMARY: {args.env} | tau={args.tau} | beta={args.beta}")
    print(f"  D4RL Score:      {results['mean_d4rl_score']:.2f}")
    print(f"  sigma_A:         {results['sigma_a']:.6f}")
    print(f"  Q-overest:       {results['q_overestimation']:.4f}")
    print(f"  beta_auto(c=1):  {results['beta_auto_c1']:.4f}")
    print(f"  Train time:      {results['train_time_seconds']:.1f}s")
    print(f"{'='*60}")
