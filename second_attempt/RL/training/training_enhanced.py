"""
REINFORCE training with fuller MLflow / DagsHub logging.

Same algorithm as the current script (Gaussian policy, discounted returns,
within-episode standardization, one Adam step per episode). Changes:
  - hyper-parameters are defined once and logged from the same variables
  - seeds are set and logged
  - per-step metrics (f0, S11, geometry, reward) and per-episode metrics
  - best design so far is tracked and logged as a dict artifact
  - a failed simulation (bridge returns None) no longer crashes the loop
    (TODO: replace by the failure convention of Assumption 2.4 in the env)
  - fresh start by default; pass --resume CHECKPOINT to continue a run

Not tested here (needs your server, MongoDB and DagsHub credentials).
"""
import argparse
import random

import mlflow
import numpy as np
import torch
from torch.optim import Adam

from training.AntennaPolicy import AntennaPolicy
from environment.AntennaEnvironment import AntennaEnvironment
from environment.Simulation_bridge import Simulation_bridge
from training.DagsHubLogger import connect_dagshub
from training.LocalLogger import save_model_locally

ap = argparse.ArgumentParser()
ap.add_argument("--resume", default=None, help="checkpoint to resume from (default: fresh start)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--episodes", type=int, default=100)
ap.add_argument("--steps", type=int, default=7)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--gamma", type=float, default=0.99)
ap.add_argument("--run-name", default="mlp-relu-baseline")
args = ap.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

bridge = Simulation_bridge()
env = AntennaEnvironment(simulator_bridge=bridge, target_metric_name="f0", target_value=10e9)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

policy = AntennaPolicy(state_dim, action_dim)
optimizer = Adam(policy.parameters(), lr=args.lr)
if args.resume:
    policy.load_checkpoint(args.resume,"checkpoints/policy_10Ghz.pt",device="cpu", optimizer=optimizer, for_training=True)

connect_dagshub(
    repo_owner="rayenth",
    repo_name="RL-for-antenna-design",
    experiment_name="patch-Antenna-10Ghz-rl",
)

best = {"reward": -1.0}
n_sims = 0

with mlflow.start_run(run_name=args.run_name) as run:
    print("Run ID:", run.info.run_id)
    mlflow.log_params({
        "algorithm": "REINFORCE (no gamma^t factor, per-episode standardization)",
        "lr": args.lr, "gamma": args.gamma, "seed": args.seed,
        "episodes": args.episodes, "steps_per_episode_train": args.steps,
        "env_max_steps": env.max_steps_per_episode,
        "hidden_layers": "64x64", "activation": "ReLU",
        "target_f0": 2.45e9, "sigma_f": env.sigma_f, "sigma_s": env.sigma_s,
        "resumed_from": args.resume or "none",
    })

    for episode in range(args.episodes):
        obs, info = env.reset()
        n_sims += 1  # reset runs one simulation
        log_probs, rewards = [], []

        for step in range(args.steps):
            state = torch.as_tensor(obs, dtype=torch.float32)
            dist = torch.distributions.Normal(policy(state), policy.log_std.exp())
            action = dist.sample()
            log_probs.append(dist.log_prob(action).sum())

            try:
                obs, reward, terminated, truncated, info = env.step(action.clamp(-1, 1).numpy())
            except Exception as exc:  # failed simulation (bridge returned None)
                print("Simulation failed:", exc)
                mlflow.log_metric("sim_failed", 1, step=n_sims)
                rewards.append(0.0)
                n_sims += 1
                break
            n_sims += 1
            rewards.append(reward)

            sim = info["sim_results"]
            p = info["parameters"]
            mlflow.log_metrics({
                "step_reward": reward,
                "step_f0_GHz": sim["f0"] / 1e9,
                "step_s11_dB": sim["min_s11"],
                "step_length_mm": p["length"],
                "step_width_mm": p["width"],
                "step_height_mm": p["substrate_height"],
            }, step=n_sims)

            if reward > best["reward"]:
                best = {"reward": float(reward), "f0_Hz": sim["f0"], "s11_dB": sim["min_s11"],
                        "bandwidth_10db_Hz": sim.get("bandwidth_10db"),
                        "parameters_mm": p, "episode": episode, "n_sims": n_sims}
            if terminated or truncated:
                break

        # REINFORCE update (as in the thesis, Remark 2.13)
        G, returns = 0.0, []
        for r in reversed(rewards):
            G = r + args.gamma * G
            returns.insert(0, G)
        returns = torch.tensor(returns, dtype=torch.float32)
        returns = (returns - returns.mean()) / (returns.std(unbiased=False) + 1e-8)

        loss = -(torch.stack(log_probs[:len(rewards)]) * returns).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        mlflow.log_metrics({
            "episode_reward": float(sum(rewards)),
            "episode_length": len(rewards),
            "loss": float(loss.item()),
            "policy_std_mean": float(policy.log_std.exp().mean().item()),
            "best_reward_so_far": best["reward"],
            "n_simulations": n_sims,
        }, step=episode)

    mlflow.log_dict(best, "best_design.json")
    path = save_model_locally(policy, filename="policy_10Ghz.pt", optimizer=optimizer)
    mlflow.log_artifact(str(path))
    print("Best design:", best)