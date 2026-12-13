"""
SAC (Stable-Baselines3) training with MLflow / DagsHub logging.

Same environment, same save_model_locally call, 64x64 ReLU networks.
Outputs:
  - sac_10Ghz_1D.pt via save_model_locally (policy weights + actor optimizer)
  - checkpoints/sac_10Ghz_1D.zip and _buffer.pkl (needed for --resume)
"""
import argparse
from pathlib import Path

import gymnasium as gym
import mlflow
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from environment.AntennaEnvironment_1D import AntennaEnvironment_1D
from environment.Simulation_bridge_1D import Simulation_bridge_1D
from training.DagsHubLogger import connect_dagshub
from training.LocalLogger import save_model_locally


class SafeSimulation(gym.Wrapper):
    """Counts simulations and ends the episode if one fails."""

    def __init__(self, env):
        super().__init__(env)
        self.n_sims = 0
        self.last_obs = None

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset()
        self.n_sims += 1  # reset runs one simulation
        self.last_obs = obs
        return obs, info

    def step(self, action):
        self.n_sims += 1
        try:
            obs, reward, terminated, truncated, info = self.env.step(action)
        except Exception as exc:  # failed simulation
            print("Simulation failed:", exc)
            return self.last_obs, 0.0, True, False, {"sim_failed": True, "n_sims": self.n_sims}
        self.last_obs = obs
        return obs, reward, terminated, truncated, {**info, "n_sims": self.n_sims}


class MLflowCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.best = {"reward": float("-inf")}
        self.episode = 0
        self.ep_reward = 0.0
        self.ep_length = 0

    def _on_step(self):
        info = self.locals["infos"][0]
        reward = float(self.locals["rewards"][0])
        n_sims = info["n_sims"]
        self.ep_reward += reward
        self.ep_length += 1

        if info.get("sim_failed"):
            mlflow.log_metric("sim_failed", 1, step=n_sims)
        else:
            sim, p = info["sim_results"], info["parameters"]
            mlflow.log_metrics({
                "step_reward": reward,
                "step_f0_GHz": sim["f0"] / 1e9,
                "step_s11_dB": sim["min_s11"],
                "step_length_mm": p["length"],
            }, step=n_sims)
            if reward > self.best["reward"]:
                self.best = {"reward": reward, "f0_Hz": sim["f0"], "s11_dB": sim["min_s11"],
                             "bandwidth_10db_Hz": sim.get("bandwidth_10db"),
                             "parameters_mm": dict(p), "episode": self.episode, "n_sims": n_sims}

        if self.locals["dones"][0]:
            metrics = {"episode_reward": self.ep_reward, "episode_length": self.ep_length,
                       "n_simulations": n_sims}
            if self.best["reward"] > float("-inf"):
                metrics["best_reward_so_far"] = self.best["reward"]
            # SAC losses and entropy coefficient (present once training has started)
            for key, value in self.model.logger.name_to_value.items():
                if key.startswith("train/"):
                    metrics[key.replace("/", "_")] = float(value)
            mlflow.log_metrics(metrics, step=self.episode)
            self.episode += 1
            self.ep_reward, self.ep_length = 0.0, 0
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", default=None, help="SAC .zip checkpoint (default: fresh start)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--learning-starts", type=int, default=100, help="random steps before training")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--gradient-steps", type=int, default=1, help="updates per simulation")
    ap.add_argument("--run-name", default="sac-baseline")
    args = ap.parse_args()

    base_env = AntennaEnvironment_1D(simulator_bridge=Simulation_bridge_1D(),
                                     target_metric_name="f0", target_value=10e9)
    env = gym.wrappers.TimeLimit(SafeSimulation(base_env), max_episode_steps=args.steps)

    zip_path = Path("checkpoints/sac_10Ghz_1D.zip")
    buffer_path = Path("checkpoints/sac_10Ghz_1D_buffer.pkl")
    zip_path.parent.mkdir(exist_ok=True)

    if args.resume:
        # lr, gamma, etc. come from the checkpoint
        model = SAC.load(args.resume, env=env, device="cpu")
        saved_buffer = Path(args.resume).with_name(Path(args.resume).stem + "_buffer.pkl")
        model.load_replay_buffer(saved_buffer)
    else:
        model = SAC("MlpPolicy", env, learning_rate=args.lr, gamma=args.gamma,
                    buffer_size=100_000, batch_size=args.batch_size,
                    learning_starts=args.learning_starts, gradient_steps=args.gradient_steps,
                    policy_kwargs=dict(net_arch=[64, 64]), seed=args.seed, device="cpu")

    connect_dagshub(repo_owner="rayenth", repo_name="RL-for-antenna-design",
                    experiment_name="patch-Antenna-10Ghz-rl")

    with mlflow.start_run(run_name=args.run_name) as run:
        print("Run ID:", run.info.run_id)
        mlflow.log_params({
            "algorithm": "SAC (stable-baselines3)",
            "lr": model.learning_rate, "gamma": model.gamma, "seed": model.seed,
            "episodes": args.episodes, "steps_per_episode_train": args.steps,
            "env_max_steps": base_env.max_steps_per_episode,
            "hidden_layers": "64x64", "activation": "ReLU",
            "batch_size": model.batch_size, "learning_starts": model.learning_starts,
            "gradient_steps": model.gradient_steps,
            "target_f0": 10e9, "sigma_f": base_env.sigma_f, "sigma_s": base_env.sigma_s,
            "resumed_from": args.resume or "none",
        })

        callback = MLflowCallback()
        try:
            model.learn(total_timesteps=args.episodes * args.steps, callback=callback,
                        reset_num_timesteps=not args.resume)
        finally:  # save even after a crash or Ctrl+C
            model.save(zip_path)
            model.save_replay_buffer(buffer_path)
            mlflow.log_artifact(str(zip_path))
            mlflow.log_dict(callback.best, "best_design.json")
            path = save_model_locally(model.policy, filename="sac_10Ghz_1D.pt",
                                      optimizer=model.actor.optimizer)
            mlflow.log_artifact(str(path))
            print("Best design:", callback.best)


if __name__ == "__main__":
    main()