"""
SAC (Stable-Baselines3) training with MLflow / DagsHub logging.

Same environment, same save_model_locally call, 64x64 ReLU networks.
Outputs:
  - sac_10Ghz_1D.pt via save_model_locally (policy weights + actor optimizer)
  - checkpoints/sac_10Ghz_1D.zip and _buffer.pkl (needed for --resume)
"""
import argparse
from pathlib import Path

import mlflow
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from environment.AntennaEnvironment_2D import AntennaEnvironment_2D
from environment.Simulation_bridge_2D_coax import Simulation_bridge_2D_coax
from training.DagsHubLogger import connect_dagshub
from training.LocalLogger import save_model_locally


class MLflowCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.best = {"reward": float("-inf")}
        self.episode = 0
        self.ep_reward = 0.0
        self.ep_length = 0
        self.ep_width = 0

    def _on_step(self):
        info = self.locals["infos"][0]
        reward = float(self.locals["rewards"][0])
        step = self.num_timesteps
        self.ep_reward += reward
        self.ep_length += 1

        sim, p = info["sim_results"], info["parameters"]
        mlflow.log_metrics({
            "step_reward": reward,
            "step_f0_GHz": sim["f0"] / 1e9,
            "step_s11_dB": sim["min_s11"],
            "step_length_mm": p["length"],
            "step_width_mm" : p["width"],
        }, step=step)
        if reward > self.best["reward"]:
            self.best = {"reward": reward, "f0_Hz": sim["f0"], "s11_dB": sim["min_s11"],
                         "bandwidth_10db_Hz": sim.get("bandwidth_10db"),
                         "parameters_mm": dict(p), "episode": self.episode, "timestep": step}

        if self.locals["dones"][0]:
            metrics = {"episode_reward": self.ep_reward, "episode_length": self.ep_length,
                       "best_reward_so_far": self.best["reward"]}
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
    ap.add_argument("--timesteps", type=int, default=2000, help="training simulations")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--learning-starts", type=int, default=100, help="random steps before training")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--gradient-steps", type=int, default=1, help="updates per simulation")
    ap.add_argument("--run-name", default="sac-baseline")
    ap.add_argument("--name", default="sac_v2", help="name for saved model files")
    args = ap.parse_args()

    env = AntennaEnvironment_2D(simulator_bridge=Simulation_bridge_2D_coax(),
                                target_metric_name="f0", target_value=2.25e9)
    zip_path = Path(f"checkpoints/{args.name}.zip")
    buffer_path = Path(f"checkpoints/{args.name}.pkl")
    zip_path.parent.mkdir(exist_ok=True)

    if args.resume:
        # lr, gamma, etc. come from the checkpoint
        model = SAC.load(args.resume, env=env, device="cpu")
        saved_buffer = Path(args.resume).with_name(Path(args.resume).stem)
        model.load_replay_buffer(saved_buffer)
    else:
        model = SAC("MlpPolicy", env, learning_rate=args.lr, gamma=args.gamma,
                    buffer_size=100_000, batch_size=args.batch_size,
                    learning_starts=args.learning_starts, gradient_steps=args.gradient_steps,
                    policy_kwargs=dict(net_arch=[32, 32]), seed=args.seed, device="cpu")

    connect_dagshub(repo_owner="rayenth", repo_name="RL-for-antenna-design",
                    experiment_name="patch-Antenna-10Ghz-rl")

    with mlflow.start_run(run_name=args.run_name) as run:
        print("Run ID:", run.info.run_id)
        mlflow.log_params({
            "algorithm": "SAC (stable-baselines3)",
            "lr": model.learning_rate, "gamma": model.gamma, "seed": model.seed,
            "timesteps": args.timesteps,
            "env_max_steps": env.max_steps_per_episode,
            "hidden_layers": "64x64", "activation": "ReLU",
            "batch_size": model.batch_size, "learning_starts": model.learning_starts,
            "gradient_steps": model.gradient_steps,
            "target_f0": 10e9, "sigma_f": env.sigma_f, "sigma_s": env.sigma_s,
            "resumed_from": args.resume or "none",
        })

        callback = MLflowCallback()
        try:
            model.learn(total_timesteps=args.timesteps, callback=callback,
                        reset_num_timesteps=not args.resume)
        finally:  # save even after a crash or Ctrl+C
            model.save(zip_path)
            model.save_replay_buffer(buffer_path)
            mlflow.log_artifact(str(zip_path))
            mlflow.log_dict(callback.best, "best_design.json")
            path = save_model_locally(model.policy, filename=f"{args.name}.pt",
                                      optimizer=model.actor.optimizer)
            mlflow.log_artifact(str(path))
            print("Best design:", callback.best)


if __name__ == "__main__":
    main()


#python3 training_sac_final.py --timesteps 5000
#to reload a model 
#python3 -m training.training_sac_final --resume checkpoints/sac_10Ghz_1D.zip --timesteps 10

# new run from an origin model
# python3 -m training.training_sac_final_2D --resume checkpoints/sac_v0_coad_2D.zip --timesteps 100