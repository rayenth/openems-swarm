from training.AntennaPolicy import AntennaPolicy
from environment.AntennaEnvironment import AntennaEnvironment
from environment.Simulation_bridge import Simulation_bridge
from torch.optim import Adam
import torch
from training.DagsHubLogger import connect_dagshub,save_episode,save_model,save_run
import mlflow
from training.LocalLogger import save_model_locally


# 2. Initialize Environment and PyTorch Model
bridge = Simulation_bridge()
env = AntennaEnvironment(simulator_bridge=bridge, target_metric_name="f0", target_value=2.45e9)

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

policy = AntennaPolicy(state_dim, action_dim)
optimizer = Adam(policy.parameters(), lr=1e-3)










# 1. Existing instance (great when resuming inside a training setup)
policy = AntennaPolicy(state_dim=3, action_dim=3)
optimizer = Adam(policy.parameters(), lr=3e-4)
ckpt = policy.load_checkpoint(
    "checkpoints/policy_trial_1.pt",
    device="cpu",
    optimizer=optimizer,
    for_training=True,
)

"""# 2. Fresh instance from checkpoint (great for evaluation or scripts where dims were saved in extra)
policy, ckpt = AntennaPolicy.from_checkpoint(
    "checkpoints/policy_trial_0.pt",
    state_dim=6,
    action_dim=3,
    device="cpu",
    for_training=False,
)
"""




# 3. Training Loop
num_episodes = 50
max_steps = 10
obs, info = env.reset()


connect_dagshub(
    repo_owner="rayenth",
    repo_name="RL-for-antenna-design",
    experiment_name="patch-Antenna-10ghz-rl",
)

with mlflow.start_run(run_name="mlp-relu-baseline") as run:
    print("Run ID:", run.info.run_id)
    save_run(
        params={
            "lr": 1e-3,
            "hidden_dim": 128,
            "activation": "ReLU",
            "max_steps": 25,
            "target_f0": 2.45e9,
        },
        tags={"stage": "baseline"},
    )




    for episode in range(num_episodes):
        obs, info = env.reset()          # inside the loop
        log_probs, rewards = [], []
        for step in range(max_steps):
            state = torch.as_tensor(obs, dtype=torch.float32)
            dist = torch.distributions.Normal(policy(state), policy.log_std.exp())
            action = dist.sample()
            log_probs.append(dist.log_prob(action).sum())
            obs, reward, terminated, truncated, info = env.step(action.clamp(-1, 1).numpy())
            rewards.append(reward)
            if terminated or truncated:
                break

        G, returns = 0.0, []
        for r in reversed(rewards):
            G = r + 0.99 * G
            returns.insert(0, G)
        returns = torch.tensor(returns, dtype=torch.float32)
        returns = (returns - returns.mean()) / (returns.std(unbiased=False) + 1e-8)

        loss = -(torch.stack(log_probs) * returns).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        mlflow.log_metric("episode_reward", sum(rewards), step=episode)
    path = save_model_locally(
                                            policy,
                                            filename="policy_trial_1.pt",
                                            optimizer=optimizer,
                                        )
