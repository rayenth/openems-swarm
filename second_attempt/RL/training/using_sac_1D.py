from stable_baselines3 import SAC

from environment.AntennaEnvironment_1D import AntennaEnvironment_1D
from environment.Simulation_bridge_1D import Simulation_bridge_1D

env = AntennaEnvironment_1D(Simulation_bridge_1D(), "f0", 10e9)
env.max_steps_per_episode = 10  # use the value you trained with (50 if unchanged)

model = SAC.load("checkpoints/sac_10Ghz_1D.zip", device="cpu")

obs, info = env.reset()
for step in range(env.max_steps_per_episode):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    sim = info["sim_results"]
    print(info["parameters"], sim["f0"] / 1e9, sim["min_s11"], reward)
    if terminated or truncated:
        break