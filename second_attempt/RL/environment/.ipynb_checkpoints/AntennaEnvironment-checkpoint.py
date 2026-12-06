import gymnasium as gym
from gymnasium import spaces
import numpy as np

class AntennaEnvironment(gym.Env):
    """
    Custom Gymnasium Environment for Antenna Optimization.
    Delegates physical simulation to your backend bridge and computes rewards.
    """
    metadata = {"render_modes": []}

    def __init__(self, simulator_bridge, target_metric_name, target_value):
        super(AntennaEnvironment, self).__init__()
        
        self.simulator = simulator_bridge
        self.target_metric = target_metric_name # e.g., 'f0'
        self.target_value = target_value         # e.g., 2.45 GHz
        
        # 1. DEFINE ACTION SPACE: What physical dimensions can the agent tweak?
        # Example: [patch_length, patch_width, substrate_height] in mm
        self.action_space = spaces.Box(
            low=np.array([5.0, 5.0, 0.5], dtype=np.float32),
            high=np.array([50.0, 50.0, 3.0], dtype=np.float32),
            shape=(3,),
            dtype=np.float32
        )
        
        # 2. DEFINE OBSERVATION SPACE: What does the agent "see" after a simulation?
        # Example: [current_metric_value, error_delta, previous_action_diff]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(3,),
            dtype=np.float32
        )
        
        self.current_step = 0
        self.max_steps_per_episode = 50

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        
        # Reset the simulator to default base parameters
        initial_params = self.simulator.reset_to_default()
        sim_results = self.simulator.run(initial_params)
        
        # Format into initial observation vector
        observation = self._get_observation(sim_results)
        info = {"parameters": initial_params}
        
        return observation, info

    def step(self, action):
        self.current_step += 1
        
        # 1. Translate action vector into physical simulator parameters
        parameters = self._action_to_params(action)
        
        # 2. Run the actual physical simulation (e.g., openEMS or your bridge)
        sim_results = self.simulator.run(parameters)
        
        # 3. Calculate reward based on how close we are to the target metric
        reward = self._calculate_reward(sim_results)
        
        # 4. Check if we hit our target or maxed out steps
        metric_value = sim_results[self.target_metric]
        error = abs(metric_value - self.target_value)
        
        terminated = error <= 0.01  # Success threshold (e.g., within 10 MHz of target f0)
        truncated = self.current_step >= self.max_steps_per_episode
        
        observation = self._get_observation(sim_results)
        info = {"parameters": parameters, "sim_results": sim_results, "error": error}
        
        return observation, reward, terminated, truncated, info

    def _action_to_params(self, action):
        # Map raw agent action values to physical dictionary keys
        return {
            "length": float(action[0]),
            "width": float(action[1]),
            "substrate_height": float(action[2])
        }

    def _get_observation(self, sim_results):
        # Construct the state array the neural network reads
        current_val = sim_results.get(self.target_metric, 0.0)
        error = current_val - self.target_value
        return np.array([current_val, error, float(self.current_step)], dtype=np.float32)

    def _calculate_reward(self, sim_results):
        # Reward shaping: Penalize distance from target, reward getting closer
        metric_val = sim_results.get(self.target_metric, 0.0)
        error = abs(metric_val - self.target_value)
        
        # Negative absolute error means the closer to 0 error, the higher the reward
        reward = -error
        
        # Massive bonus if it hits the sweet spot target precisely
        if error <= 0.01:
            reward += 50.0
            
        return float(reward)