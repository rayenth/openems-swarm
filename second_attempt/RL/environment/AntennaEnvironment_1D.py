import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math

class AntennaEnvironment_1D(gym.Env):
    """
    Custom Gymnasium Environment for Antenna Optimization.
    Delegates physical simulation to your backend bridge and computes rewards.
    """
    metadata = {"render_modes": []}

    def __init__(self, simulator_bridge, target_metric_name, target_value):
        super(AntennaEnvironment_1D, self).__init__()
        
        self.simulator = simulator_bridge
        self.target_metric = target_metric_name # e.g., 'f0'
        self.target_value = target_value         # e.g., 2.45 GHz
        self.sigma_f: float = 1e9
        self.sigma_s: float = 0.25
     
        
        # 1. DEFINE ACTION SPACE: What physical dimensions can the agent tweak?
        # Example: [patch_length, patch_width, substrate_height] in mm
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.param_low = np.array([7.3], dtype=np.float32)
        self.param_high = np.array([11.05], dtype=np.float32)
        
        # 2. DEFINE OBSERVATION SPACE: What does the agent "see" after a simulation?
        # Example: [current_metric_value, error_delta, previous_action_diff]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(5,),
            dtype=np.float32
        )
        
        self.current_step = 0
        self.max_steps_per_episode = 10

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
        if sim_results is None:
            print("\nDEBUG: sim_bridge.run returned None for action/geometry\n")
            
        # 3. Calculate reward based on how close we are to the target metric
        #reward = self._calculate_reward(sim_results)
        reward = self._calculate_reward_enhanced(sim_results)
        
        # 4. Check if we hit our target or maxed out steps
        metric_value = sim_results[self.target_metric]
        error = abs(metric_value - self.target_value)
        
        terminated = error <= 0.01  # Success threshold (e.g., within 10 MHz of target f0)
        truncated = self.current_step >= self.max_steps_per_episode
        
        observation = self._get_observation(sim_results)
        info = {"parameters": parameters, "sim_results": sim_results, "error": error}
        
        return observation, reward, terminated, truncated, info

    def _action_to_params(self, action):
        a = np.clip(action, -1.0, 1.0)
        p = self.param_low + (a + 1.0) / 2.0 * (self.param_high - self.param_low)
        return {"length": round(float(p[0]),3)}

    def _get_observation(self, sim_results):
        f0 = sim_results.get(self.target_metric, 0.0)
        length = sim_results.get("L",0.0)
        s11_db=sim_results.get("min_s11",0.0)
        s11 = 10.0 ** (s11_db / 20.0)
        rel_err = (f0 - self.target_value) / self.target_value
        return np.array([(f0-12e9)/4e9, #relative value of f0
                         (f0-self.target_value)/self.target_value, # relative error of f0
                         s11, # the value of s11 it already is in between the 0 and the 1
                         (length - 7.3)/(11.08-7.3), # relative value of the length
                        self.current_step / self.max_steps_per_episode], #relative value of the step in the episode
                          dtype=np.float32)
    
    def _calculate_reward(self, sim_results):
        # Reward shaping: Penalize distance from target, reward getting closer
        metric_val = sim_results.get(self.target_metric, 0.0)
        error = abs(metric_val - self.target_value) # add relative error later on (percentage)

        
        # Negative absolute error means the closer to 0 error, the higher the reward
        reward = -error
        
        # Massive bonus if it hits the sweet spot target precisely
        if error <= 0.01:
            reward += 50.0
            
        return float(reward)

    
    def _to_float(self, val) -> float:
        arr = np.asarray(val)
        return float(arr.reshape(-1)[0]) if arr.size > 0 else 0.0


    def _calculate_reward_enhanced(self, sim_results: dict) -> float:
        f0_val = self._to_float(sim_results.get("f0", 0.0))
        s11_db = self._to_float(sim_results.get("min_s11", 0.0))
        target_f = float(self.target_value)
        sigma_f = self.sigma_f
        sigma_s = self.sigma_s

        # Guard against missing/invalid f0 (e.g. failed simulation returning 0.0)
        if f0_val <= 0.0:
            return 0.0

        s11_mag = 10.0 ** (s11_db / 20.0)
        f0_term = ((f0_val - target_f) ** 2) / (2.0 * (sigma_f ** 2))
        s11_term = (s11_mag ** 2) / (2.0 * (sigma_s ** 2))

        # Exponent is <= 0, so reward is always in (0, 1] and never overflows
        reward = math.exp(-(f0_term))
        print(reward)
        return reward
    def _calculate_reward_enhanced_sqrt(self, sim_results: dict) -> float:
        f0_val = self._to_float(sim_results.get("f0", 0.0))
        s11_db = self._to_float(sim_results.get("min_s11", 0.0))
        target_f = float(self.target_value)
        sigma_f = self.sigma_f
        sigma_s = self.sigma_s

        # Guard against missing/invalid f0 (e.g. failed simulation returning 0.0)
        if f0_val <= 0.0:
            return 0.0

        s11_mag = 10.0 ** (s11_db / 20.0)
        f0_term = ((f0_val - target_f) ** 2) / (2.0 * (sigma_f ** 2))
        s11_term = (s11_mag ** 2) / (2.0 * (sigma_s ** 2))

        # Exponent is <= 0, so reward is always in (0, 1] and never overflows
        reward = -math.sqrt(f0_term + s11_term)
        print(reward)
        return reward

