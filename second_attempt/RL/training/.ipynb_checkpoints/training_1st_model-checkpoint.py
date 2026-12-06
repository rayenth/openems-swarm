import AntennaPolicy
import ..environment.AntennaEnvironment



# 2. Initialize Environment and PyTorch Model
bridge = Simulation_bridge()
env = AntennaEnvironment(simulator_bridge=bridge, target_metric_name="f0", target_value=2.45e9)

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

policy = AntennaPolicy(state_dim, action_dim)
optimizer = optim.Adam(policy.parameters(), lr=1e-3)

# 3. Training Loop
num_episodes = 10
max_steps = 20

for episode in range(num_episodes):
    obs, info = env.reset()
    state = torch.FloatTensor(obs)
    
    episode_reward = 0
    
    for step in range(max_steps):
        # Forward pass through PyTorch network to get action mean
        action_mean = policy(state)
        
        # Add a bit of exploration noise (normal distribution)
        dist = torch.distributions.Normal(action_mean, torch.exp(policy.log_std))
        action = dist.sample()
        
        # Clip action to match your Gymnasium action_space low/high bounds
        action_np = torch.clamp(action, env.action_space.low[0], env.action_space.high[0]).detach().numpy()
        
        # Step the Gymnasium environment (triggers your OpenEMS simulation bridge)
        next_obs, reward, terminated, truncated, info = env.step(action_np)
        
        episode_reward += reward
        state = torch.FloatTensor(next_obs)
        
        if terminated or truncated:
            break
            
    print(f"Episode {episode + 1} finished with Total Reward: {episode_reward:.2f}")