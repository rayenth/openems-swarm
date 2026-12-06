# RL for Patch Antenna Design (openEMS)

Reinforcement learning environment that wraps an openEMS simulation bridge, trained with a PyTorch policy and tracked with MLflow on DagsHub.

**Goal:** starting from a published patch antenna design, find a design within the paper's dimension constraints that matches or beats the paper's reported performance (first target: f0 = 2.45 GHz).

> Status: work in progress. Statements below marked *(unverified)* were not checked against your full code or by running it.

---

## 1. Project structure (as seen in this session)

| File | Role |
|---|---|
| `environment/AntennaEnvironment.py` | Gymnasium environment: action space, observation, reward, termination |
| `environment/Simulation_bridge.py` | Wraps openEMS (not reviewed, so its behavior is *unverified*) |
| `training/AntennaPolicy.py` | PyTorch Gaussian policy (MLP 64x64) + checkpoint loading |
| `training/DagsHubLogger.py` | `connect_dagshub`, `save_run`, `save_episode`, `save_model` |
| `training/LocalLogger.py` | `save_model_locally` |
| training script (the file containing the episode loop; its name was not shown) | Training loop |

---

## 2. Research framing

- Searches found no published paper or public GitHub repo using an openEMS-based RL environment, and no RL announcement from the openEMS authors. This is limited search evidence, so in the report write *"to the best of our knowledge, no prior openEMS-based RL environment was found"*, not *"none exists"*.
- Related published work found (all use other solvers or formulations): Wei et al., IEEE TAP (knowledge-informed RL + imitation learning); KBDRL patch antenna bandwidth letter (IEEE); soft-constrained RL for antenna optimization (Chalmers); Lizarraga & Herrera (curved-surface antennas, NEC2-based environment); CNN-aided RL for antenna topology (ACES journal).
- The thesis contribution should not depend on beating the paper. Contributions that hold regardless: the reusable open-source environment, the MDP formalization, the reproducible MLflow pipeline, and honest baseline comparisons.

### Theory chapter: the MDP

- Define the tuple (S, A, P, R, gamma) explicitly, including the initial state distribution (what `reset()` returns).
- Justify: Markov property, reward as a function of (s, a, s'), full observability, well-defined episodes (termination vs truncation), bounded spaces.
- Verify empirically: determinism test, history-independence test, mesh/numerical sensitivity.
- Staged reward method (f0 first, then another metric inside the f0 interval) is a form of **curriculum learning** / **lexicographic optimization**. Each stage is formally a different MDP, or the stage index goes in the state.
- Be honest about limits: convergence guarantees for deep RL with neural networks are not established in general.

### Evidence plan ("proof of getting closer")

1. Reproduce the paper's antenna in openEMS first. That result is the baseline.
2. Fix the success metric and constraints before training.
3. Log in MLflow: best-so-far metric vs. simulation count, episode return, constraint violations, distance to baseline, best design as an artifact. Use 3 to 5 seeds.
4. Compare against random search and a classical optimizer (Bayesian optimization, CMA-ES, or GA) with the same simulation budget.
5. Re-simulate the final design on a finer mesh, and inspect it for reward hacking.

---

## 3. Bugs found in the training code and fixes

| # | Problem | Fix |
|---|---|---|
| 1 | No loss / `backward()` / `optimizer.step()`: the policy never learned | Add the update step (see below) |
| 2 | `env.reset()` called once, before the loops: later episodes were already truncated, so training ended early | Call `reset()` at the start of every episode |
| 3 | Clamp used `low[0]` / `high[0]` (length bounds) for all 3 actions | Normalize actions to [-1, 1] and map to physical bounds inside the env |
| 4 | Raw observation values (f0 ~ 2.45e9) fed to the network: saturated outputs, probable cause of the repeated results | Use normalized observations (f0 / target, relative error, step / max steps) |
| 5 | Reward in Hz and success threshold of 0.01 Hz | Use relative error; threshold about 0.004 (about 10 MHz at 2.45 GHz); rescale the bonus |
| 6 | Logged params (lr, hidden_dim, max_steps) did not match the real values | Log values from the actual variables |
| 7 | No metrics logged to MLflow | Call `mlflow.log_metric("episode_reward", ..., step=episode)` |
| 8 | Loop loaded `policy_trial_0.pt` and saved over it: every run restarted from the same weights | Start fresh, or resume deliberately |
| 9 | `sim_results is None` printed a debug line, then crashed on the next line | Return a penalty and end the episode |

Minimal REINFORCE update (inside the episode loop):

```python
optimizer.zero_grad()   # clear old gradients
loss.backward()         # compute gradients
optimizer.step()        # change the weights  <- this is where learning happens
```

**Design issue still open:** with absolute-dimension actions, reward depends only on the action, so the problem is a one-step optimization (contextual bandit). For a truly sequential MDP, use incremental actions (small changes to the current geometry) with the current dimensions in the observation, or add a goal-conditioned target frequency.

---

## 4. Training parameters (guidance, not requirements)

- Total simulations = episodes x steps per episode. Choose it from how long one openEMS run takes.
- Starting values: 10 to 20 steps per episode, 100 to 300 episodes. Pilot first (about 20 episodes x 10 steps).
- 1000 steps per episode is generally bad here: one update per 1000 simulations (REINFORCE), noisy credit assignment, wasted samples if the problem is bandit-like, and high cost.
- Note: the env's `max_steps_per_episode = 50` truncates before the loop's `max_steps = 1000` is reached.
- Stop with a budget, a plateau rule (moving average of reward), or a success rule. Save the best checkpoint, not just the last.
- The 64x64 MLP is large enough for a 3-input / 3-output smooth mapping.
- Do a random-policy test first (about 100 random actions, plot reward and f0) to confirm the reward gives a usable signal.

---

## 5. Algorithms mentioned

| Algorithm | Type | When it updates | Advantages | Notes for this project |
|---|---|---|---|---|
| **REINFORCE** | On-policy policy gradient | Once per episode | Simple; easy to write and explain in a thesis | Noisy; sample-inefficient; slow with long episodes |
| **A2C** (actor-critic) | On-policy | Every few steps | Lower variance than REINFORCE thanks to a value baseline | Needs a critic network |
| **PPO** | On-policy | Per batch of steps (e.g. 2048), several passes | Stable, widely used, robust to hyperparameters | Collects a batch before the first update, so a very small step budget gives few updates |
| **SAC** | Off-policy, continuous actions | Every step, from a replay buffer | Sample-efficient (reuses old simulations); built-in exploration through entropy | My suggestion for expensive openEMS runs |
| **TD3 / DDPG** | Off-policy, continuous actions | Every step, from a replay buffer | Sample-efficient; deterministic policy | Needs explicit action noise; DDPG is less stable than TD3 |
| **DQN** | Off-policy, discrete actions | Every step, from a replay buffer | Sample-efficient with discrete actions | Needs discrete actions (for example up/down steps per parameter); your current action space is continuous |

Which is best for your problem is untested. Comparing two of them under the same simulation budget would be a reasonable thesis experiment.

---

## 6. Which file to change to switch algorithms

**Staying with your own PyTorch code (REINFORCE -> actor-critic or PPO written by hand):**
- Training script: replace the loss and update logic.
- `training/AntennaPolicy.py`: add a value (critic) head or a separate critic class.

**Switching to a library (Stable-Baselines3: PPO, SAC, TD3, A2C, DQN):**
- Training script: replace the manual loop with something like `SAC("MlpPolicy", env).learn(total_timesteps=N)`.
- `training/AntennaPolicy.py`: no longer used for training, since the library builds its own networks. Keep it only if you want your custom architecture.
- `environment/AntennaEnvironment.py`: the Gymnasium API is already followed, so little or no change. SAC/TD3/PPO require a continuous Box action space; the normalized [-1, 1] actions suit them. DQN would need a `Discrete` action space.
- `training/DagsHubLogger.py`: add an SB3 callback that sends episode reward and best-design metrics to MLflow.
- `environment/Simulation_bridge.py`: unchanged.

---

## 7. MLflow / DagsHub notes

- Tracking URI is the server address (a DagsHub `.mlflow` URL, or a local `./mlruns` if never set). Metrics and params are linked to a **run**, as are the model artifacts.
- Call `mlflow.start_run` **once** per training job, not per episode. Run names do not need to be unique (the run ID is the real identifier), so add seed/time to the name for readable charts.
- If metrics appear but the model does not: make sure `save_model` is called inside the same run, and check `MlflowClient().list_artifacts(run_id)` to see whether the upload worked. Whether DagsHub supports MLflow 3.x logged-model endpoints is *unverified*; try `artifact_path=` if `name=` misbehaves.
- Print `run.info.run_id` at the start of each run so you can match runs to charts.

---

## 8. Open items

- Review `Simulation_bridge.py` (None returns, stale output folders, `f0` sanity across geometries).
- Decide: bandit-like absolute actions vs. incremental-action sequential MDP.
- Reproduce the paper's antenna in openEMS and fix the baseline metrics.
- Run the random-policy test, then a pilot run, then multi-seed experiments with baselines.
- Run the MDP verification tests for the thesis theory chapter.
- Confirm thesis expectations with your supervisor.