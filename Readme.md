# Self-Driving Taxi Agent: Q-learning vs SARSA

Reinforcement learning agents that learn to be taxi drivers: find the passenger, pick them up, and drop them off at the right destination in as few steps as possible. Both algorithms are implemented **from scratch** in Python (NumPy) and compared on the Gymnasium Taxi environment.

<img width="638" height="402" alt="Screenshot 2026-12-01 at 1 01 24 PM" src="https://github.com/user-attachments/assets/aa8e3487-cde3-448d-a98a-a5ac015d3d36" />



## Overview

Reinforcement learning (RL) trains an agent to behave well in an environment by acting, receiving rewards, and improving its policy to maximize cumulative reward. This project covers:

1. **The Gymnasium API and the Taxi environment**: states, actions, rewards, and the agent-environment interaction loop.
2. **Q-learning** (off-policy): train, tune hyperparameters, plot the learning curve, and watch the learned policy in the GUI.
3. **SARSA** (on-policy): train, test, and compare with Q-learning.

*This project follows a guided RL curriculum; the evaluation and failure analysis in the Results section are my own extension.*

## Q-learning vs SARSA

| | Q-learning | SARSA |
|---|---|---|
| Type | Off-policy | On-policy |
| Update target | `r + γ · max_a' Q(s', a')` | `r + γ · Q(s', a')`, where `a'` is the action actually chosen next |
| Learns | The value of the greedy (optimal) policy | The value of the policy it is actually following, exploration included |
| Tendency | Faster convergence, ignores exploration risk | More conservative, can take longer to converge |

Both use an epsilon-greedy policy to balance **exploration** (trying new actions) and **exploitation** (using the best-known action).

## The Taxi Environment

A 5x5 grid world with four pickup/dropoff locations (`[Taxi-v4]`, whichever you pass to `gym.make`).

- **States:** 500 (taxi position × passenger location × destination)
- **Actions (6):** south, north, east, west, pickup, dropoff
- **Rewards:** `-1` per step, `+20` for a successful dropoff, `-10` for an illegal pickup or dropoff
- **Episode limit:** 200 steps

A near-optimal episode scores about **+8**. An episode that runs all 200 steps without a successful dropoff scores **-200**.

## Project Structure

```
SelfDriving-Taxi agent/
├── taxi_env.py                 # Task 1: explore the Taxi environment
├── basic_interaction_loop .py  # Task 2: basic agent-environment interaction loop
├── q_learning_agent.py         # Task 3: Q-learning agent implementation
├── main.py                     # Tasks 4-7: train, tune, plot, and demo the Q-learning agent
├── sarsa_agent.py              # Task 8: SARSA agent implementation
├── main (1).py                 # Task 9: train and test the SARSA agent
├── requirements.txt
├── Readme.md
└── *.png                       # Output plots (learning curves, comparison chart)
```

## Getting Started

```bash
git clone [your-repo-url]
cd "SelfDriving-Taxi agent"
pip install -r requirements.txt
```

Dependencies: `gymnasium`, `numpy`, `matplotlib`.

### Run

```bash
# Explore the environment and the basic interaction loop
python taxi_env.py
python "basic_interaction_loop .py"

# Train and evaluate Q-learning
python main.py

# Train and evaluate SARSA
python "main (1).py"
```

The Taxi environment has a GUI, so the interaction loop and the learned policy open a window when run.

<img width="541" height="487" alt="Screenshot 2026-12-11 at 5 19 24 PM" src="https://github.com/user-attachments/assets/087f5206-feab-445b-a399-b986e4c41eaf" />


### Compare both agents

Save each returns list after its training run, then plot them together:

```python
plot_returns({'Q-learning': q_returns, 'SARSA': sarsa_returns},
             file_name='qlearning_vs_sarsa.png')
```

The plot shows the raw per-episode return (faint) and a 50-episode moving average (bold).

## Hyperparameters

| Parameter | Value |
|---|---|
| Episodes | `[1000]` |
| Learning rate (α) | `[ ]` |
| Discount factor (γ) | `[ ]` |
| Epsilon (start → end) | `[ ]` |
| Epsilon decay | `[ ]` |

## Results

### Q-learning

- Returns start around **-800** (random wandering and illegal moves).
- Rapid improvement between episodes ~200 and ~400.
- Converges to roughly **0 to +10** by episode ~400 and stays stable.

### SARSA

- Learns at a similar pace early on, climbing steadily from about -770.
- The 50-episode average stalls around **-90 to -100** after episode ~500.
- Failure analysis of the last 500 training episodes: **53% hit the 200-step limit** (return of exactly -200), while the successful episodes average **+7.9**. The agent learned a near-optimal policy for some situations and gets stuck in loops in others.

| Metric (last 500 episodes) | Q-learning | SARSA (before fix) | SARSA (after fix) |
|---|---|---|---|
| Failure rate | `[ ]` | 53.2% | `[ ]` |
| Mean return, successful episodes | `[ ]` | +7.94 | `[ ]` |
| Mean return, all episodes | `[ ]` | about -100 | `[ ]` |

## Key Takeaways

- **Raw learning curves can hide failures.** A moving average plus a failure-rate check exposed a problem the plain curve made look like convergence.
- **Exploration settings matter.** Epsilon decay and its floor strongly affect whether an on-policy agent can escape loops.
- **Reward design explains behavior.** A failed episode scores exactly -200 because the agent takes legal but useless moves, not illegal ones.
- **Evaluate greedily.** Training returns include exploration, so final comparisons should use epsilon = 0.

## Debugging Notes (SARSA)

Things to check for the high failure rate:

- Epsilon schedule: make sure it does not decay to ~0 too early (use a floor such as `0.05`).
- Action selection: `a'` must be chosen epsilon-greedily from `s'` before the update, then reused as the next action.
- Terminal handling: do not bootstrap from `Q(s', a')` when the episode terminates.
- Training length: 1,000 episodes may be too short for 500 states × 6 actions.

## Future Work

- [ ] Fix and re-evaluate the SARSA failure rate
- [ ] Greedy evaluation over 100+ episodes for both agents
- [ ] Slower epsilon decay and longer training runs
- [ ] Hyperparameter sweep (α, γ, epsilon)
- [ ] Extensions: traffic, multiple passengers, or a custom grid
- [ ] Deep Q-Network (DQN) version

## What I Learned

- The theory behind Q-learning and SARSA, and how on-policy and off-policy methods differ in practice.
- Implementing both algorithms from scratch with NumPy, Matplotlib, and Gymnasium.
- Working with a standard RL benchmark, tuning learning rate, discount factor, and exploration policy, and evaluating agents with more than a single reward curve.

## Tech Stack

Python · NumPy · Matplotlib · Gymnasium

## Author
Deep Sharma 
