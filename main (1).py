import gymnasium as gym
import numpy as np 
import matplotlib.pyplot as plt
from sarsa_agent import SARSAAgent

# WRITE YOUR CODE HERE
def train_agent(agent,env,n_episodes,eval_interval=100):
    returns = []
    best_avg_return = -np.inf
    for episode in range(n_episodes):
        obs,_ = env.reset()
        done = False
        n_steps = 0 
        total_reward = 0
        while not done:
            action = agent.get_action(obs)
            next_obs,rewards,terminated,truncated,_ = env.step(action)
            agent.update(obs,action,rewards,terminated,next_obs)
            obs = next_obs
            done = terminated or truncated

            n_steps += 1
            total_reward += rewards
        
        agent.decay_epsilon()
        returns.append(total_reward)
        if episode>= eval_interval:
            avg_return = np.mean(returns[episode-eval_interval:episode])
            if avg_return > best_avg_return:    
                best_avg_return = avg_return
        if episode % eval_interval == 0 and episode > 0:
            print(f'Episode {episode}: best average return = {best_avg_return}')

    return returns
    



#hyperparameters
n_episodes = 1000
learning_rate = 0.5
discount_factor = 0.95
initial_epsilon = 1.0
final_epsilon = 0
epsilon_decay = (initial_epsilon-final_epsilon)/(n_episodes/2)

#create an env

env = gym.make('Taxi-v4')

# agent = QLearningAgent(
#     env = env,
#     learning_rate = learning_rate,
#     initial_epsilon = initial_epsilon,
#     epsilon_decay= epsilon_decay,
#     final_epsilon = final_epsilon
# )
agent = SARSAAgent(
    env = env,
    learning_rate = learning_rate, 
    initial_epsilon = initial_epsilon, 
    epsilon_decay = epsilon_decay, 
    final_epsilon = final_epsilon
    )

#train the agent 
returns = train_agent(agent, env, n_episodes)

def plot_returns(returns, file_name):
    plt.plot(np.arange(len(returns)),returns)
    plt.title('Episode returns')
    plt.xlabel('Episode')
    plt.ylabel('Return')
    plt.savefig(file_name)
    plt.show()
plot_returns(returns, file_name='sarsa_learning_curve.png')

def show_policy(agent,env):
    agent.epsilon = 0
    obs,_ = env.reset()
    done = False 

    while not done:
        action = agent.get_action(obs)
        next_obs,_,terminated,truncated,_ = env.step(action)
        env.render()
        done = terminated or truncated
        obs = next_obs

def moving_average(x, window=50):
    return np.convolve(x, np.ones(window) / window, mode='valid')

def plot_returns(returns_dict, file_name, window=50):
    plt.figure(figsize=(10, 6))
    for i, (label, returns) in enumerate(returns_dict.items()):
        color = f'C{i}'
        # faint raw curve
        plt.plot(returns, alpha=0.2, color=color)
        # bold smoothed curve
        smooth = moving_average(returns, window)
        plt.plot(np.arange(window - 1, len(returns)), smooth,
                 color=color, linewidth=2, label=f'{label} ({window}-ep avg)')
    plt.title('Taxi-v4: Q-learning vs SARSA')
    plt.xlabel('Episode')
    plt.ylabel('Return per episode')
    plt.ylim(-900, 30)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(file_name, dpi=200)
    plt.show()

sarsa_returns = returns.copy()
plot_returns({'SARSA': sarsa_returns},
             file_name='sarsa.png')



#env = gym.make('Taxi-v4', render_mode='human')
#show_policy(agent, env)
#Plot a 50-episode moving average. It will show what fraction of episodes succeed and make the two curves comparable.
#Run a greedy evaluation (epsilon = 0) over, say, 100 episodes for each agent and report average return and success rate. Training curves include exploration, so this is the fairer comparison.
#Try a slower epsilon decay or a longer run and see if the -200 floor disappears.

returns = np.array(sarsa_returns)
print("Failed episodes (last 500):", np.mean(returns[-500:] <= -200))
print("Mean return of successful episodes:", returns[-500:][returns[-500:] > -200].mean())