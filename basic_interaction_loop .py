import gymnasium as gym
### WRITE YOUR CODE HERE
env = gym.make('Taxi-v4',render_mode='human')
env.reset()
env.render()
n_steps = 20
total_reward= 0
for i in range(n_steps):
    action = env.action_space.sample()
    obs,reward,terminated,truncated,_ = env.step(action)
    total_reward += reward
    env.render()
    if terminated or truncated:
        break

print("Total reward:", total_reward)
input()
env.close()
