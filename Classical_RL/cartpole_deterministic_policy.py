import gymnasium as gym

env = gym.make("CartPole-v1", render_mode="human")
episode_rewards = []

for episode in range(25):
    observation, info = env.reset()
    total_reward = 0
    episode_over = False

    while not episode_over:
        if observation[2] > 0:
            action = 1
        else: 
            action = 0
        observation, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        episode_over = terminated or truncated

    episode_rewards.append(total_reward)
    print(f"Episode {episode + 1}: {total_reward} steps")

env.close()

average_reward = sum(episode_rewards) / len(episode_rewards)
print(f"Average over 25 episodes: {average_reward:.1f} steps")