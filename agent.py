"""
Deep Q-Network (DQN) agent for Flappy Bird.

Train:  python agent.py flappybirdv1 --train
Play:   python agent.py flappybirdv1
"""

import flappy_bird_gymnasium  # registers the FlappyBird-v0 environment
import gymnasium as gym
from dqn import DQN
import itertools  # used to run an endless episode loop
from experience_replay import ReplayMemory
import yaml
import torch
import torch.optim as optim
import torch.nn as nn
import os
import argparse
import random
from collections import deque

# Choose the fastest available device: Apple GPU, NVIDIA GPU, or CPU.
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


# Folder for the training logs and saved models.
RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)


class Agent:

    def __init__(self, param_set):
        # Name of the settings group to use, e.g. "flappybirdv1".
        self.param_set = param_set

        # Load the chosen group of settings from parameters.yaml.
        with open("parameters.yaml", "r") as f:
            all_param_set = yaml.safe_load(f)
            params = all_param_set[param_set]

        self.alpha = params["alpha"]  # learning rate
        self.gamma = params["gamma"]  # discount factor for future rewards
        self.epsilon_init = params["epsilon_init"]  # starting chance of a random action
        self.epsilon_min = params["epsilon_min"]  # lowest chance of a random action
        self.epsilon_decay = params["epsilon_decay"]  # epsilon is multiplied by this after each episode
        self.replay_memory_size = params["replay_memory_size"]  # maximum number of stored experiences
        self.mini_batch_size = params["mini_batch_size"]  # experiences used in each learning step
        self.reward_threshold = params["reward_threshold"]  # an episode ends if it reaches this reward
        self.network_sync_rate = params["network_sync_rate"]  # steps between target network updates
        self.loss_fn = nn.MSELoss()
        self.optimizer = None  # created in run(), only when training

        # Each settings group has its own log file and model file.
        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.pt")

    def run(self, is_training=True, render=False):
        # Training runs without a game window (render=False) because it is much faster.
        # use_lidar=False gives 12 values (pipe positions and the bird's height, velocity
        # and rotation) instead of 180 LIDAR distance readings.
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None, use_lidar=False)
        num_states = env.observation_space.shape[0]  # network input size
        num_actions = env.action_space.n  # network output size: do nothing or flap

        # The policy network takes a state and predicts one Q-value per action.
        policy_dqn = DQN(num_states, num_actions).to(device)

        if is_training:
            memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init

            # The target network starts as an exact copy of the policy network.
            # It is updated less often, which keeps the learning target stable.
            target_dqn = DQN(num_states, num_actions).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())

            steps = 0  # steps since the target network was last updated
            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)

            best_reward = float("-inf")  # best 50-episode average so far
            recent_rewards = deque(maxlen=50)  # rewards of the last 50 episodes

        else:
            # Load the best saved model and switch it to evaluation mode.
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE, map_location=device))
            policy_dqn.eval()

        # Play episodes until the program is stopped with Ctrl+C.
        for episode in itertools.count():
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float, device=device)

            episode_reward = 0
            terminated = False

            # Play one episode: until the bird crashes or reaches the reward threshold.
            while (not terminated and episode_reward < self.reward_threshold):
                # Epsilon-greedy: sometimes explore with a random action...
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()
                    action = torch.tensor(action, dtype=torch.long, device=device)

                # ...otherwise choose the action with the highest predicted Q-value.
                else:
                    with torch.no_grad():
                        action = policy_dqn(state.unsqueeze(dim=0)).argmax()

                # Perform the action and observe the result.
                next_state, reward, terminated, truncated, info = env.step(action.item())

                terminated = terminated or truncated
                episode_reward += reward

                # Convert the results to tensors for the network.
                reward = torch.tensor(reward, dtype=torch.float, device=device)
                next_state = torch.tensor(next_state, dtype=torch.float, device=device)

                if is_training:
                    # Store this experience in the replay memory.
                    memory.append((state, action, next_state, reward, terminated))
                    steps += 1

                state = next_state

                # Start learning once the memory holds more than one mini-batch.
                if is_training and len(memory) > self.mini_batch_size:
                    # Random samples avoid learning only from similar, consecutive steps.
                    mini_batch = memory.sample(self.mini_batch_size)
                    self.optimize(mini_batch, policy_dqn, target_dqn)

                    # Copy the policy network into the target network at regular intervals.
                    if steps > self.network_sync_rate:
                        target_dqn.load_state_dict(policy_dqn.state_dict())
                        steps = 0

            print(f"episode {episode+1} with  its total rewards = {episode_reward:.1f}" + (f" & epsilon value : {epsilon:.3f}" if is_training else ""))

            if is_training:
                # Reduce exploration after each episode, but never below epsilon_min.
                epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)

                recent_rewards.append(episode_reward)
                average_reward = sum(recent_rewards) / len(recent_rewards)

                # Save the model when its 50-episode average improves. An average is
                # more reliable than a single score, which could just be a lucky game.
                if len(recent_rewards) == 50 and average_reward > best_reward:
                    log_msg = f"best average reward = {average_reward:.2f} for episode= {episode+1}"

                    with open(self.LOG_FILE, "a") as f:
                        f.write(log_msg + "\n")

                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    best_reward = average_reward

        env.close()

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        """Update the policy network using one mini-batch of experiences."""

        # Separate the experiences into states, actions, and so on.
        states, actions, next_states, rewards, terminations = zip(*mini_batch)

        # Combine each group into one tensor, so the whole batch is processed at once.
        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations, dtype=torch.float, device=device)

        # Target Q-value (Bellman equation):
        #   episode continues: reward + gamma * highest Q-value of the next state
        #   episode ended:     reward only, because (1 - terminations) is 0
        with torch.no_grad():
            target_q = rewards + (1 - terminations) * self.gamma * target_dqn(next_states).max(dim=1)[0]

        # Q-value that the policy network predicts for the action that was taken.
        current_Q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze(dim=1)

        # Measure the difference between the predicted and target Q-values.
        loss = self.loss_fn(current_Q, target_q)

        # Clear old gradients, calculate new ones, and update the network weights.
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


# This part runs only when the file is executed directly, not when it is imported.
if __name__ == "__main__":

    # Read the settings group name and the optional --train flag from the command line.
    parser = argparse.ArgumentParser(description='Train or test model.')
    parser.add_argument('hyperparameters', help='')
    parser.add_argument('--train', help='Training mode', action='store_true')
    args = parser.parse_args()

    dql = Agent(param_set=args.hyperparameters)

    if args.train:
        dql.run(is_training=True)
    else:
        # Play with the saved model and show the game window.
        dql.run(is_training=False, render=True)
