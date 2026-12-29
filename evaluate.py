"""
Test a saved model over many games, without a game window or training.

Usage: python evaluate.py flappybirdv1 --games 100
"""

import argparse
import os
import statistics

import flappy_bird_gymnasium
import gymnasium as gym
import torch

from dqn import DQN

MAX_REWARD = 1000  # stop a game here, same as reward_threshold in parameters.yaml


def evaluate(param_set, games):
    weights = list(torch.load(os.path.join("runs", f"{param_set}.pt"), map_location="cpu").values())
    num_states = weights[0].shape[1]  # 180 for the first version, 12 for the improved one

    env = gym.make("FlappyBird-v0", use_lidar=(num_states == 180))
    model = DQN(num_states, int(env.action_space.n))
    model.load_state_dict(dict(zip(model.state_dict().keys(), weights)))
    model.eval()

    pipes = []
    for game in range(games):
        state, _ = env.reset(seed=game)  # fixed seeds, so the result can be repeated
        done, total_reward = False, 0
        while not done and total_reward < MAX_REWARD:
            with torch.no_grad():
                q_values = model(torch.tensor(state, dtype=torch.float).unsqueeze(0))
            state, reward, terminated, truncated, info = env.step(q_values.argmax().item())
            total_reward += reward
            done = terminated or truncated
        pipes.append(info["score"])
    env.close()

    print(f"{param_set}: {games} games")
    print(f"average pipes : {statistics.mean(pipes):.2f}")
    print(f"median pipes  : {statistics.median(pipes):.1f}")
    print(f"best game     : {max(pipes)}")
    print(f"games with 0  : {pipes.count(0)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained model.")
    parser.add_argument("hyperparameters", help="parameter set name, e.g. flappybirdv1")
    parser.add_argument("--games", type=int, default=100)
    args = parser.parse_args()
    evaluate(args.hyperparameters, args.games)
