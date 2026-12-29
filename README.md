# Flappy Bird with Deep Q-Learning

A Deep Q-Network (DQN) agent in PyTorch that learns to play Flappy Bird from rewards and penalties, without human gameplay demonstrations.

<img src="assets/demo.gif" width="260" alt="The trained agent passing its 100th pipe">

*The trained agent near the end of a 113-pipe game, in real time.*

## Results

Each saved model played 100 games with the same fixed random seeds and no random actions:

| | First version (`flappybirdv0`) | Improved version (`flappybirdv1`) |
|---|---|---|
| Average pipes per game | 0.14 | **38.23** |
| Median pipes per game | 0 | **29** |
| Best game | 2 | **212** |
| Games with 0 pipes | 88 | **0** |

Games stop at a total reward of 1000. No game reached that limit.

![Best 50-game average reward during training](assets/training_curve.png)

The improved version trained for 11,261 episodes. The saved model is from episode 7,356, which had the best 50-game average reward (67.82).

## What changed between the two versions

| | First version | Improved version |
|---|---|---|
| Input | 180 LIDAR readings | 12 values (pipe positions, bird height, velocity, rotation) |
| Learning rate | 0.001 | 0.0003 |
| Target network sync | about every 10 steps | about every 500 steps |
| Epsilon decay | 0.991 | 0.995 |
| Minimum epsilon | 0.05 | 0.01 |
| Model saved on | best single game | best 50-game average |

These were changed together, so the effect of each one has not been measured separately.

## How it works

- **Q-network:** one hidden layer of 256 units with ReLU, and one output per action (do nothing, flap)
- **Experience replay:** learns from random batches of 32 past steps, with a memory of 100,000
- **Target network:** a slower copy of the Q-network that keeps the learning target stable
- **Epsilon-greedy:** starts with random actions and slowly relies more on what it has learned

| Event | Reward |
|---|---|
| Each frame alive | +0.1 |
| Passing a pipe | +1.0 |
| Touching the top of the screen | -0.5 |
| Dying | -1.0 |

## Run it

```bash
pip install -r requirements.txt
```

Watch the trained agent play (press Ctrl+C to stop):

```bash
python agent.py flappybirdv1
```

Repeat the 100-game test:

```bash
python evaluate.py flappybirdv1 --games 100
```

Play the game yourself with the space bar:

```bash
python game_flappy_bird.py
```

Train from the start (this **overwrites** `runs/flappybirdv1.pt`, and runs until you press Ctrl+C):

```bash
python agent.py flappybirdv1 --train
```

`agent.py` now uses the 12-value input, so it cannot load the older `flappybirdv0` model. Use `python evaluate.py flappybirdv0` to test that one.

## Files

| File | Purpose |
|---|---|
| `agent.py` | Training and playing |
| `dqn.py` | The neural network |
| `experience_replay.py` | Replay memory |
| `parameters.yaml` | Settings for both versions |
| `evaluate.py` | Tests a saved model over many games |
| `game_flappy_bird.py` | Play the game yourself |
| `runs/` | Saved models and training logs |

## Next steps

- Change one setting at a time to see which one matters most
- Compare with Double DQN
- Apply reinforcement learning to a robot arm in MuJoCo

## Author

Shivani Srivastava
