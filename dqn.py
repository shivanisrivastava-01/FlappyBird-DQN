import torch
import torch.nn as nn


class DQN(nn.Module):
    """Neural network that predicts a Q-value for each possible action."""

    # state_dim:  number of input values that describe the game
    # action_dim: number of possible actions (do nothing or flap)
    # hidden_dim: number of neurons in the hidden layer
    def __init__(self, state_dim=12, action_dim=2, hidden_dim=256):
        super(DQN, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),  # input layer to hidden layer
            nn.ReLU(),  # activation function, lets the network learn non-linear patterns
            nn.Linear(hidden_dim, action_dim)  # hidden layer to one Q-value per action
        )

    def forward(self, x):
        # x is a batch of states. The output holds the Q-values for each state.
        return self.model(x)
