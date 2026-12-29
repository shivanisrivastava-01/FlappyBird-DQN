from collections import deque  # double-ended queue with an optional maximum length
import random  # used to pick random experiences


class ReplayMemory():
    """Stores past experiences so that the agent can learn from random samples of them."""

    # maxlen: maximum number of experiences to store
    # seed:   optional number that makes the random sampling repeatable
    def __init__(self, maxlen, seed=None):

        # When the memory is full, the oldest experience is removed automatically.
        self.memory = deque([], maxlen=maxlen)

        if seed is not None:
            random.seed(seed)

    def append(self, new_exp):
        # Add one experience: (state, action, next_state, reward, terminated).
        self.memory.append(new_exp)

    def sample(self, sample_size):
        # Return a random selection of experiences.
        return random.sample(self.memory, sample_size)

    def __len__(self):
        # Allows len(memory) to return the number of stored experiences.
        return len(self.memory)
