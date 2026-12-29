"""Play Flappy Bird yourself. Press the space bar to flap."""

import gymnasium as gym
import flappy_bird_gymnasium  # registers the FlappyBird-v0 environment
import pygame

# Create the game with a visible window and start a new game.
env = gym.make("FlappyBird-v0", render_mode="human")
stste, info = env.reset()
done = False
pygame.init()
screen = pygame.display.get_surface()

# Repeat for every frame until the game ends.
while not done:
    action = 0  # 0 = do nothing

    # Check for keyboard and window events.
    for event in pygame.event.get():
        if event.type == pygame.QUIT:  # the window's close button was clicked
            done = True
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                action = 1  # 1 = flap

    # Send the action to the game and draw the next frame.
    state, reward, done, truncated, info = env.step(action)
    env.render()

env.close()
pygame.quit()
