"""Minimal CartPole environment implemented with plain math/numpy.

The dynamics follow the classic cart-pole control problem (Barto, Sutton &
Anderson, 1983), the same formulation used by Gymnasium's CartPole-v1:
a pole is hinged to a cart, the agent pushes the cart left or right, and
the episode ends when the pole tips too far or the cart leaves the track.

State:  [cart position, cart velocity, pole angle (rad), pole angular velocity]
Action: 0 = push left, 1 = push right
Reward: +1 for every step the pole stays up (max 500 steps per episode).
"""

import math

import numpy as np


class CartPole:
    """Self-contained CartPole with Euler integration."""

    GRAVITY = 9.8
    MASS_CART = 1.0
    MASS_POLE = 0.1
    TOTAL_MASS = MASS_CART + MASS_POLE
    HALF_POLE_LENGTH = 0.5
    POLE_MASS_LENGTH = MASS_POLE * HALF_POLE_LENGTH
    FORCE_MAG = 10.0
    TAU = 0.02  # seconds between state updates

    X_THRESHOLD = 2.4
    THETA_THRESHOLD = 12 * math.pi / 180.0  # ~0.2095 rad

    NUM_ACTIONS = 2
    STATE_DIM = 4

    def __init__(self, max_steps: int = 500, seed: int | None = None):
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(4)
        self.steps = 0

    def reset(self) -> np.ndarray:
        self.state = self.rng.uniform(-0.05, 0.05, size=4)
        self.steps = 0
        return self.state.copy()

    def step(self, action: int):
        x, x_dot, theta, theta_dot = self.state
        force = self.FORCE_MAG if action == 1 else -self.FORCE_MAG

        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        temp = (force + self.POLE_MASS_LENGTH * theta_dot**2 * sin_t) / self.TOTAL_MASS
        theta_acc = (self.GRAVITY * sin_t - cos_t * temp) / (
            self.HALF_POLE_LENGTH * (4.0 / 3.0 - self.MASS_POLE * cos_t**2 / self.TOTAL_MASS)
        )
        x_acc = temp - self.POLE_MASS_LENGTH * theta_acc * cos_t / self.TOTAL_MASS

        # Semi-implicit Euler integration.
        x = x + self.TAU * x_dot
        x_dot = x_dot + self.TAU * x_acc
        theta = theta + self.TAU * theta_dot
        theta_dot = theta_dot + self.TAU * theta_acc

        self.state = np.array([x, x_dot, theta, theta_dot])
        self.steps += 1

        terminated = abs(x) > self.X_THRESHOLD or abs(theta) > self.THETA_THRESHOLD
        truncated = self.steps >= self.max_steps
        reward = 1.0
        return self.state.copy(), reward, terminated, truncated
