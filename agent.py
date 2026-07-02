"""Deep Q-learning agents.

Two variants share the same network and exploration schedule:

* ``naive``   -- online deep Q-learning: trains on each transition as it
                 arrives and bootstraps from the *same* network it is
                 updating. This is the setup that breaks in practice.
* ``dqn``     -- full DQN: uniform experience replay decorrelates the
                 training data, and a periodically-synced target network
                 keeps the bootstrap targets stationary between syncs.
"""

import numpy as np

from network import QNetwork
from replay_buffer import ReplayBuffer


class DeepQAgent:
    def __init__(self, state_dim: int, num_actions: int,
                 use_replay: bool = True, use_target: bool = True,
                 gamma: float = 0.99, lr: float = 1e-3,
                 hidden_dim: int = 64, buffer_capacity: int = 20_000,
                 batch_size: int = 64, warmup: int = 500,
                 target_sync_every: int = 500,
                 eps_start: float = 1.0, eps_end: float = 0.05,
                 eps_decay_steps: int = 5_000, seed: int = 0):
        self.num_actions = num_actions
        self.gamma = gamma
        self.use_replay = use_replay
        self.use_target = use_target
        self.batch_size = batch_size
        self.warmup = warmup
        self.target_sync_every = target_sync_every
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps

        self.rng = np.random.default_rng(seed)
        self.online = QNetwork(state_dim, hidden_dim, num_actions, lr=lr, seed=seed)
        self.target = QNetwork(state_dim, hidden_dim, num_actions, lr=lr, seed=seed)
        self.target.set_weights(self.online.get_weights())
        self.buffer = ReplayBuffer(buffer_capacity, state_dim, seed=seed)
        self.total_steps = 0

    # ------------------------------------------------------------------ #
    @property
    def epsilon(self) -> float:
        frac = min(1.0, self.total_steps / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, state: np.ndarray) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.num_actions))
        q = self.online.predict(state[None, :])[0]
        return int(np.argmax(q))

    # ------------------------------------------------------------------ #
    def observe(self, state, action, reward, next_state, done) -> None:
        """Record a transition and (maybe) run one training step."""
        self.total_steps += 1
        self.buffer.add(state, action, reward, next_state, done)

        if self.use_replay:
            if len(self.buffer) >= self.warmup:
                batch = self.buffer.sample(self.batch_size)
                self._train_on(*batch)
        else:
            # Online learning: fit only the most recent transition.
            self._train_on(state[None, :], np.array([action]),
                           np.array([reward]), next_state[None, :],
                           np.array([float(done)]))

        if self.use_target and self.total_steps % self.target_sync_every == 0:
            self.target.set_weights(self.online.get_weights())

    def _train_on(self, states, actions, rewards, next_states, dones) -> None:
        bootstrap_net = self.target if self.use_target else self.online
        next_q = bootstrap_net.predict(next_states)
        targets = rewards + self.gamma * (1.0 - dones) * next_q.max(axis=1)
        self.online.train_step(states, actions, targets)
