"""A tiny fully-connected Q-network with manual backprop and Adam.

No autograd frameworks: forward pass, gradients, and the optimizer are all
written out explicitly so every moving part of DQN stays visible.

Architecture: state -> Linear -> ReLU -> Linear -> ReLU -> Linear -> Q-values
"""

import numpy as np


class QNetwork:
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 lr: float = 1e-3, seed: int = 0):
        rng = np.random.default_rng(seed)

        def glorot(fan_in, fan_out):
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            return rng.uniform(-limit, limit, size=(fan_in, fan_out))

        self.params = {
            "W1": glorot(input_dim, hidden_dim), "b1": np.zeros(hidden_dim),
            "W2": glorot(hidden_dim, hidden_dim), "b2": np.zeros(hidden_dim),
            "W3": glorot(hidden_dim, output_dim), "b3": np.zeros(output_dim),
        }

        # Adam state.
        self.lr = lr
        self.beta1, self.beta2, self.eps = 0.9, 0.999, 1e-8
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}

    # ------------------------------------------------------------------ #
    def forward(self, x: np.ndarray):
        """x: (batch, input_dim) -> (q_values, cache for backprop)."""
        p = self.params
        z1 = x @ p["W1"] + p["b1"]
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ p["W2"] + p["b2"]
        a2 = np.maximum(z2, 0.0)
        q = a2 @ p["W3"] + p["b3"]
        cache = (x, z1, a1, z2, a2)
        return q, cache

    def predict(self, x: np.ndarray) -> np.ndarray:
        q, _ = self.forward(x)
        return q

    # ------------------------------------------------------------------ #
    def train_step(self, states: np.ndarray, actions: np.ndarray,
                   targets: np.ndarray) -> float:
        """One gradient step on MSE between Q(s, a) and the TD targets."""
        batch = states.shape[0]
        q, cache = self.forward(states)
        x, z1, a1, z2, a2 = cache

        q_selected = q[np.arange(batch), actions]
        td_error = q_selected - targets
        loss = float(np.mean(td_error**2))

        # Gradient of the loss w.r.t. the network output (only the taken
        # action's Q-value receives gradient).
        dq = np.zeros_like(q)
        dq[np.arange(batch), actions] = 2.0 * td_error / batch

        p = self.params
        grads = {}
        grads["W3"] = a2.T @ dq
        grads["b3"] = dq.sum(axis=0)
        da2 = dq @ p["W3"].T
        dz2 = da2 * (z2 > 0)
        grads["W2"] = a1.T @ dz2
        grads["b2"] = dz2.sum(axis=0)
        da1 = dz2 @ p["W2"].T
        dz1 = da1 * (z1 > 0)
        grads["W1"] = x.T @ dz1
        grads["b1"] = dz1.sum(axis=0)

        self._adam_update(grads)
        return loss

    def _adam_update(self, grads: dict) -> None:
        self.t += 1
        for k in self.params:
            g = grads[k]
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * g**2
            m_hat = self.m[k] / (1 - self.beta1**self.t)
            v_hat = self.v[k] / (1 - self.beta2**self.t)
            self.params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    # ------------------------------------------------------------------ #
    def get_weights(self) -> dict:
        return {k: v.copy() for k, v in self.params.items()}

    def set_weights(self, weights: dict) -> None:
        for k, v in weights.items():
            self.params[k] = v.copy()
