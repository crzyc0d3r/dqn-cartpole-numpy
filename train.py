"""Train naive online deep Q-learning vs. full DQN on CartPole.

Runs both agents with identical hyperparameters and seeds, prints progress,
and saves a learning-curve comparison to ``dqn_vs_naive.png``.

Usage:
    python train.py [--episodes 250] [--seed 0]
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agent import DeepQAgent
from cartpole import CartPole


def run(label: str, use_replay: bool, use_target: bool,
        episodes: int, seed: int) -> list[float]:
    env = CartPole(seed=seed)
    agent = DeepQAgent(env.STATE_DIM, env.NUM_ACTIONS,
                       use_replay=use_replay, use_target=use_target,
                       seed=seed)
    returns = []
    for ep in range(1, episodes + 1):
        state = env.reset()
        ep_return = 0.0
        while True:
            action = agent.act(state)
            next_state, reward, terminated, truncated = env.step(action)
            # Truncation is not failure: only bootstrap-stop on termination.
            agent.observe(state, action, reward, next_state, terminated)
            state = next_state
            ep_return += reward
            if terminated or truncated:
                break
        returns.append(ep_return)
        if ep % 25 == 0:
            recent = np.mean(returns[-25:])
            print(f"  [{label}] episode {ep:4d} | "
                  f"avg return (last 25): {recent:6.1f} | "
                  f"epsilon: {agent.epsilon:.3f}")
    return returns


def moving_average(x: list[float], window: int = 20) -> np.ndarray:
    if len(x) < window:
        return np.asarray(x)
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print("Training naive online deep Q-learning (no replay, no target net)...")
    naive = run("naive", use_replay=False, use_target=False,
                episodes=args.episodes, seed=args.seed)

    print("Training full DQN (replay buffer + target network)...")
    dqn = run("dqn", use_replay=True, use_target=True,
              episodes=args.episodes, seed=args.seed)

    print(f"\nFinal 25-episode average -- naive: {np.mean(naive[-25:]):.1f}, "
          f"DQN: {np.mean(dqn[-25:]):.1f}")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(moving_average(naive), label="Naive deep Q (online, no target net)",
            color="tab:red")
    ax.plot(moving_average(dqn), label="DQN (replay + target net)",
            color="tab:blue")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return (20-episode moving average)")
    ax.set_title("CartPole: why replay buffers and target networks matter")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("dqn_vs_naive.png", dpi=140)
    print("Saved learning curves to dqn_vs_naive.png")


if __name__ == "__main__":
    main()
