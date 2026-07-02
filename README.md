# dqn-cartpole-numpy

A from-scratch Deep Q-Network (DQN) built entirely with NumPy — no PyTorch,
no Gym, no GPU. It trains on a self-contained CartPole environment and
directly demonstrates the two engineering choices that made deep value-based
RL work:

1. **Experience replay** — storing transitions in a buffer and sampling
   minibatches uniformly at random breaks the temporal correlation of
   consecutive environment steps.
2. **Target networks** — bootstrapping TD targets from a periodically-frozen
   copy of the Q-network keeps the regression targets stationary instead of
   chasing a moving goalpost.

To make the point concrete, the training script runs *two* agents with
identical networks, seeds, and hyperparameters:

- **Naive online deep Q** — fits each transition as it arrives and
  bootstraps from the same network it is updating (typically unstable or
  slow to improve).
- **Full DQN** — replay buffer + target network (learns to balance the pole).

Both learning curves are saved to `dqn_vs_naive.png`.

This is a minimal educational re-implementation of the algorithm from
[Mnih et al., "Playing Atari with Deep Reinforcement Learning" (2013)](https://arxiv.org/abs/1312.5602)
and the Nature 2015 follow-up. The environment matches the classic cart-pole
formulation used by [Gymnasium's CartPole-v1](https://github.com/Farama-Foundation/Gymnasium).

## Code map

| File | Responsibility |
|------|----------------|
| `cartpole.py` | Self-contained CartPole physics (Euler integration, termination rules) — no Gym dependency |
| `network.py` | Two-hidden-layer MLP Q-network with hand-written backprop and an Adam optimizer |
| `replay_buffer.py` | Fixed-capacity uniform experience replay buffer |
| `agent.py` | `DeepQAgent` — epsilon-greedy policy, TD-target computation, toggles for replay/target-network |
| `train.py` | Trains the naive and full-DQN agents, prints progress, plots the comparison |
| `requirements.txt` | numpy + matplotlib |

## Architecture

```mermaid
flowchart LR
    ENV[CartPole env] -- "s, r, done" --> AGENT[DeepQAgent]
    AGENT -- "action (eps-greedy)" --> ENV
    AGENT -- "transition (s,a,r,s')" --> BUF[Replay buffer]
    BUF -- "random minibatch" --> ONLINE[Online Q-network]
    TARGET[Target Q-network] -- "max_a Q(s',a) for TD targets" --> ONLINE
    ONLINE -- "copy weights every N steps" --> TARGET
    ONLINE -- "Q-values" --> AGENT
```

The naive agent short-circuits this diagram: it skips the buffer (trains on
the latest transition only) and reads bootstrap targets from the online
network itself.

## Run it

```bash
pip install -r requirements.txt
python train.py                  # ~250 episodes each, a few minutes on CPU
python train.py --episodes 150   # quicker smoke run
```

Expected outcome: the DQN curve climbs toward the 500-step episode cap while
the naive curve stays low or oscillates. Exact numbers vary by seed — that
instability is the lesson.

## Key hyperparameters (see `agent.py`)

| Parameter | Value |
|-----------|-------|
| Hidden layers | 2 x 64 (ReLU) |
| Discount `gamma` | 0.99 |
| Learning rate (Adam) | 1e-3 |
| Replay capacity / warmup | 20,000 / 500 |
| Batch size | 64 |
| Target sync interval | 500 steps |
| Epsilon | 1.0 → 0.05 over 5,000 steps |
