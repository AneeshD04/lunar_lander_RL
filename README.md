# Lunar Lander: Deep Q-Learning

Built a implementation of the lunar lander RL project. Trained a DQN to land safely.

The agent learns to land a spacecraft on the landing pad in Gymnasium's `LunarLander-v3` environment (discrete actions) using a Deep Q-Network written in PyTorch.

## Reward Function

The lander gets more reward as it moves closer to the pad, slows down, and stays level, and loses reward when it drifts away, speeds up, or tilts. It gets **+10 for each leg touching the ground**, pays **-0.3 per frame for firing the main engine** and **-0.03 per frame for a side engine**, and the episode ends with **+100 for coming to rest** or **-100 for crashing**. An episode scoring **200 or more** counts as a solved landing.

## Environment

- **State (8 values):** x/y position, x/y velocity, angle, angular velocity, and whether each leg is touching the ground
- **Actions (4):** do nothing, fire left engine, fire main engine, fire right engine
- Gravity `-10.0`, wind turned off

## How the Agent Works

- **Q-network:** fully connected network, `8 → 64 → 64 → 4` with ReLU activations, that outputs a Q-value for each action
- **Experience replay:** a 100,000-transition buffer; the agent trains on random minibatches of 150 so it isn't learning from correlated, back-to-back frames
- **Target network:** a separate copy of the Q-network that computes the learning targets, soft-updated toward the local network with τ = 0.001 after every learning step for stability
- **Learning schedule:** one gradient update every 4 environment steps, using MSE loss on the Bellman target `r + γ · max Q_target(s', a')`
- **Exploration:** ε-greedy, starting at ε = 1.0 and decaying by ×0.995 per episode down to 0.01

## Hyperparameters

| Parameter | Value |
|---|---|
| Learning rate (Adam) | 5e-4 |
| Discount factor γ | 0.99 |
| Minibatch size | 150 |
| Replay buffer size | 100,000 |
| Soft-update τ | 1e-3 |
| Max episodes | 5,000 |
| Max steps per episode | 1,000 |
| ε start / end / decay | 1.0 / 0.01 / 0.995 |

Training stops early once the **average score over the last 100 episodes reaches 200**, the standard "solved" threshold for Lunar Lander.

## Running It

```bash
pip install -r requirements.txt
python lunar_lander.py
```

The script trains the agent, printing the 100-episode average score every 10 episodes. After training, it runs the trained agent greedily (no exploration) on seed `222` and saves the landing as `video_seed_222.mp4`. In Jupyter or Colab the video also plays inline.

> On Windows, Box2D needs SWIG to build. If `pip install` fails on `box2d`, install SWIG first (`pip install swig`) and retry.

## Project Structure

```
lunar-lander/
├── lunar_lander.py     # DQN agent, training loop, and evaluation/video
├── requirements.txt
└── README.md
```
