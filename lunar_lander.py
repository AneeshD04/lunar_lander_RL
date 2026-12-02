# Install dependencies first:  pip install -r requirements.txt

import gymnasium as gym
import os
import io
import base64
import imageio
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.autograd as autograd
from torch.autograd import Variable
from collections import deque, namedtuple

env = gym.make("LunarLander-v3", continuous=False, gravity=-10.0,
               enable_wind=False, wind_power=15.0, turbulence_power=1.5)

state = env.observation_space.shape
state_size = state[0]
action_size = env.action_space.n

learning_rate = 5e-4
minibatch = 150
gamma = 0.99
replay_buffer_size = 100000
interpolation_parameter = 1e-3
number_episodes = 5000
max_time_steps = 1000
epsilon_starting_value = 1.0
epsilon_ending_value = 0.01
epsilon_decay_value = 0.995
scores_100_episodes = deque(maxlen=100)

#brain of the agent (a neural network)

class ANN(nn.Module):

  def __init__(self, state_size, action_size, seed=42):
    super(ANN, self).__init__()
    self.seed = torch.manual_seed(seed)
    self.fc1 = nn.Linear(state_size, 64)
    self.fc2 = nn.Linear(64, 64)
    self.fc3 = nn.Linear(64, action_size)

  def forward(self, state):
    x = self.fc1(state)
    x = F.relu(x)
    x = self.fc2(x)
    x = F.relu(x)
    return self.fc3(x)

class ReplayMemory(object):

  def __init__(self, capacity):
    self.capacity = capacity
    self.memory = []

  def push(self, event):
    self.memory.append(event)
    if len(self.memory) > self.capacity:
      del self.memory[0]

  def sample(self, batch_size):
    experiences = random.sample(self.memory, batch_size)
    states = torch.from_numpy(np.vstack([e[0] for e in experiences if e is not None])).float()
    actions = torch.from_numpy(np.vstack([e[1] for e in experiences if e is not None])).long()
    rewards = torch.from_numpy(np.vstack([e[2] for e in experiences if e is not None])).float()
    next_states = torch.from_numpy(np.vstack([e[3] for e in experiences if e is not None])).float()
    dones = torch.from_numpy(np.vstack([e[4] for e in experiences if e is not None]).astype(np.uint8)).float()

    return states, actions, rewards, next_states, dones

class Agent():

  def __init__(self, state_size, action_size):
    self.state_size = state_size
    self.action_size = action_size
    self.local_qnetwork = ANN(state_size, action_size)
    self.target_qnetwork = ANN(state_size, action_size)
    self.optimizer = optim.Adam(self.local_qnetwork.parameters(), lr=learning_rate)
    self.memory = ReplayMemory(replay_buffer_size)
    self.t_step = 0

  def step(self, state, action, reward, next_state, done):
    self.memory.push((state, action, reward, next_state, done))
    self.t_step = (self.t_step + 1) % 4
    if self.t_step == 0:
      if len(self.memory.memory) > minibatch:
        experiences = self.memory.sample(minibatch)
        self.learn(experiences, gamma)

  def get_action(self, state, epsilon):
    state = torch.from_numpy(state).float().unsqueeze(0)
    self.local_qnetwork.eval()
    with torch.no_grad():
      action_values = self.local_qnetwork(state)
    self.local_qnetwork.train()
    if random.random() > epsilon:
      return np.argmax(action_values.cpu().data.numpy())
    else:
      return random.choice(np.arange(self.action_size))

  def learn(self, experiences, gamma):
    states, actions, rewards, next_states, dones = experiences
    next_q_targets = self.target_qnetwork(next_states).detach().max(1)[0].unsqueeze(1)
    q_target = rewards + gamma * next_q_targets * (1 - dones)
    q_expected = self.local_qnetwork(states).gather(1, actions)
    loss = F.mse_loss(q_expected, q_target)
    self.optimizer.zero_grad()
    loss.backward()
    self.optimizer.step()
    self.soft_update(self.local_qnetwork, self.target_qnetwork, interpolation_parameter)

  def soft_update(self, local_qnetwork, target_qnetwork, interpolation_parameter):
    for target_params, local_params in zip(target_qnetwork.parameters(), local_qnetwork.parameters()):
      target_params.data.copy_(interpolation_parameter * local_params.data + (1.0 - interpolation_parameter) * target_params.data)

agent = Agent(state_size, action_size)

epsilon = epsilon_starting_value

for episode in range(number_episodes):
  state, _ = env.reset()
  score = 0
  for st in range(0, max_time_steps):
    action = agent.get_action(state, epsilon)
    next_state, reward, done, _, _ =  env.step(action)
    agent.step(state, action, reward, next_state, done)
    state = next_state
    score += reward
    if done:
      break
  scores_100_episodes.append(score)
  epsilon = max(epsilon_ending_value, epsilon * epsilon_decay_value)

  if (episode % 10 == 0):
    print('Episode {} Avg Score: {:.2f}'.format(episode, np.mean(scores_100_episodes)))
  if np.mean(scores_100_episodes) >= 200:
    print("Congrats solved in {:d} episodes \t avg score {:2f}".format(episode, np.mean(scores_100_episodes)))
    break

#viz final model based on the seed

try:
    from IPython.display import HTML, display
except ImportError:
    HTML = display = None

def evaluate_specific_seed(agent, seed_value, env_name='LunarLander-v3'):
    """Runs the agent greedily on a chosen seed, saves the video, and displays it."""
    print(f"Initializing {env_name} with seed: {seed_value}...")
    env = gym.make(env_name, render_mode='rgb_array')
    state, _ = env.reset(seed=seed_value)

    done = False
    frames = []
    total_reward = 0

    while not done:
        frame = env.render()
        frames.append(frame)
        # Use the greedy policy
        action = agent.get_action(state, epsilon=0.0)
        state, reward, done, truncated, _ = env.step(action)
        total_reward += reward
        if truncated:
            break

    env.close()
    print(f"Episode complete! Total Score on Seed {seed_value}: {total_reward:.2f}")

    video_filename = f'video_seed_{seed_value}.mp4'

    # Save and encode video for Jupyter Notebook display
    imageio.mimsave(video_filename, frames, fps=30)
    video = io.open(video_filename, 'r+b').read()
    encoded = base64.b64encode(video)

    if display is None:
        print(f"Saved video to {video_filename}")
        return

    display(HTML(data=f'''
        <h3>Video Demonstration for Seed {seed_value}</h3>
        <video alt="Seed {seed_value} Run" autoplay loop controls style="height: 400px;">
            <source src="data:video/mp4;base64,{encoded.decode('ascii')}" type="video/mp4" />
        </video>
    '''))

test_seed = 222
evaluate_specific_seed(agent, seed_value=test_seed)
