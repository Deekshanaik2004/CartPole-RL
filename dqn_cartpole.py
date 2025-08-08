import gym
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import time

# Hyperparameters
EPISODES = 500
GAMMA = 0.99
LR = 0.001
EPS_START = 1.0
EPS_END = 0.01
EPS_DECAY = 0.995
BATCH_SIZE = 64
MEMORY_SIZE = 10000

env = gym.make("CartPole-v1", render_mode="human")  # 🧠 Enables GUI

STATE_SIZE = env.observation_space.shape[0]
ACTION_SIZE = env.action_space.n

# Q-Network
class DQN(nn.Module):
    def __init__(self):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(STATE_SIZE, 24)
        self.fc2 = nn.Linear(24, 24)
        self.out = nn.Linear(24, ACTION_SIZE)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.out(x)

policy_net = DQN()
target_net = DQN()
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=LR)
memory = deque(maxlen=MEMORY_SIZE)

def select_action(state, eps):
    if random.random() < eps:
        return random.randrange(ACTION_SIZE)
    else:
        with torch.no_grad():
            return torch.argmax(policy_net(torch.FloatTensor(state))).item()

def replay():
    if len(memory) < BATCH_SIZE:
        return

    batch = random.sample(memory, BATCH_SIZE)
    states, actions, rewards, next_states, dones = zip(*batch)

    states = torch.FloatTensor(states)
    actions = torch.LongTensor(actions).unsqueeze(1)
    rewards = torch.FloatTensor(rewards)
    next_states = torch.FloatTensor(next_states)
    dones = torch.FloatTensor(dones)

    current_q = policy_net(states).gather(1, actions).squeeze()
    max_next_q = target_net(next_states).max(1)[0]
    expected_q = rewards + (1 - dones) * GAMMA * max_next_q

    loss = nn.MSELoss()(current_q, expected_q.detach())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Training loop
eps = EPS_START
for episode in range(EPISODES):
    state = env.reset()[0]
    total_reward = 0
    done = False

    while not done:
        env.render()  # 🖥️ GUI output
        action = select_action(state, eps)
        next_state, reward, done, _, _ = env.step(action)
        memory.append((state, action, reward, next_state, float(done)))
        state = next_state
        total_reward += reward

        replay()
        time.sleep(0.01)  # Slow down rendering if needed

    eps = max(EPS_END, eps * EPS_DECAY)
    target_net.load_state_dict(policy_net.state_dict())

    print(f"Episode {episode+1}: Reward = {total_reward}")

env.close()
