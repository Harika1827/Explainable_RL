import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
from model import DQN

# ================= HYPERPARAMETERS =================

EPISODES = 500
GAMMA = 0.99
LR = 1e-3
BATCH_SIZE = 64
MEMORY_SIZE = 50000

EPS_START = 1.0
EPS_END = 0.01
EPS_DECAY = 0.995

TARGET_UPDATE = 10

# ================= ENV =================

env = gym.make("CartPole-v1")

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

device = torch.device("cpu")

# ================= MODELS =================

policy_net = DQN(state_dim, action_dim).to(device)
target_net = DQN(state_dim, action_dim).to(device)

target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=LR)

# ================= MEMORY =================

memory = deque(maxlen=MEMORY_SIZE)

# ================= HELPER =================

def select_action(state, epsilon):
    if random.random() < epsilon:
        return random.randint(0, action_dim - 1)
    else:
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            return policy_net(state_tensor).argmax().item()

def optimize():
    if len(memory) < BATCH_SIZE:
        return

    batch = random.sample(memory, BATCH_SIZE)

    states, actions, rewards, next_states, dones = zip(*batch)

    states = torch.FloatTensor(states).to(device)
    actions = torch.LongTensor(actions).unsqueeze(1).to(device)
    rewards = torch.FloatTensor(rewards).to(device)
    next_states = torch.FloatTensor(next_states).to(device)
    dones = torch.FloatTensor(dones).to(device)

    q_values = policy_net(states).gather(1, actions).squeeze()

    with torch.no_grad():
        next_q_values = target_net(next_states).max(1)[0]
        target = rewards + GAMMA * next_q_values * (1 - dones)

    loss = nn.MSELoss()(q_values, target)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# ================= TRAINING =================

epsilon = EPS_START
best_reward = 0

for episode in range(EPISODES):
    state, _ = env.reset()
    total_reward = 0
    done = False

    while not done:
        action = select_action(state, epsilon)

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        memory.append((state, action, reward, next_state, done))

        state = next_state
        total_reward += reward

        optimize()

    # decay epsilon
    epsilon = max(EPS_END, epsilon * EPS_DECAY)

    # update target network
    if episode % TARGET_UPDATE == 0:
        target_net.load_state_dict(policy_net.state_dict())

    # save best model
    if total_reward > best_reward:
        best_reward = total_reward
        torch.save(policy_net.state_dict(), "best_model_cartpole.pth")

    print(f"Episode {episode} | Reward: {total_reward} | Epsilon: {epsilon:.3f}")

env.close()

print("\n🔥 Training Complete. Best Reward:", best_reward)