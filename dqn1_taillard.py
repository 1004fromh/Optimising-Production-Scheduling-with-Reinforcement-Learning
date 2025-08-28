import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import random
from collections import deque
import gym
from gym import spaces

# ========== ENVIRONMENT ==========
class TaillardJobShopEnv(gym.Env):
    def __init__(self, job_data):
        self.job_data = job_data
        self.num_jobs = len(job_data)
        self.num_machines = len(job_data[0])
        self.action_space = spaces.Discrete(self.num_jobs)
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(self.num_jobs * 2 + self.num_machines + 1,), dtype=np.float32
        )
        self.reset()

    def reset(self):
        self.time = 0
        self.job_indices = [0] * self.num_jobs
        self.job_end_time = [0] * self.num_jobs
        self.machine_end_time = [0] * self.num_machines
        self.total_machine_time = [0] * self.num_machines
        self.done = False
        self.urgent_flags = [1 if i == 0 else 0 for i in range(self.num_jobs)]
        self.prev_makespan = 0
        return self._get_state()

    def _get_state(self):
        job_ops = np.array(self.job_indices, dtype=np.float32) / self.num_machines
        job_urgent = np.array(self.urgent_flags, dtype=np.float32)
        util = np.array([
            self.total_machine_time[m] / (self.time + 1) for m in range(self.num_machines)
        ], dtype=np.float32)
        state = np.concatenate([job_ops, job_urgent, util, [self.time / 500]])
        return state.astype(np.float32)

    def step(self, action):
        job_id = action
        op_idx = self.job_indices[job_id]
        if op_idx >= self.num_machines:
            return self._get_state(), -10.0, self.done, {}

        machine_id, duration = self.job_data[job_id][op_idx]
        start_time = max(self.time, self.machine_end_time[machine_id], self.job_end_time[job_id])
        end_time = start_time + duration

        self.job_indices[job_id] += 1
        self.machine_end_time[machine_id] = end_time
        self.job_end_time[job_id] = end_time
        self.total_machine_time[machine_id] += duration

        unfinished_jobs = [et for i, et in enumerate(self.job_end_time) if self.job_indices[i] < self.num_machines]
        self.time = min(unfinished_jobs + [end_time])

        if all(idx >= self.num_machines for idx in self.job_indices):
            self.done = True

        makespan = max(self.job_end_time)
        delta_makespan = makespan - self.prev_makespan
        self.prev_makespan = makespan

        urgency_penalty = sum(1.0 for i in range(self.num_jobs) if self.urgent_flags[i] and self.job_indices[i] < self.num_machines)
        avg_util = np.mean([self.total_machine_time[m] / (self.time + 1) for m in range(self.num_machines)])
        idle_penalty = 1.0 - avg_util

        reward = -delta_makespan - 0.5 * urgency_penalty - idle_penalty
        if self.done:
            reward += 50.0 if makespan < 1300 else 0.0
        return self._get_state(), reward, self.done, {}

# ========== PARSER ==========
def parse_taillard_instance(text_block):
    lines = [l.strip() for l in text_block.strip().splitlines() if l.strip() and not l.startswith("+")]
    num_jobs, num_machines = map(int, lines[0].split())
    lines = lines[1:]
    job_data = []
    for line in lines:
        tokens = list(map(int, line.strip().split()))
        job = [(tokens[i], tokens[i + 1]) for i in range(0, len(tokens), 2)]
        job_data.append(job)
    return job_data

# ========== DQN + AGENT ==========
class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, output_dim)
        )
    def forward(self, x):
        return self.fc(x)

class ReplayBuffer:
    def __init__(self, max_size=10000):
        self.buffer = deque(maxlen=max_size)
    def push(self, s, a, r, s2, d):
        self.buffer.append((s, a, r, s2, d))
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        return zip(*batch)
    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    def __init__(self, state_dim, action_dim, lr=1e-4):
        self.model = DQN(state_dim, action_dim).to("cpu")
        self.target = DQN(state_dim, action_dim).to("cpu")
        self.target.load_state_dict(self.model.state_dict())
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.buffer = ReplayBuffer()
        self.gamma = 0.99
        self.tau = 0.005
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.985
        self.loss_fn = nn.SmoothL1Loss()
        self.losses = []

    def get_action(self, state, mask):
        if random.random() < self.epsilon:
            valid = [i for i, valid in enumerate(mask) if valid]
            return random.choice(valid)
        state = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q = self.model(state).squeeze(0)
            q[torch.tensor(mask) == 0] = -float("inf")
        return q.argmax().item()

    def update(self, batch_size):
        if len(self.buffer) < batch_size: return
        s, a, r, s2, d = self.buffer.sample(batch_size)
        s = torch.FloatTensor(np.array(s))
        a = torch.LongTensor(a).unsqueeze(1)
        r = torch.FloatTensor(r).unsqueeze(1)
        s2 = torch.FloatTensor(np.array(s2))
        d = torch.FloatTensor(d).unsqueeze(1)

        q = self.model(s).gather(1, a)
        with torch.no_grad():
            next_q = self.model(s2)
            best_a = next_q.argmax(1).unsqueeze(1)
            target = r + (1 - d) * self.gamma * self.target(s2).gather(1, best_a)
            target = torch.clamp(target, -100, 100)  # reward clipping
        loss = self.loss_fn(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
        self.optimizer.step()
        for t, s in zip(self.target.parameters(), self.model.parameters()):
            t.data.copy_(self.tau * s.data + (1 - self.tau) * t.data)
        self.losses.append(loss.item())
        self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)

# ========== TRAIN ==========
def train(env, agent, episodes=100, steps=100, batch=32):
    rewards, avg_baseline = [], 0
    alpha = 0.05
    for ep in range(episodes):
        s = env.reset()
        total = 0
        for _ in range(steps):
            mask = [env.job_indices[j] < env.num_machines for j in range(env.num_jobs)]
            a = agent.get_action(s, mask)
            s2, r, done, _ = env.step(a)
            avg_baseline = (1 - alpha) * avg_baseline + alpha * r
            r_baselined = r - avg_baseline
            r_clipped = np.clip(r_baselined, -100, 100)
            agent.buffer.push(s, a, r_clipped, s2, done)
            agent.update(batch)
            s = s2
            total += r
            if done: break
        rewards.append(total)
        print(f"Episode {ep}: Reward={total:.2f}")

    # ========== Plot ==========
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(rewards)
    plt.title("Episode Rewards")
    plt.subplot(1, 2, 2)
    plt.plot(agent.losses)
    plt.title("Loss Curve")
    plt.tight_layout()
    plt.savefig("training_result_clip_smooth.png")
    plt.show()

# ========== MAIN ==========
if __name__ == "__main__":
    with open("taillard_js/la01.txt", "r") as f:
        raw = f.read()
    data = parse_taillard_instance(raw)
    env = TaillardJobShopEnv(data)
    agent = DQNAgent(state_dim=env.observation_space.shape[0], action_dim=env.action_space.n)
    train(env, agent, episodes=100, steps=100, batch=32)
