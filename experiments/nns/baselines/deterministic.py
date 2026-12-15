import copy
import random

import numpy as np
import torch
from torch import optim
from torch.nn import functional as F

from experiments.shared.critic_targets import target_value, value_loss

from .common import Actor, Critic, ReplayBuffer, TwinCritic


class DDPGAgent:
    def __init__(self, cfg, env):
        self.device = cfg["device"]
        self.cfg = cfg
        self.env = env
        self.actor = Actor(env.state_dim, env.action_dim, cfg["hidden_size_policy"]).to(self.device)
        self.critic = Critic(env.state_dim, env.action_dim, cfg["hidden_size_policy"]).to(
            self.device
        )
        self.target_actor = copy.deepcopy(self.actor)
        self.target_critic = copy.deepcopy(self.critic)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=cfg["lr_actor"])
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=cfg["lr_critic"])
        self.buffer = ReplayBuffer(cfg["buffer_size"], device=self.device)
        self.gamma = cfg["gamma"]
        self.tau = cfg["tau"]
        self.batch_size = cfg["batch_size"]
        self.noise = cfg["exploration_noise"]
        self.episode_rewards = []
        self.episode_y_errors = []
        self.episode_actor_losses = []
        self.episode_critic_losses = []

    def select_action(self, state, evaluate=False):
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            a = self.actor(s).cpu().numpy()[0]
        if not evaluate:
            a += np.random.normal(0, self.noise, size=a.shape)
        return np.clip(a, -1, 1)

    def _soft_update(self):
        for tp, p in zip(self.target_actor.parameters(), self.actor.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
        for tp, p in zip(self.target_critic.parameters(), self.critic.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

    def update(self):
        if len(self.buffer) < self.batch_size:
            return (None, None)
        states, actions, rewards, next_states, dones = self.buffer.sample_tensor(self.batch_size)
        with torch.no_grad():
            target_q = rewards + self.gamma * (1 - dones) * self.target_critic(
                next_states, self.target_actor(next_states)
            )
        critic_loss = F.mse_loss(self.critic(states, actions), target_q)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        actor_loss = -self.critic(states, self.actor(states)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        self._soft_update()
        return (actor_loss.item(), critic_loss.item())

    def train(self, n_episodes=None):
        n_episodes = n_episodes or self.cfg["train_episodes"]
        total_steps = 0
        for ep in range(n_episodes):
            state = self.env.reset()
            ep_reward, ep_y_err, ep_a_loss, ep_c_loss = (0.0, 0.0, [], [])
            for step in range(self.cfg["episode_length"]):
                action = self.select_action(state)
                next_state, reward, done, info = self.env.step(action)
                self.buffer.store(state, action, reward, next_state, float(done))
                if total_steps >= self.cfg["start_train_steps"]:
                    al, cl = self.update()
                    if al is not None:
                        ep_a_loss.append(al)
                        ep_c_loss.append(cl)
                state = next_state
                ep_reward += reward
                ep_y_err += np.sum(info["y_error"])
                total_steps += 1
                if done:
                    break
            self.noise = max(
                self.noise * self.cfg["exploration_decay"], self.cfg["min_exploration"]
            )
            self.episode_rewards.append(ep_reward)
            self.episode_y_errors.append(ep_y_err / max(step + 1, 1))
            self.episode_actor_losses.append(np.mean(ep_a_loss) if ep_a_loss else np.nan)
            self.episode_critic_losses.append(np.mean(ep_c_loss) if ep_c_loss else np.nan)
            if (ep + 1) % 20 == 0:
                avg_r = np.mean(self.episode_rewards[-20:])
                avg_e = np.mean(self.episode_y_errors[-20:])
                print(
                    f"Ep {ep + 1:>4d}/{n_episodes} | Reward {avg_r:>8.1f} | Y-err {avg_e:.4f} | Noise {self.noise:.3f}"
                )

    def save(self):
        torch.save(self.actor.state_dict(), self.cfg["actor_save"])
        torch.save(self.critic.state_dict(), self.cfg["critic_save"])
        np.savez(
            self.cfg["history_save"],
            episode_rewards=self.episode_rewards,
            episode_y_errors=self.episode_y_errors,
            episode_actor_losses=self.episode_actor_losses,
            episode_critic_losses=self.episode_critic_losses,
        )


class TD3Agent:
    def __init__(self, cfg, env):
        self.device = cfg["device"]
        self.cfg = cfg
        self.env = env
        sd, ad, hs = (env.state_dim, env.action_dim, cfg["hidden_size_policy"])
        self.actor = Actor(sd, ad, hs).to(self.device)
        self.twin_critic = TwinCritic(sd, ad, hs).to(self.device)
        self.target_actor = copy.deepcopy(self.actor)
        self.target_twin_critic = copy.deepcopy(self.twin_critic)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=cfg["lr_actor"])
        self.critic_opt = optim.Adam(self.twin_critic.parameters(), lr=cfg["lr_critic"])
        self.buffer = ReplayBuffer(cfg["buffer_size"], device=self.device)
        self.gamma = cfg["gamma"]
        self.tau = cfg["tau"]
        self.batch_size = cfg["batch_size"]
        self.noise = cfg["exploration_noise"]
        self.policy_noise = cfg["policy_noise"]
        self.noise_clip = cfg["noise_clip"]
        self.policy_delay = cfg["policy_delay"]
        self.method = cfg["method"]
        self.critic_steps = cfg["episode_length"] * 100 - cfg["start_train_steps"]
        if self.method == "CHAIN":
            self.previous = copy.deepcopy(self.actor).requires_grad_(False).eval()
            self.extra_rng = random.Random(cfg["seed"] + 1000000)
        self.total_updates = 0
        self.episode_rewards = []
        self.episode_y_errors = []
        self.episode_actor_losses = []
        self.episode_critic_losses = []

    def select_action(self, state, evaluate=False):
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            a = self.actor(s).cpu().numpy()[0]
        if not evaluate:
            a += np.random.normal(0, self.noise, size=a.shape)
        return np.clip(a, -1, 1)

    def _soft_update(self):
        for tp, p in zip(self.target_actor.parameters(), self.actor.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
        for tp, p in zip(self.target_twin_critic.parameters(), self.twin_critic.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

    def update(self):
        if len(self.buffer) < self.batch_size:
            return (None, None)
        states, actions, rewards, next_states, dones = self.buffer.sample_tensor(self.batch_size)
        with torch.no_grad():
            noise = (torch.randn_like(actions) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            next_actions = (self.target_actor(next_states) + noise).clamp(-1, 1)
            tq1, tq2 = self.target_twin_critic(next_states, next_actions)
            target_q = rewards + self.gamma * (1 - dones) * target_value(
                self.method, tq1, tq2, self.total_updates, self.critic_steps
            )
        q1, q2 = self.twin_critic(states, actions)
        critic_loss = value_loss(
            q1, target_q, self.method, self.total_updates, self.critic_steps
        ) + value_loss(q2, target_q, self.method, self.total_updates, self.critic_steps)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        self.total_updates += 1
        actor_loss_val = None
        if self.total_updates % self.policy_delay == 0:
            actor_loss = -self.twin_critic.q1_forward(states, self.actor(states)).mean()
            if self.method == "CHAIN":
                sampled = self.extra_rng.sample(self.buffer.buffer, self.batch_size)
                probe = torch.as_tensor(
                    np.asarray([x[0] for x in sampled]), dtype=torch.float32, device=self.device
                )
                actor_loss = actor_loss + F.mse_loss(self.actor(probe), self.previous(probe))
                self.previous.load_state_dict(self.actor.state_dict())
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
            self._soft_update()
            actor_loss_val = actor_loss.item()
        return (actor_loss_val, critic_loss.item())

    def train(self, n_episodes=None):
        n_episodes = n_episodes or self.cfg["train_episodes"]
        total_steps = 0
        for ep in range(n_episodes):
            state = self.env.reset()
            ep_reward, ep_y_err, ep_a_loss, ep_c_loss = (0.0, 0.0, [], [])
            for step in range(self.cfg["episode_length"]):
                action = self.select_action(state)
                next_state, reward, done, info = self.env.step(action)
                self.buffer.store(state, action, reward, next_state, float(done))
                if total_steps >= self.cfg["start_train_steps"]:
                    al, cl = self.update()
                    if al is not None:
                        ep_a_loss.append(al)
                    if cl is not None:
                        ep_c_loss.append(cl)
                state = next_state
                ep_reward += reward
                ep_y_err += np.sum(info["y_error"])
                total_steps += 1
                if done:
                    break
            self.noise = max(
                self.noise * self.cfg["exploration_decay"], self.cfg["min_exploration"]
            )
            self.episode_rewards.append(ep_reward)
            self.episode_y_errors.append(ep_y_err / max(step + 1, 1))
            self.episode_actor_losses.append(np.mean(ep_a_loss) if ep_a_loss else np.nan)
            self.episode_critic_losses.append(np.mean(ep_c_loss) if ep_c_loss else np.nan)
            if (ep + 1) % 20 == 0:
                avg_r = np.mean(self.episode_rewards[-20:])
                avg_e = np.mean(self.episode_y_errors[-20:])
                print(
                    f"Ep {ep + 1:>4d}/{n_episodes} | Reward {avg_r:>8.1f} | Y-err {avg_e:.4f} | Noise {self.noise:.3f}"
                )

    def save(self):
        torch.save(self.actor.state_dict(), self.cfg["actor_save"])
        torch.save(self.twin_critic.state_dict(), self.cfg["critic_save"])
        np.savez(
            self.cfg["history_save"],
            episode_rewards=self.episode_rewards,
            episode_y_errors=self.episode_y_errors,
            episode_actor_losses=self.episode_actor_losses,
            episode_critic_losses=self.episode_critic_losses,
        )
