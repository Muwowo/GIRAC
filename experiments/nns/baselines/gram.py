import copy
import random
from collections import deque

import numpy as np
import torch
from torch import nn, optim
from torch.nn import functional as F

from .common import Actor, TwinCritic


class GRAMReplayBuffer:
    def __init__(self, capacity=100000, device="cpu"):
        self.device = device
        self.buffer = deque(maxlen=capacity)

    def store(self, state, action, reward, next_state, done, history, next_history):
        self.buffer.append((state, action, reward, next_state, done, history, next_history))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, ns, d, h, nh = zip(*batch)
        return (
            np.array(s),
            np.array(a),
            np.array(r, dtype=np.float32),
            np.array(ns),
            np.array(d, dtype=np.float32),
            np.array(h),
            np.array(nh),
        )

    def sample_tensor(self, batch_size):
        s, a, r, ns, d, h, nh = self.sample(batch_size)
        return (
            torch.FloatTensor(s).to(self.device),
            torch.FloatTensor(a).to(self.device),
            torch.FloatTensor(r).unsqueeze(1).to(self.device),
            torch.FloatTensor(ns).to(self.device),
            torch.FloatTensor(d).unsqueeze(1).to(self.device),
            torch.FloatTensor(h).to(self.device),
            torch.FloatTensor(nh).to(self.device),
        )

    def __len__(self):
        return len(self.buffer)


class GRAMTeacherEncoder(nn.Module):
    def __init__(self, history_dim, latent_dim, hidden_size=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(history_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, latent_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, history):
        return torch.tanh(self.net(history))


class GRAMAdaptationModule(nn.Module):
    def __init__(self, history_dim, latent_dim, hidden_size=256):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(history_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_size, latent_dim)
        self.logvar_head = nn.Linear(hidden_size, latent_dim)
        self.robust_anchor = nn.Parameter(torch.zeros(1, latent_dim))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, history):
        feat = self.backbone(history)
        mean = torch.tanh(self.mean_head(feat))
        logvar = torch.clamp(self.logvar_head(feat), -5.0, 2.0)
        return (mean, logvar)

    def mix_latent(self, history, uncertainty_scale=12.0, uncertainty_thresh=0.2):
        mean, logvar = self.forward(history)
        uncertainty = torch.exp(logvar).mean(dim=1, keepdim=True)
        alpha = torch.sigmoid(uncertainty_scale * (uncertainty - uncertainty_thresh))
        robust = torch.tanh(self.robust_anchor).expand_as(mean)
        latent = (1.0 - alpha) * mean + alpha * robust
        return (latent, alpha, uncertainty, mean, logvar, robust)


class GRAMAgent:
    def __init__(self, cfg, env):
        self.device = cfg["device"]
        self.cfg = cfg
        self.env = env
        self.history_len = cfg["history_len"]
        self.history_dim = env.state_dim * self.history_len
        self.latent_dim = cfg["latent_dim"]
        self.teacher_encoder = GRAMTeacherEncoder(
            self.history_dim, self.latent_dim, cfg["context_hidden_size"]
        ).to(self.device)
        self.target_teacher_encoder = copy.deepcopy(self.teacher_encoder)
        self.adaptation_module = GRAMAdaptationModule(
            self.history_dim, self.latent_dim, cfg["adapt_hidden_size"]
        ).to(self.device)
        aug_state_dim = env.state_dim + self.latent_dim
        self.actor = Actor(aug_state_dim, env.action_dim, cfg["hidden_size_policy"]).to(self.device)
        self.twin_critic = TwinCritic(aug_state_dim, env.action_dim, cfg["hidden_size_policy"]).to(
            self.device
        )
        self.target_actor = copy.deepcopy(self.actor)
        self.target_twin_critic = copy.deepcopy(self.twin_critic)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=cfg["lr_actor"])
        self.critic_opt = optim.Adam(self.twin_critic.parameters(), lr=cfg["lr_critic"])
        self.teacher_opt = optim.Adam(self.teacher_encoder.parameters(), lr=cfg["lr_context"])
        self.adapt_opt = optim.Adam(self.adaptation_module.parameters(), lr=cfg["lr_adapt"])
        self.buffer = GRAMReplayBuffer(cfg["buffer_size"], device=self.device)
        self.gamma = cfg["gamma"]
        self.tau = cfg["tau"]
        self.batch_size = cfg["batch_size"]
        self.noise = cfg["exploration_noise"]
        self.policy_noise = cfg["policy_noise"]
        self.noise_clip = cfg["noise_clip"]
        self.policy_delay = cfg["policy_delay"]
        self.total_updates = 0
        self.adaptation_trained = False
        self.history_buffer = deque(maxlen=self.history_len)
        self.episode_rewards = []
        self.episode_y_errors = []
        self.episode_actor_losses = []
        self.episode_critic_losses = []
        self.episode_mix_alpha = []
        self.episode_uncertainty = []
        self.adaptation_losses = []
        self.adaptation_latent_losses = []
        self.adaptation_action_losses = []
        self.adaptation_uncertainty_losses = []
        self.adaptation_anchor_losses = []

    def _reset_history(self, state):
        self.history_buffer = deque(
            [state.copy() for _ in range(self.history_len)], maxlen=self.history_len
        )

    def _history_vector(self):
        return np.concatenate(list(self.history_buffer), axis=0)

    def _append_history(self, state):
        self.history_buffer.append(state.copy())
        return self._history_vector()

    def _augment_state(self, states, latent):
        return torch.cat([states, latent], dim=1)

    def _soft_update(self):
        for tp, p in zip(self.target_actor.parameters(), self.actor.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
        for tp, p in zip(self.target_twin_critic.parameters(), self.twin_critic.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
        for tp, p in zip(
            self.target_teacher_encoder.parameters(), self.teacher_encoder.parameters()
        ):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

    def select_action(self, state, history, evaluate=False, use_teacher=False):
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            h = torch.FloatTensor(history).unsqueeze(0).to(self.device)
            if use_teacher or not self.adaptation_trained:
                latent = self.teacher_encoder(h)
                alpha = 0.0
                uncertainty = 0.0
            else:
                latent, mix_alpha, unc, _, _, _ = self.adaptation_module.mix_latent(
                    h,
                    uncertainty_scale=self.cfg["uncertainty_scale"],
                    uncertainty_thresh=self.cfg["uncertainty_thresh"],
                )
                alpha = mix_alpha.item()
                uncertainty = unc.item()
            a = self.actor(self._augment_state(s, latent)).cpu().numpy()[0]
        if not evaluate:
            a += np.random.normal(0, self.noise, size=a.shape)
        return (np.clip(a, -1, 1), alpha, uncertainty)

    def update_rl(self):
        if len(self.buffer) < self.batch_size:
            return (None, None)
        states, actions, rewards, next_states, dones, histories, next_histories = (
            self.buffer.sample_tensor(self.batch_size)
        )
        with torch.no_grad():
            next_latent = self.target_teacher_encoder(next_histories)
            next_aug_state = self._augment_state(next_states, next_latent)
            noise = (torch.randn_like(actions) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            next_actions = (self.target_actor(next_aug_state) + noise).clamp(-1, 1)
            tq1, tq2 = self.target_twin_critic(next_aug_state, next_actions)
            target_q = rewards + self.gamma * (1 - dones) * torch.min(tq1, tq2)
        latent = self.teacher_encoder(histories)
        aug_state = self._augment_state(states, latent)
        q1, q2 = self.twin_critic(aug_state, actions)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad()
        self.teacher_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        self.teacher_opt.step()
        self.total_updates += 1
        actor_loss_val = None
        if self.total_updates % self.policy_delay == 0:
            latent = self.teacher_encoder(histories)
            aug_state = self._augment_state(states, latent)
            actor_loss = -self.twin_critic.q1_forward(aug_state, self.actor(aug_state)).mean()
            self.actor_opt.zero_grad()
            self.teacher_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
            self.teacher_opt.step()
            self._soft_update()
            actor_loss_val = actor_loss.item()
        return (actor_loss_val, critic_loss.item())

    def update_adaptation(self):
        if len(self.buffer) < self.batch_size:
            return (None, None, None, None, None)
        states, _, _, _, _, histories, _ = self.buffer.sample_tensor(self.batch_size)
        with torch.no_grad():
            teacher_latent = self.teacher_encoder(histories)
            teacher_actions = self.actor(self._augment_state(states, teacher_latent))
        latent, alpha, uncertainty, mean, logvar, robust = self.adaptation_module.mix_latent(
            histories,
            uncertainty_scale=self.cfg["uncertainty_scale"],
            uncertainty_thresh=self.cfg["uncertainty_thresh"],
        )
        student_actions = self.actor(self._augment_state(states, latent))
        inv_var = torch.exp(-logvar)
        latent_loss = (inv_var * (mean - teacher_latent).pow(2) + logvar).mean()
        action_loss = F.mse_loss(student_actions, teacher_actions)
        noisy_histories = histories + torch.randn_like(histories) * self.cfg["adapt_noise_std"]
        _, _, _, _, noisy_logvar, _ = self.adaptation_module.mix_latent(
            noisy_histories,
            uncertainty_scale=self.cfg["uncertainty_scale"],
            uncertainty_thresh=self.cfg["uncertainty_thresh"],
        )
        clean_unc = torch.exp(logvar).mean(dim=1)
        noisy_unc = torch.exp(noisy_logvar).mean(dim=1)
        uncertainty_loss = F.relu(
            clean_unc.detach() + self.cfg["uncertainty_margin"] - noisy_unc
        ).mean()
        anchor_target = teacher_latent.mean(dim=0, keepdim=True).detach().expand_as(robust)
        anchor_loss = F.mse_loss(robust, anchor_target)
        total_loss = (
            self.cfg["adapt_latent_coef"] * latent_loss
            + self.cfg["adapt_action_coef"] * action_loss
            + self.cfg["adapt_uncertainty_coef"] * uncertainty_loss
            + self.cfg["adapt_anchor_coef"] * anchor_loss
        )
        self.adapt_opt.zero_grad()
        total_loss.backward()
        self.adapt_opt.step()
        return (
            total_loss.item(),
            latent_loss.item(),
            action_loss.item(),
            uncertainty_loss.item(),
            anchor_loss.item(),
        )

    def train(self, n_episodes=None):
        n_episodes = n_episodes or self.cfg["train_episodes"]
        total_steps = 0
        for ep in range(n_episodes):
            state = self.env.reset()
            self._reset_history(state)
            ep_reward, ep_y_err = (0.0, 0.0)
            ep_a_loss, ep_c_loss = ([], [])
            for step in range(self.cfg["episode_length"]):
                history = self._history_vector()
                action, _, _ = self.select_action(state, history, evaluate=False, use_teacher=True)
                next_state, reward, done, info = self.env.step(action)
                next_history = self._append_history(next_state)
                self.buffer.store(
                    state, action, reward, next_state, float(done), history, next_history
                )
                if total_steps >= self.cfg["start_train_steps"]:
                    al, cl = self.update_rl()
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
            self.episode_mix_alpha.append(np.nan)
            self.episode_uncertainty.append(np.nan)
            if (ep + 1) % 20 == 0:
                avg_r = np.mean(self.episode_rewards[-20:])
                avg_e = np.mean(self.episode_y_errors[-20:])
                print(
                    f"Ep {ep + 1:>4d}/{n_episodes} | Reward {avg_r:>8.1f} | Y-err {avg_e:.4f} | Noise {self.noise:.3f}"
                )
        if len(self.buffer) < self.batch_size:
            return
        for step in range(self.cfg["adaptation_updates"]):
            losses = self.update_adaptation()
            if losses[0] is None:
                continue
            total_loss, latent_loss, action_loss, uncertainty_loss, anchor_loss = losses
            self.adaptation_losses.append(total_loss)
            self.adaptation_latent_losses.append(latent_loss)
            self.adaptation_action_losses.append(action_loss)
            self.adaptation_uncertainty_losses.append(uncertainty_loss)
            self.adaptation_anchor_losses.append(anchor_loss)
            if (step + 1) % max(self.cfg["adaptation_updates"] // 5, 1) == 0:
                print(
                    f"Adapt {step + 1:>4d}/{self.cfg['adaptation_updates']} | Total {total_loss:.4f} | Latent {latent_loss:.4f} | Action {action_loss:.4f} | Unc {uncertainty_loss:.4f}"
                )
        self.adaptation_trained = True
        state = self.env.reset()
        self._reset_history(state)
        for _ in range(min(self.cfg["episode_length"], 50)):
            history = self._history_vector()
            action, alpha, uncertainty = self.select_action(
                state, history, evaluate=True, use_teacher=False
            )
            next_state, _, done, _ = self.env.step(action)
            self.episode_mix_alpha.append(alpha)
            self.episode_uncertainty.append(uncertainty)
            state = next_state
            self._append_history(next_state)
            if done:
                break

    def save(self):
        torch.save(self.actor.state_dict(), self.cfg["actor_save"])
        torch.save(self.twin_critic.state_dict(), self.cfg["critic_save"])
        torch.save(self.teacher_encoder.state_dict(), self.cfg["teacher_save"])
        torch.save(self.adaptation_module.state_dict(), self.cfg["adapt_save"])
        np.savez(
            self.cfg["history_save"],
            episode_rewards=self.episode_rewards,
            episode_y_errors=self.episode_y_errors,
            episode_actor_losses=self.episode_actor_losses,
            episode_critic_losses=self.episode_critic_losses,
            episode_mix_alpha=self.episode_mix_alpha,
            episode_uncertainty=self.episode_uncertainty,
            adaptation_losses=self.adaptation_losses,
            adaptation_latent_losses=self.adaptation_latent_losses,
            adaptation_action_losses=self.adaptation_action_losses,
            adaptation_uncertainty_losses=self.adaptation_uncertainty_losses,
            adaptation_anchor_losses=self.adaptation_anchor_losses,
            adaptation_trained=np.array([int(self.adaptation_trained)], dtype=np.int32),
        )
