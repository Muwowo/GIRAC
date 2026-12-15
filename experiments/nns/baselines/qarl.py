import copy

import numpy as np
import torch
from torch import nn, optim
from torch.nn import functional as F

from .common import ReplayBuffer, TwinCritic

LOG_STD_MIN, LOG_STD_MAX = -20, 2


class GaussianActor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size=256):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.mean_head = nn.Linear(hidden_size, action_dim)
        self.log_std_head = nn.Linear(hidden_size, action_dim)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        mean = self.mean_head(x)
        log_std = torch.clamp(self.log_std_head(x), LOG_STD_MIN, LOG_STD_MAX)
        return (mean, log_std)

    def sample(self, state):
        mean, log_std = self.forward(state)
        std = torch.exp(log_std)
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        action = torch.tanh(x_t)
        log_prob = normal.log_prob(x_t) - torch.log(1 - action.pow(2) + 1e-06)
        return (action, log_prob.sum(dim=1, keepdim=True), mean)

    def deterministic(self, state):
        mean, _ = self.forward(state)
        return torch.tanh(mean)


class QARLAgent:
    def __init__(self, cfg, env):
        self.device = cfg["device"]
        self.cfg = cfg
        self.env = env
        self.cond_state_dim = env.state_dim + 1
        self.action_dim = env.action_dim
        hs = cfg["hidden_size_policy"]
        self.protagonist_actor = GaussianActor(self.cond_state_dim, self.action_dim, hs).to(
            self.device
        )
        self.protagonist_twin_critic = TwinCritic(self.cond_state_dim, self.action_dim, hs).to(
            self.device
        )
        self.target_protagonist_twin_critic = copy.deepcopy(self.protagonist_twin_critic)
        self.adversary_actor = GaussianActor(self.cond_state_dim, self.action_dim, hs).to(
            self.device
        )
        self.adversary_twin_critic = TwinCritic(self.cond_state_dim, self.action_dim, hs).to(
            self.device
        )
        self.target_adversary_twin_critic = copy.deepcopy(self.adversary_twin_critic)
        self.protagonist_actor_opt = optim.Adam(
            self.protagonist_actor.parameters(), lr=cfg["lr_actor"]
        )
        self.protagonist_critic_opt = optim.Adam(
            self.protagonist_twin_critic.parameters(), lr=cfg["lr_critic"]
        )
        self.adversary_actor_opt = optim.Adam(
            self.adversary_actor.parameters(), lr=cfg["lr_actor_adv"]
        )
        self.adversary_critic_opt = optim.Adam(
            self.adversary_twin_critic.parameters(), lr=cfg["lr_critic_adv"]
        )
        self.protagonist_buffer = ReplayBuffer(cfg["buffer_size"], device=self.device)
        self.adversary_buffer = ReplayBuffer(cfg["buffer_size"], device=self.device)
        self.gamma = cfg["gamma"]
        self.tau = cfg["tau"]
        self.batch_size = cfg["batch_size"]
        self.start_train_steps = cfg["start_train_steps"]
        self.auto_beta = cfg["auto_beta"]
        self.target_entropy = cfg.get("target_entropy", -float(self.action_dim))
        self.log_beta = torch.zeros(1, requires_grad=True, device=self.device)
        self.beta_opt = optim.Adam([self.log_beta], lr=cfg["lr_beta"])
        self.curriculum_k = float(cfg["initial_gamma_k"])
        self.curriculum_rate = float(cfg["gamma_rate"])
        self.episode_rewards = []
        self.episode_y_errors = []
        self.episode_actor_losses = []
        self.episode_critic_losses = []
        self.episode_adv_actor_losses = []
        self.episode_adv_critic_losses = []
        self.episode_adv_rewards = []
        self.beta_history = []
        self.temperature_history = []
        self.curriculum_k_history = []

    @property
    def beta(self):
        return self.log_beta.exp().item()

    def _condition_state(self, state, adv_temp):
        temp_feat = np.array([adv_temp * self.cfg["temp_feature_scale"]], dtype=np.float32)
        return np.concatenate([state.astype(np.float32), temp_feat], axis=0)

    def _extract_alpha(self, states):
        alpha = states[:, -1:].detach() / self.cfg["temp_feature_scale"]
        return torch.clamp(alpha, self.cfg["adv_temp_min"], self.cfg["adv_temp_max"])

    def _sample_adversary_temperature(self):
        adv_temp = np.random.gamma(
            shape=max(self.curriculum_k, 0.001), scale=1.0 / self.curriculum_rate
        )
        adv_temp = float(np.clip(adv_temp, self.cfg["adv_temp_min"], self.cfg["adv_temp_max"]))
        return adv_temp

    def _soft_update_protagonist(self):
        for tp, p in zip(
            self.target_protagonist_twin_critic.parameters(),
            self.protagonist_twin_critic.parameters(),
        ):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

    def _soft_update_adversary(self):
        for tp, p in zip(
            self.target_adversary_twin_critic.parameters(), self.adversary_twin_critic.parameters()
        ):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

    def _gamma_kl_same_rate(self, k_new, k_old):
        k_new_t = torch.tensor(float(max(k_new, 1e-06)), dtype=torch.float32)
        k_old_t = torch.tensor(float(max(k_old, 1e-06)), dtype=torch.float32)
        kl = (
            (k_new_t - k_old_t) * torch.special.digamma(k_new_t)
            - torch.lgamma(k_new_t)
            + torch.lgamma(k_old_t)
        )
        return float(torch.clamp(kl, min=0.0).item())

    def _project_curriculum_step(self, target_k):
        old_k = self.curriculum_k
        if abs(target_k - old_k) < 1e-09:
            return old_k
        eps = self.cfg["curriculum_kl_step"]
        if self._gamma_kl_same_rate(target_k, old_k) <= eps:
            return target_k
        if target_k < old_k:
            low, high = (target_k, old_k)
            best = old_k
            for _ in range(30):
                mid = 0.5 * (low + high)
                if self._gamma_kl_same_rate(mid, old_k) <= eps:
                    best = mid
                    high = mid
                else:
                    low = mid
            return best
        low, high = (old_k, target_k)
        best = old_k
        for _ in range(30):
            mid = 0.5 * (low + high)
            if self._gamma_kl_same_rate(mid, old_k) <= eps:
                best = mid
                low = mid
            else:
                high = mid
        return best

    def _update_curriculum(self, protagonist_reward):
        old_k = self.curriculum_k
        if protagonist_reward >= self.cfg["performance_lower_bound"]:
            target_k = max(self.cfg["target_gamma_k"], old_k - self.cfg["curriculum_step_k"])
        else:
            target_k = min(self.cfg["initial_gamma_k"], old_k + self.cfg["curriculum_recovery_k"])
        self.curriculum_k = float(
            np.clip(
                self._project_curriculum_step(target_k),
                self.cfg["target_gamma_k"],
                self.cfg["initial_gamma_k"],
            )
        )

    def select_protagonist_action(self, state_cond, evaluate=False):
        with torch.no_grad():
            s = torch.FloatTensor(state_cond).unsqueeze(0).to(self.device)
            if evaluate:
                action = self.protagonist_actor.deterministic(s).cpu().numpy()[0]
            else:
                action, _, _ = self.protagonist_actor.sample(s)
                action = action.cpu().numpy()[0]
        return np.clip(action, -1, 1)

    def select_adversary_action(self, state_cond, evaluate=False):
        with torch.no_grad():
            s = torch.FloatTensor(state_cond).unsqueeze(0).to(self.device)
            if evaluate:
                action = self.adversary_actor.deterministic(s).cpu().numpy()[0]
            else:
                action, _, _ = self.adversary_actor.sample(s)
                action = action.cpu().numpy()[0]
        return np.clip(action, -1, 1)

    def update_protagonist(self):
        if len(self.protagonist_buffer) < self.batch_size:
            return (None, None)
        states, actions, rewards, next_states, dones = self.protagonist_buffer.sample_tensor(
            self.batch_size
        )
        with torch.no_grad():
            next_actions, next_log_prob, _ = self.protagonist_actor.sample(next_states)
            tq1, tq2 = self.target_protagonist_twin_critic(next_states, next_actions)
            target_q = rewards + self.gamma * (1 - dones) * (
                torch.min(tq1, tq2) - self.log_beta.exp() * next_log_prob
            )
        q1, q2 = self.protagonist_twin_critic(states, actions)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.protagonist_critic_opt.zero_grad()
        critic_loss.backward()
        self.protagonist_critic_opt.step()
        new_actions, log_prob, _ = self.protagonist_actor.sample(states)
        q1_new, q2_new = self.protagonist_twin_critic(states, new_actions)
        actor_loss = (self.log_beta.exp() * log_prob - torch.min(q1_new, q2_new)).mean()
        self.protagonist_actor_opt.zero_grad()
        actor_loss.backward()
        self.protagonist_actor_opt.step()
        if self.auto_beta:
            beta_loss = -(self.log_beta * (log_prob + self.target_entropy).detach()).mean()
            self.beta_opt.zero_grad()
            beta_loss.backward()
            self.beta_opt.step()
        self._soft_update_protagonist()
        return (actor_loss.item(), critic_loss.item())

    def update_adversary(self):
        if len(self.adversary_buffer) < self.batch_size:
            return (None, None)
        states, actions, rewards, next_states, dones = self.adversary_buffer.sample_tensor(
            self.batch_size
        )
        with torch.no_grad():
            next_actions, next_log_prob, _ = self.adversary_actor.sample(next_states)
            next_alpha = self._extract_alpha(next_states)
            tq1, tq2 = self.target_adversary_twin_critic(next_states, next_actions)
            target_q = rewards + self.gamma * (1 - dones) * (
                torch.min(tq1, tq2) - next_alpha * next_log_prob
            )
        q1, q2 = self.adversary_twin_critic(states, actions)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.adversary_critic_opt.zero_grad()
        critic_loss.backward()
        self.adversary_critic_opt.step()
        new_actions, log_prob, _ = self.adversary_actor.sample(states)
        alpha = self._extract_alpha(states)
        q1_new, q2_new = self.adversary_twin_critic(states, new_actions)
        actor_loss = (alpha * log_prob - torch.min(q1_new, q2_new)).mean()
        self.adversary_actor_opt.zero_grad()
        actor_loss.backward()
        self.adversary_actor_opt.step()
        self._soft_update_adversary()
        return (actor_loss.item(), critic_loss.item())

    def train(self, n_episodes=None):
        n_episodes = n_episodes or self.cfg["train_episodes"]
        total_protagonist_steps = 0
        total_adversary_steps = 0
        for ep in range(n_episodes):
            adv_temp = self._sample_adversary_temperature()
            self.temperature_history.append(adv_temp)
            self.curriculum_k_history.append(self.curriculum_k)
            state = self.env.reset()
            adv_ep_reward = 0.0
            adv_actor_losses, adv_critic_losses = ([], [])
            for _ in range(self.cfg["episode_length"]):
                state_cond = self._condition_state(state, adv_temp)
                protagonist_action = self.select_protagonist_action(state_cond, evaluate=False)
                adversary_action = self.select_adversary_action(state_cond, evaluate=False)
                next_state, reward, done, _ = self.env.step(protagonist_action, adversary_action)
                next_state_cond = self._condition_state(next_state, adv_temp)
                self.adversary_buffer.store(
                    state_cond, adversary_action, -reward, next_state_cond, float(done)
                )
                if total_adversary_steps >= self.start_train_steps:
                    al, cl = self.update_adversary()
                    if al is not None:
                        adv_actor_losses.append(al)
                        adv_critic_losses.append(cl)
                state = next_state
                adv_ep_reward += -reward
                total_adversary_steps += 1
                if done:
                    break
            state = self.env.reset()
            pro_ep_reward, pro_ep_y_err = (0.0, 0.0)
            pro_actor_losses, pro_critic_losses = ([], [])
            for step in range(self.cfg["episode_length"]):
                state_cond = self._condition_state(state, adv_temp)
                protagonist_action = self.select_protagonist_action(state_cond, evaluate=False)
                adversary_action = self.select_adversary_action(state_cond, evaluate=False)
                next_state, reward, done, info = self.env.step(protagonist_action, adversary_action)
                next_state_cond = self._condition_state(next_state, adv_temp)
                self.protagonist_buffer.store(
                    state_cond, protagonist_action, reward, next_state_cond, float(done)
                )
                if total_protagonist_steps >= self.start_train_steps:
                    al, cl = self.update_protagonist()
                    if al is not None:
                        pro_actor_losses.append(al)
                        pro_critic_losses.append(cl)
                state = next_state
                pro_ep_reward += reward
                pro_ep_y_err += np.sum(info["y_error"])
                total_protagonist_steps += 1
                if done:
                    break
            self._update_curriculum(pro_ep_reward)
            self.episode_rewards.append(pro_ep_reward)
            self.episode_y_errors.append(pro_ep_y_err / max(step + 1, 1))
            self.episode_actor_losses.append(
                np.mean(pro_actor_losses) if pro_actor_losses else np.nan
            )
            self.episode_critic_losses.append(
                np.mean(pro_critic_losses) if pro_critic_losses else np.nan
            )
            self.episode_adv_actor_losses.append(
                np.mean(adv_actor_losses) if adv_actor_losses else np.nan
            )
            self.episode_adv_critic_losses.append(
                np.mean(adv_critic_losses) if adv_critic_losses else np.nan
            )
            self.episode_adv_rewards.append(adv_ep_reward)
            self.beta_history.append(self.beta)
            if (ep + 1) % 20 == 0:
                avg_r = np.mean(self.episode_rewards[-20:])
                avg_e = np.mean(self.episode_y_errors[-20:])
                avg_t = np.mean(self.temperature_history[-20:])
                print(
                    f"Ep {ep + 1:>4d}/{n_episodes} | Reward {avg_r:>8.1f} | Y-err {avg_e:.4f} | Beta {self.beta:.4f} | Alpha {avg_t:.4f} | k {self.curriculum_k:.2f}"
                )

    def save(self):
        torch.save(self.protagonist_actor.state_dict(), self.cfg["pro_actor_save"])
        torch.save(self.protagonist_twin_critic.state_dict(), self.cfg["pro_critic_save"])
        torch.save(self.adversary_actor.state_dict(), self.cfg["adv_actor_save"])
        torch.save(self.adversary_twin_critic.state_dict(), self.cfg["adv_critic_save"])
        np.savez(
            self.cfg["history_save"],
            episode_rewards=self.episode_rewards,
            episode_y_errors=self.episode_y_errors,
            episode_actor_losses=self.episode_actor_losses,
            episode_critic_losses=self.episode_critic_losses,
            episode_adv_actor_losses=self.episode_adv_actor_losses,
            episode_adv_critic_losses=self.episode_adv_critic_losses,
            episode_adv_rewards=self.episode_adv_rewards,
            beta_history=self.beta_history,
            temperature_history=self.temperature_history,
            curriculum_k_history=self.curriculum_k_history,
            log_beta=np.array([self.log_beta.item()], dtype=np.float32),
            curriculum_k=np.array([self.curriculum_k], dtype=np.float32),
        )
