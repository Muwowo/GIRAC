import numpy as np
import torch
from torch import nn, optim
from torch.nn import functional as F


class RolloutBuffer:
    def __init__(self, device="cpu"):
        self.device = device
        self.states, self.actions, self.rewards, self.dones = ([], [], [], [])
        self.log_probs, self.values = ([], [])

    def store(self, state, action, reward, done, log_prob, value):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)

    def clear(self):
        self.states, self.actions, self.rewards, self.dones, self.log_probs, self.values = (
            [],
            [],
            [],
            [],
            [],
            [],
        )

    def compute_gae(self, last_value, gamma, lam):
        rewards = np.array(self.rewards)
        dones = np.array(self.dones, dtype=np.float32)
        values = np.array(self.values + [last_value])
        advantages = np.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + gamma * lam * (1 - dones[t]) * gae
            advantages[t] = gae
        returns = advantages + values[:-1]
        return (advantages, returns)

    def get_tensors(self):
        return (
            torch.FloatTensor(np.array(self.states)).to(self.device),
            torch.FloatTensor(np.array(self.actions)).to(self.device),
            torch.FloatTensor(np.array(self.log_probs)).to(self.device),
            torch.FloatTensor(np.array(self.values)).to(self.device),
        )


class PPOActor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size=256):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.mean_head = nn.Linear(hidden_size, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)

    def forward(self, state):
        x = torch.tanh(self.fc1(state))
        x = torch.tanh(self.fc2(x))
        mean = self.mean_head(x)
        std = torch.exp(torch.clamp(self.log_std, -20, 2))
        return (mean, std)

    def get_dist(self, state):
        mean, std = self.forward(state)
        return torch.distributions.Normal(mean, std)

    def act(self, state):
        dist = self.get_dist(state)
        action = dist.sample()
        return (torch.tanh(action), dist.log_prob(action).sum(dim=-1))

    def evaluate(self, state, action):
        dist = self.get_dist(state)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return (log_prob, entropy)

    def deterministic(self, state):
        mean, _ = self.forward(state)
        return torch.tanh(mean)


class PPOCritic(nn.Module):
    def __init__(self, state_dim, hidden_size=256):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.value_head = nn.Linear(hidden_size, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def forward(self, state):
        x = torch.tanh(self.fc1(state))
        x = torch.tanh(self.fc2(x))
        return self.value_head(x).squeeze(-1)


class PPOAgent:
    def __init__(self, cfg, env):
        self.device = cfg["device"]
        self.cfg = cfg
        self.env = env
        sd, ad, hs = (env.state_dim, env.action_dim, cfg["hidden_size_policy"])
        self.actor = PPOActor(sd, ad, hs).to(self.device)
        self.critic = PPOCritic(sd, hs).to(self.device)
        self.optimizer = optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=cfg["lr"], eps=1e-05
        )
        self.buffer = RolloutBuffer(device=self.device)
        self.gamma = cfg["gamma"]
        self.gae_lambda = cfg["gae_lambda"]
        self.clip_eps = cfg["clip_eps"]
        self.vf_coef = cfg["vf_coef"]
        self.ent_coef = cfg["ent_coef"]
        self.max_grad_norm = cfg["max_grad_norm"]
        self.n_update_epochs = cfg["n_update_epochs"]
        self.mini_batch_size = cfg["mini_batch_size"]
        self.episode_rewards = []
        self.episode_y_errors = []
        self.episode_actor_losses = []
        self.episode_critic_losses = []

    def select_action(self, state, evaluate=False):
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            if evaluate:
                return (self.actor.deterministic(s).cpu().numpy()[0], 0.0, 0.0)
            action, log_prob = self.actor.act(s)
            value = self.critic(s)
        return (np.clip(action.cpu().numpy()[0], -1, 1), log_prob.item(), value.item())

    def update(self):
        last_state = (
            torch.FloatTensor(np.array(self.buffer.states[-1])).unsqueeze(0).to(self.device)
        )
        with torch.no_grad():
            last_value = self.critic(last_state).item()
        advantages, returns = self.buffer.compute_gae(last_value, self.gamma, self.gae_lambda)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-08)
        states, actions, old_log_probs, old_values = self.buffer.get_tensors()
        n = len(states)
        all_al, all_cl = ([], [])
        for _ in range(self.n_update_epochs):
            indices = np.arange(n)
            np.random.shuffle(indices)
            for start in range(0, n, self.mini_batch_size):
                mb = indices[start : start + self.mini_batch_size]
                mb_states, mb_actions = (states[mb], actions[mb])
                mb_old_lp, mb_adv, mb_ret = (old_log_probs[mb], advantages[mb], returns[mb])
                new_lp, entropy = self.actor.evaluate(mb_states, mb_actions)
                ratio = torch.exp(new_lp - mb_old_lp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * mb_adv
                actor_loss = -torch.min(surr1, surr2).mean()
                values = self.critic(mb_states)
                critic_loss = F.mse_loss(values, mb_ret)
                loss = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy.mean()
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.max_grad_norm,
                )
                self.optimizer.step()
                all_al.append(actor_loss.item())
                all_cl.append(critic_loss.item())
        self.buffer.clear()
        return (np.mean(all_al), np.mean(all_cl))

    def train(self, n_episodes=None):
        n_episodes = n_episodes or self.cfg["train_episodes"]
        for ep in range(n_episodes):
            state = self.env.reset()
            ep_reward, ep_y_err = (0.0, 0.0)
            for step in range(self.cfg["episode_length"]):
                action, log_prob, value = self.select_action(state)
                next_state, reward, done, info = self.env.step(action)
                self.buffer.store(state, action, reward, float(done), log_prob, value)
                state = next_state
                ep_reward += reward
                ep_y_err += np.sum(info["y_error"])
                if done:
                    break
            al, cl = self.update()
            self.episode_rewards.append(ep_reward)
            self.episode_y_errors.append(ep_y_err / max(step + 1, 1))
            self.episode_actor_losses.append(al)
            self.episode_critic_losses.append(cl)
            if (ep + 1) % 20 == 0:
                print(
                    f"Ep {ep + 1:>4d}/{n_episodes} | Reward {np.mean(self.episode_rewards[-20:]):>8.1f} | Y-err {np.mean(self.episode_y_errors[-20:]):.4f}"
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


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size=256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden_size, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.value_head = nn.Linear(hidden_size, 1)
        for m in self.shared.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.constant_(self.mean_head.bias, 0)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.constant_(self.value_head.bias, 0)

    def forward(self, state):
        x = self.shared(state)
        mean = self.mean_head(x)
        std = torch.exp(torch.clamp(self.log_std, -20, 2))
        value = self.value_head(x).squeeze(-1)
        return (mean, std, value)

    def get_dist_value(self, state):
        mean, std, value = self.forward(state)
        dist = torch.distributions.Normal(mean, std)
        return (dist, value)

    def act(self, state):
        dist, value = self.get_dist_value(state)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return (torch.tanh(action), log_prob, value)

    def evaluate(self, state, action):
        dist, value = self.get_dist_value(state)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return (log_prob, value, entropy)

    def deterministic(self, state):
        mean, _, _ = self.forward(state)
        return torch.tanh(mean)


class A2CAgent:
    def __init__(self, cfg, envs):
        self.device = cfg["device"]
        self.cfg = cfg
        self.envs = envs
        self.n_envs = len(envs)
        sd, ad, hs = (envs[0].state_dim, envs[0].action_dim, cfg["hidden_size_policy"])
        self.model = ActorCritic(sd, ad, hs).to(self.device)
        self.optimizer = optim.RMSprop(self.model.parameters(), lr=cfg["lr"], alpha=0.99, eps=1e-05)
        self.gamma = cfg["gamma"]
        self.n_steps = cfg["n_steps"]
        self.vf_coef = cfg["vf_coef"]
        self.ent_coef = cfg["ent_coef"]
        self.max_grad_norm = cfg["max_grad_norm"]
        self.episode_rewards = []
        self.episode_y_errors = []
        self.episode_actor_losses = []
        self.episode_critic_losses = []

    def select_action(self, state, evaluate=False):
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            if evaluate:
                return self.model.deterministic(s).cpu().numpy()[0]
            action, log_prob, value = self.model.act(s)
        return (np.clip(action.cpu().numpy()[0], -1, 1), log_prob.item(), value.item())

    def compute_n_step_returns(self, rewards, dones, last_values):
        n = len(rewards)
        returns = np.zeros_like(rewards)
        for i in range(self.n_envs):
            R = last_values[i]
            for t in reversed(range(n)):
                R = rewards[t][i] + self.gamma * R * (1 - dones[t][i])
                returns[t][i] = R
        return returns

    def train(self, n_episodes=None):
        n_episodes = n_episodes or self.cfg["train_episodes"]
        ep_len = self.cfg["episode_length"]
        for ep in range(n_episodes):
            states = [env.reset() for env in self.envs]
            ep_reward = 0.0
            ep_y_err = 0.0
            ep_steps = 0
            all_al, all_cl = ([], [])
            for step in range(0, ep_len, self.n_steps):
                mb_states, mb_actions, mb_rewards, mb_dones, mb_log_probs, mb_values = (
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                )
                for t in range(self.n_steps):
                    s_batch = []
                    a_batch = []
                    r_batch = []
                    d_batch = []
                    lp_batch = []
                    v_batch = []
                    for i, env in enumerate(self.envs):
                        action, log_prob, value = self.select_action(states[i])
                        ns, reward, done, info = env.step(action)
                        s_batch.append(states[i])
                        a_batch.append(action)
                        r_batch.append(reward)
                        d_batch.append(float(done))
                        lp_batch.append(log_prob)
                        v_batch.append(value)
                        ep_reward += reward / self.n_envs
                        ep_y_err += np.sum(info["y_error"]) / self.n_envs
                        ep_steps += 1
                        states[i] = ns if not done else env.reset()
                    mb_states.append(s_batch)
                    mb_actions.append(a_batch)
                    mb_rewards.append(r_batch)
                    mb_dones.append(d_batch)
                    mb_log_probs.append(lp_batch)
                    mb_values.append(v_batch)
                with torch.no_grad():
                    last_vals = [
                        self.model(torch.FloatTensor(states[i]).unsqueeze(0).to(self.device))[
                            2
                        ].item()
                        for i in range(self.n_envs)
                    ]
                returns = self.compute_n_step_returns(
                    np.array(mb_rewards), np.array(mb_dones), last_vals
                )
                all_states = torch.FloatTensor(
                    np.array(mb_states).reshape(-1, self.envs[0].state_dim)
                ).to(self.device)
                all_actions = torch.FloatTensor(
                    np.array(mb_actions).reshape(-1, self.envs[0].action_dim)
                ).to(self.device)
                all_returns = torch.FloatTensor(returns.flatten()).to(self.device)
                torch.FloatTensor(np.array(mb_log_probs).flatten()).to(self.device)
                log_probs, values, entropy = self.model.evaluate(all_states, all_actions)
                advantages = all_returns - values.detach()
                actor_loss = -(log_probs * advantages).mean()
                critic_loss = F.mse_loss(values, all_returns)
                loss = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy.mean()
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                all_al.append(actor_loss.item())
                all_cl.append(critic_loss.item())
            self.episode_rewards.append(ep_reward)
            self.episode_y_errors.append(ep_y_err / max(ep_steps / self.n_envs, 1))
            self.episode_actor_losses.append(np.mean(all_al))
            self.episode_critic_losses.append(np.mean(all_cl))
            if (ep + 1) % 20 == 0:
                print(
                    f"Ep {ep + 1:>4d}/{n_episodes} | Reward {np.mean(self.episode_rewards[-20:]):>8.1f} | Y-err {np.mean(self.episode_y_errors[-20:]):.4f}"
                )

    def save(self):
        torch.save(self.model.state_dict(), self.cfg["actor_save"])
        np.savez(
            self.cfg["history_save"],
            episode_rewards=self.episode_rewards,
            episode_y_errors=self.episode_y_errors,
            episode_actor_losses=self.episode_actor_losses,
            episode_critic_losses=self.episode_critic_losses,
        )
