"""Squashed Gaussian A2C and PPO policies with the shared history encoder."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from girac.networks import GIRACActor, GIRACCritic

from .common import SPECS, encoder


class OnPolicyAgent:
    def __init__(self, case, mode, device):
        self.mode, self.device = mode, device
        inputs = SPECS[case]["u"]
        self.actor = GIRACActor(encoder(case), inputs).to(device)
        self.value = GIRACCritic(encoder(case), action_dim=0).to(device)
        self.log_std = nn.Parameter(torch.full((inputs,), -0.6, device=device))
        self.params = [*self.actor.parameters(), *self.value.parameters(), self.log_std]
        ppo = mode == "PPO-encoder"
        self.optim = torch.optim.Adam(self.params, lr=3e-4 if ppo else 7e-4)
        self.rollout = 200 if ppo else 20
        self.epochs = 4 if ppo else 1
        self.gamma = 0.99
        self.lam = 0.95

    def distribution(self, states):
        features, _ = self.actor.encoder(states)
        return Normal(self.actor.head(features), self.log_std.clamp(-5, 1).exp())

    def values(self, states):
        return self.value(states, states.new_empty((len(states), 0))).squeeze(-1)

    @staticmethod
    def log_probability(distribution, latent):
        correction = 2 * (np.log(2.0) - latent - F.softplus(-2 * latent))
        return (distribution.log_prob(latent) - correction).sum(-1)

    @torch.no_grad()
    def sample(self, state):
        state = torch.as_tensor(state, device=self.device).unsqueeze(0)
        distribution = self.distribution(state)
        latent = distribution.sample()
        value = self.values(state)[0].item()
        logp = self.log_probability(distribution, latent)[0].item()
        return latent.tanh()[0].cpu().numpy(), latent[0], value, logp

    def update(self, rollout, state, done):
        with torch.no_grad():
            x = torch.as_tensor(state, device=self.device).unsqueeze(0)
            next_value = 0.0 if done else self.values(x)[0].item()
            states, latent, reward, values, old_logp = zip(*rollout)
            advantage = np.zeros(len(rollout), dtype=np.float32)
            gae = 0.0
            for i in reversed(range(len(rollout))):
                error = 0.1 * reward[i] + self.gamma * next_value - values[i]
                gae = error + self.gamma * self.lam * gae
                advantage[i] = gae
                next_value = values[i]
            returns = advantage + np.asarray(values, dtype=np.float32)
            target = torch.as_tensor(returns, device=self.device)
            normalized = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            adv = torch.as_tensor(normalized, device=self.device)
            states = torch.as_tensor(np.stack(states), device=self.device)
            latent = torch.stack(latent)
            old_logp = torch.tensor(old_logp, device=self.device)
        for _ in range(self.epochs):
            for indices in torch.randperm(len(rollout), device=self.device).split(64):
                distribution = self.distribution(states[indices])
                logp = self.log_probability(distribution, latent[indices])
                if self.mode == "PPO-encoder":
                    ratio = (logp - old_logp[indices]).exp()
                    clipped = ratio.clamp(0.8, 1.2)
                    loss = -torch.minimum(ratio * adv[indices], clipped * adv[indices]).mean()
                else:
                    loss = -(logp * adv[indices]).mean()
                value_loss = F.mse_loss(self.values(states[indices]), target[indices])
                entropy = distribution.entropy().sum(-1).mean()
                self.optim.zero_grad()
                (loss + 0.5 * value_loss - 0.01 * entropy).backward()
                nn.utils.clip_grad_norm_(self.params, 0.5)
                self.optim.step()
