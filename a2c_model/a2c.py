import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict
import os


class ActorNet(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
            nn.Sigmoid(),  # actions in [0,1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CriticNet(nn.Module):
    def __init__(self, state_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class A2C:
    def __init__(self, state_dim: int, action_dim: int, lr_actor: float = 1e-4, lr_critic: float = 1e-3, gamma: float = 0.99):
        self.actor = ActorNet(state_dim, action_dim)
        self.critic = CriticNet(state_dim)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=lr_critic)
        self.gamma = gamma
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actor.to(self.device)
        self.critic.to(self.device)

    @torch.no_grad()
    def select_action(self, state: np.ndarray) -> np.ndarray:
        s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        action = self.actor(s).cpu().numpy()[0]
        return np.clip(action, 0.0, 1.0)

    def train_step(self, state: np.ndarray, action: np.ndarray, reward: float, next_state: np.ndarray, done: bool) -> Dict[str, float]:
        s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        ns = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        a = torch.FloatTensor(action).unsqueeze(0).to(self.device)
        r = torch.FloatTensor([reward]).to(self.device)
        d = torch.FloatTensor([float(done)]).to(self.device)

        # Critic target
        with torch.no_grad():
            target_v = r + (1.0 - d) * self.gamma * self.critic(ns)
        v = self.critic(s)
        critic_loss = F.mse_loss(v, target_v)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # Actor loss: maximize advantage via deterministic policy gradient surrogate
        pred_action = self.actor(s)
        advantage = (target_v - v).detach()
        # Encourage actions in the direction improving value; use L2 distance as simple surrogate
        actor_loss = (pred_action - a).pow(2).mean() * (-advantage.mean()).sign().abs()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        return {"actor_loss": actor_loss.item(), "critic_loss": critic_loss.item()}

    def save(self, path: str):
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
        }, path)

    def load(self, path: str):
        if os.path.exists(path):
            ckpt = torch.load(path, map_location=self.device)
            self.actor.load_state_dict(ckpt["actor"])
            self.critic.load_state_dict(ckpt["critic"])
            print("A2C model loaded successfully!")
        else:
            print("No A2C model found at specified path.")


