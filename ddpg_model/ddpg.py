import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from typing import Tuple, Dict
import random
from collections import deque
import os

class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super(Actor, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 400),
            nn.ReLU(),
            nn.Linear(400, 300),
            nn.ReLU(),
            nn.Linear(300, action_dim),
            nn.Sigmoid()  # Output between 0 and 1 for offloading ratios
        )
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)

class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super(Critic, self).__init__()
        self.state_layer = nn.Sequential(
            nn.Linear(state_dim, 400),
            nn.ReLU()
        )
        
        self.network = nn.Sequential(
            nn.Linear(400 + action_dim, 300),
            nn.ReLU(),
            nn.Linear(300, 1)
        )
        
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        state_features = self.state_layer(state)
        return self.network(torch.cat([state_features, action], dim=1))

class OUNoise:
    """Ornstein-Uhlenbeck process noise generator."""
    def __init__(self, size: int, mu: float = 0., theta: float = 0.15, sigma: float = 0.2):
        self.mu = mu * np.ones(size)
        self.theta = theta
        self.sigma = sigma
        self.state = np.copy(self.mu)
        self.reset()

    def reset(self):
        """Reset the internal state to mean."""
        self.state = np.copy(self.mu)

    def sample(self) -> np.ndarray:
        """Update internal state and return it as a noise sample."""
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(len(self.state))
        self.state += dx
        return self.state

class ReplayBuffer:
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state: np.ndarray, action: np.ndarray, reward: float, 
             next_state: np.ndarray, done: bool):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple:
        transitions = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*transitions)
        
        return (
            torch.FloatTensor(np.array(state)),
            torch.FloatTensor(np.array(action)),
            torch.FloatTensor(np.array(reward)),
            torch.FloatTensor(np.array(next_state)),
            torch.FloatTensor(np.array(done))
        )
    
    def __len__(self) -> int:
        return len(self.buffer)

class DDPG:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr_actor: float = 1e-4,
        lr_critic: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.001,
        buffer_size: int = 10000,
        batch_size: int = 64
    ):
        # Initialize networks
        self.actor = Actor(state_dim, action_dim)
        self.actor_target = Actor(state_dim, action_dim)
        self.actor_target.load_state_dict(self.actor.state_dict())
        
        self.critic = Critic(state_dim, action_dim)
        self.critic_target = Critic(state_dim, action_dim)
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # Initialize optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        
        # Initialize replay buffer
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        # Initialize noise process
        self.noise = OUNoise(action_dim)
        
        # Set hyperparameters
        self.gamma = gamma  # discount factor
        self.tau = tau  # soft update parameter
        self.batch_size = batch_size
        
        # Initialize device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
    
    def to(self, device: torch.device):
        """Move all networks to specified device."""
        self.actor = self.actor.to(device)
        self.actor_target = self.actor_target.to(device)
        self.critic = self.critic.to(device)
        self.critic_target = self.critic_target.to(device)
    
    def select_action(self, state: np.ndarray, add_noise: bool = True) -> np.ndarray:
        """Select an action given current state."""
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action = self.actor(state).cpu().numpy()[0]
            
            if add_noise:
                noise = self.noise.sample()
                action = np.clip(action + noise, 0, 1)
            
            return action
    
    def train(self, training_steps: int = 1) -> Dict[str, float]:
        """Train the DDPG agent using experiences from the replay buffer."""
        if len(self.replay_buffer) < self.batch_size:
            return {"actor_loss": 0.0, "critic_loss": 0.0}
        
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        
        for _ in range(training_steps):
            # Sample a batch of transitions
            state, action, reward, next_state, done = [
                x.to(self.device) for x in self.replay_buffer.sample(self.batch_size)
            ]
            
            # Compute target Q value
            next_action = self.actor_target(next_state)
            target_Q = self.critic_target(next_state, next_action)
            target_Q = reward.unsqueeze(1) + (1 - done.unsqueeze(1)) * self.gamma * target_Q
            
            # Compute current Q value
            current_Q = self.critic(state, action)
            
            # Compute critic loss and update
            critic_loss = F.mse_loss(current_Q, target_Q.detach())
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()
            
            # Compute actor loss and update
            actor_loss = -self.critic(state, self.actor(state)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            
            # Soft update target networks
            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic, self.critic_target)
            
            total_actor_loss += actor_loss.item()
            total_critic_loss += critic_loss.item()
        
        return {
            "actor_loss": total_actor_loss / training_steps,
            "critic_loss": total_critic_loss / training_steps
        }
    
    def _soft_update(self, local_model: nn.Module, target_model: nn.Module):
        """Soft update model parameters: θ_target = τ*θ_local + (1 - τ)*θ_target"""
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(
                self.tau * local_param.data + (1.0 - self.tau) * target_param.data
            )
    
    def save(self, path: str):
        """Save model parameters."""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_target_state_dict': self.actor_target.state_dict(),
            'critic_target_state_dict': self.critic_target.state_dict(),
        }, path)
    
    def load(self, path: str):
        """Load model parameters."""
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=self.device)
            self.actor.load_state_dict(checkpoint['actor_state_dict'])
            self.critic.load_state_dict(checkpoint['critic_state_dict'])
            self.actor_target.load_state_dict(checkpoint['actor_target_state_dict'])
            self.critic_target.load_state_dict(checkpoint['critic_target_state_dict'])
            print("Model loaded successfully!")
        else:
            print("No model found at specified path.") 