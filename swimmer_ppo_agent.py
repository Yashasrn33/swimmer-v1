"""
Swimmer-v5 Reinforcement Learning Agent using PPO

This script implements a complete PPO (Proximal Policy Optimization) agent
to master the Swimmer-v5 environment from Gymnasium.

The goal is to teach a three-segment swimmer to move forward as quickly 
as possible by applying torque to its joints.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
import gymnasium as gym
from collections import deque
import matplotlib.pyplot as plt
from typing import Tuple, List


class PPOActor(nn.Module):
    """
    Actor network for PPO that outputs action mean and log standard deviation.
    
    Architecture:
    - Input: 8-dimensional observation space (angles and velocities)
    - Hidden layers: Two fully connected layers with ReLU activation
    - Output: Mean and log_std for continuous action distribution
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super(PPOActor, self).__init__()
        
        # Shared layers for feature extraction
        self.shared_layers = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Action mean output
        self.action_mean = nn.Linear(hidden_dim, action_dim)
        
        # Log standard deviation (learnable parameter)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the actor network.
        
        Args:
            state: Batch of states [batch_size, state_dim]
            
        Returns:
            action_mean: Mean of action distribution [batch_size, action_dim]
            action_std: Standard deviation of action distribution [batch_size, action_dim]
        """
        features = self.shared_layers(state)
        action_mean = torch.tanh(self.action_mean(features))  # Actions bounded to [-1, 1]
        action_std = torch.exp(self.log_std.expand_as(action_mean))
        
        return action_mean, action_std


class PPOCritic(nn.Module):
    """
    Critic network for PPO that estimates state values.
    
    Architecture:
    - Input: 8-dimensional observation space
    - Hidden layers: Two fully connected layers with ReLU activation
    - Output: Single value estimate
    """
    
    def __init__(self, state_dim: int, hidden_dim: int = 256):
        super(PPOCritic, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the critic network.
        
        Args:
            state: Batch of states [batch_size, state_dim]
            
        Returns:
            value: State value estimates [batch_size, 1]
        """
        return self.network(state)


class PPOAgent:
    """
    PPO Agent for continuous control tasks.
    
    Hyperparameters chosen for stable learning:
    - Learning rate: 3e-4 (common choice for PPO)
    - Clip ratio: 0.2 (standard PPO clipping)
    - Value function coefficient: 0.5
    - Entropy coefficient: 0.01 (encourages exploration)
    - GAE lambda: 0.95 (bias-variance tradeoff)
    - Discount factor: 0.99 (long-term rewards)
    """
    
    def __init__(self, state_dim: int, action_dim: int, lr: float = 3e-4, 
                 clip_ratio: float = 0.2, value_coeff: float = 0.5, 
                 entropy_coeff: float = 0.01, gamma: float = 0.99, 
                 gae_lambda: float = 0.95):
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Networks
        self.actor = PPOActor(state_dim, action_dim).to(self.device)
        self.critic = PPOCritic(state_dim).to(self.device)
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)
        
        # Hyperparameters
        self.clip_ratio = clip_ratio
        self.value_coeff = value_coeff
        self.entropy_coeff = entropy_coeff
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        
        # Storage for trajectory data
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
        
    def get_action(self, state: np.ndarray, training: bool = True) -> Tuple[np.ndarray, float, float]:
        """
        Sample action from the current policy.
        
        Args:
            state: Current environment state
            training: Whether in training mode (affects action sampling)
            
        Returns:
            action: Sampled action
            log_prob: Log probability of the action
            value: State value estimate
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action_mean, action_std = self.actor(state_tensor)
            value = self.critic(state_tensor)
            
            if training:
                # Sample from the distribution during training
                dist = Normal(action_mean, action_std)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum(dim=-1)
            else:
                # Use mean action during evaluation
                action = action_mean
                log_prob = torch.zeros(1)
                
        return action.cpu().numpy().flatten(), log_prob.item(), value.item()
    
    def store_transition(self, state: np.ndarray, action: np.ndarray, 
                        reward: float, value: float, log_prob: float, done: bool):
        """Store transition data for later training."""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)
    
    def compute_gae(self, next_value: float = 0.0) -> Tuple[List[float], List[float]]:
        """
        Compute Generalized Advantage Estimation (GAE).
        
        GAE helps reduce variance in advantage estimates while maintaining
        low bias, leading to more stable learning.
        
        Args:
            next_value: Value of the next state (0 if terminal)
            
        Returns:
            advantages: GAE advantages
            returns: Discounted returns
        """
        advantages = []
        returns = []
        
        advantage = 0
        next_value = next_value
        
        # Compute advantages in reverse order
        for i in reversed(range(len(self.rewards))):
            delta = self.rewards[i] + self.gamma * next_value * (1 - self.dones[i]) - self.values[i]
            advantage = delta + self.gamma * self.gae_lambda * (1 - self.dones[i]) * advantage
            
            advantages.insert(0, advantage)
            returns.insert(0, advantage + self.values[i])
            
            next_value = self.values[i]
            
        return advantages, returns
    
    def update(self, ppo_epochs: int = 10, batch_size: int = 64, next_value: float = 0.0):
        """
        Update the policy using PPO algorithm.
        
        Args:
            ppo_epochs: Number of epochs to train on collected data
            batch_size: Batch size for mini-batch updates
            next_value: Value of the next state (0 if terminal)
        """
        if len(self.states) == 0:
            return
            
        # Compute advantages and returns
        advantages, returns = self.compute_gae(next_value)
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions = torch.FloatTensor(np.array(self.actions)).to(self.device)
        old_log_probs = torch.FloatTensor(self.log_probs).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO update
        for _ in range(ppo_epochs):
            # Generate random indices for mini-batches
            indices = torch.randperm(len(states))
            
            for start in range(0, len(states), batch_size):
                end = start + batch_size
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Actor loss
                action_mean, action_std = self.actor(batch_states)
                dist = Normal(action_mean, action_std)
                new_log_probs = dist.log_prob(batch_actions).sum(dim=-1)
                
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # Entropy bonus for exploration
                entropy = dist.entropy().sum(dim=-1).mean()
                
                # Critic loss
                values = self.critic(batch_states).squeeze()
                critic_loss = F.mse_loss(values, batch_returns)
                
                # Total loss
                total_loss = actor_loss + self.value_coeff * critic_loss - self.entropy_coeff * entropy
                
                # Update actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward(retain_graph=True)
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()
                
                # Update critic
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()
        
        # Clear trajectory data
        self.clear_memory()
    
    def clear_memory(self):
        """Clear stored trajectory data."""
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.dones.clear()


def train_agent(env_name: str = "Swimmer-v5", total_timesteps: int = 1000000, 
                update_interval: int = 2048, eval_interval: int = 50000):
    """
    Train the PPO agent on the Swimmer-v5 environment.
    
    Args:
        env_name: Environment name
        total_timesteps: Total training timesteps
        update_interval: How often to update the policy (in timesteps)
        eval_interval: How often to evaluate the agent
    """
    
    # Create environment
    env = gym.make(env_name)
    eval_env = gym.make(env_name, render_mode="rgb_array")
    
    print(f"Environment: {env_name}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    print(f"Max episode steps: {env.spec.max_episode_steps}")
    
    # Verify environment specifications
    assert env.action_space.shape[0] == 2, "Expected 2-dimensional action space"
    assert env.observation_space.shape[0] == 8, "Expected 8-dimensional observation space"
    assert env.action_space.low[0] == -1.0 and env.action_space.high[0] == 1.0, "Actions should be in [-1, 1]"
    
    # Initialize agent
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    agent = PPOAgent(state_dim, action_dim)
    
    # Training metrics
    episode_rewards = deque(maxlen=100)
    timestep = 0
    episode = 0
    
    # Reset environment
    state, _ = env.reset()
    episode_reward = 0
    episode_length = 0
    
    print("Starting training...")
    
    while timestep < total_timesteps:
        # Collect trajectory data
        for _ in range(update_interval):
            action, log_prob, value = agent.get_action(state, training=True)
            
            # Take action in environment
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Store transition
            agent.store_transition(state, action, reward, value, log_prob, done)
            
            # Update metrics
            episode_reward += reward
            episode_length += 1
            timestep += 1
            
            if done:
                episode_rewards.append(episode_reward)
                episode += 1
                
                if episode % 50 == 0:
                    avg_reward = np.mean(episode_rewards)
                    print(f"Episode {episode}, Timestep {timestep}, "
                          f"Avg Reward (last 100): {avg_reward:.2f}, "
                          f"Episode Length: {episode_length}")
                
                # Reset environment
                state, _ = env.reset()
                episode_reward = 0
                episode_length = 0
            else:
                state = next_state
            
            if timestep >= total_timesteps:
                break
        
        # Update policy
        if len(agent.states) > 0:
            if not done:
                _, _, next_value = agent.get_action(state, training=True)
            else:
                next_value = 0.0
            
            agent.update(next_value=next_value)
        
        # Evaluate agent
        if timestep % eval_interval == 0:
            eval_reward = evaluate_agent(agent, eval_env, num_episodes=5)
            print(f"\n=== Evaluation at timestep {timestep} ===")
            print(f"Average evaluation reward: {eval_reward:.2f}")
            print("="*40 + "\n")
    
    print("Training completed!")
    
    # Final evaluation
    final_reward = evaluate_agent(agent, eval_env, num_episodes=10)
    print(f"Final average reward: {final_reward:.2f}")
    
    env.close()
    eval_env.close()
    
    return agent


def evaluate_agent(agent: PPOAgent, env: gym.Env, num_episodes: int = 5) -> float:
    """
    Evaluate the trained agent.
    
    Args:
        agent: Trained PPO agent
        env: Environment for evaluation
        num_episodes: Number of episodes to evaluate
        
    Returns:
        Average reward over evaluation episodes
    """
    total_rewards = []
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action, _, _ = agent.get_action(state, training=False)
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            done = terminated or truncated
        
        total_rewards.append(episode_reward)
    
    return np.mean(total_rewards)


def render_agent_performance(agent: PPOAgent, env_name: str = "Swimmer-v5", num_episodes: int = 3):
    """
    Render the trained agent's performance.
    
    Args:
        agent: Trained PPO agent
        env_name: Environment name
        num_episodes: Number of episodes to render
    """
    # Create environment with human rendering
    env = gym.make(env_name, render_mode="human")
    
    print(f"Rendering {num_episodes} episodes of trained agent...")
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        step = 0
        done = False
        
        print(f"\nEpisode {episode + 1}")
        
        while not done:
            action, _, _ = agent.get_action(state, training=False)
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            step += 1
            done = terminated or truncated
            
            # Print progress every 100 steps
            if step % 100 == 0:
                print(f"  Step {step}, Reward: {episode_reward:.2f}")
        
        print(f"  Episode {episode + 1} finished after {step} steps")
        print(f"  Total reward: {episode_reward:.2f}")
    
    env.close()


def save_agent(agent: PPOAgent, filepath: str):
    """Save the trained agent."""
    torch.save({
        'actor_state_dict': agent.actor.state_dict(),
        'critic_state_dict': agent.critic.state_dict(),
        'actor_optimizer_state_dict': agent.actor_optimizer.state_dict(),
        'critic_optimizer_state_dict': agent.critic_optimizer.state_dict(),
    }, filepath)
    print(f"Agent saved to {filepath}")


def load_agent(agent: PPOAgent, filepath: str):
    """Load a trained agent."""
    checkpoint = torch.load(filepath, map_location=agent.device)
    agent.actor.load_state_dict(checkpoint['actor_state_dict'])
    agent.critic.load_state_dict(checkpoint['critic_state_dict'])
    agent.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
    agent.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
    print(f"Agent loaded from {filepath}")


if __name__ == "__main__":
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    print("Swimmer-v5 PPO Training")
    print("=" * 30)
    
    # Train the agent
    trained_agent = train_agent(
        env_name="Swimmer-v5",
        total_timesteps=1000000,  # 1M timesteps
        update_interval=2048,     # Update every 2048 timesteps
        eval_interval=50000       # Evaluate every 50K timesteps
    )
    
    # Save the trained agent
    save_agent(trained_agent, "swimmer_ppo_agent.pth")
    
    # Render the agent's performance
    print("\nRendering trained agent performance...")
    render_agent_performance(trained_agent, num_episodes=3)
    
    print("\nTraining and evaluation completed successfully!")
