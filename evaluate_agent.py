"""
Evaluation script for the trained Swimmer-v5 PPO agent.

This script loads a pre-trained agent and evaluates its performance
in the Swimmer-v5 environment with optional rendering.
"""

import numpy as np
import torch
import gymnasium as gym
from swimmer_ppo_agent import PPOAgent, load_agent, evaluate_agent, render_agent_performance


def main():
    """Main evaluation function."""
    # Environment setup
    env_name = "Swimmer-v5"
    env = gym.make(env_name)
    
    print(f"Evaluating agent on {env_name}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    # Initialize agent
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    agent = PPOAgent(state_dim, action_dim)
    
    # Load trained agent
    model_path = "swimmer_ppo_agent.pth"
    try:
        load_agent(agent, model_path)
        print(f"Successfully loaded agent from {model_path}")
    except FileNotFoundError:
        print(f"Error: Model file {model_path} not found!")
        print("Please train the agent first by running: python swimmer_ppo_agent.py")
        return
    
    # Evaluate agent performance
    print("\nEvaluating agent performance...")
    avg_reward = evaluate_agent(agent, env, num_episodes=10)
    print(f"Average reward over 10 episodes: {avg_reward:.2f}")
    
    # Ask user if they want to see rendered episodes
    response = input("\nWould you like to see rendered episodes? (y/n): ").lower().strip()
    if response in ['y', 'yes']:
        render_agent_performance(agent, env_name, num_episodes=3)
    
    env.close()
    print("Evaluation completed!")


if __name__ == "__main__":
    main()
