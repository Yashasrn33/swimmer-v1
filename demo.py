"""
Quick demonstration of the Swimmer-v5 environment setup and agent capabilities.

This script demonstrates the environment setup and shows the untrained agent's
behavior before training.
"""

import numpy as np
import gymnasium as gym
from swimmer_ppo_agent import PPOAgent


def demo_environment():
    """Demonstrate the Swimmer-v5 environment setup and specifications."""
    print("Swimmer-v5 Environment Demonstration")
    print("=" * 40)
    
    # Create environment
    env = gym.make("Swimmer-v5")
    
    # Display environment information
    print(f"Environment: Swimmer-v5")
    print(f"Observation space: {env.observation_space}")
    print(f"  - Shape: {env.observation_space.shape}")
    print(f"  - Description: Angles and velocities of swimmer body parts")
    
    print(f"\nAction space: {env.action_space}")
    print(f"  - Shape: {env.action_space.shape}")
    print(f"  - Range: [{env.action_space.low[0]:.1f}, {env.action_space.high[0]:.1f}]")
    print(f"  - Description: Continuous torque values for 2 rotor joints")
    
    print(f"\nMax episode steps: {env.spec.max_episode_steps}")
    
    # Demonstrate reward structure
    print(f"\nReward Structure:")
    print(f"  - total_reward = forward_reward - ctrl_cost")
    print(f"  - forward_reward: displacement_x / dt * forward_reward_weight (1.0)")
    print(f"  - ctrl_cost: sum(action²) * ctrl_cost_weight (1e-4)")
    
    # Reset environment and show initial observation
    initial_state, info = env.reset(seed=42)
    print(f"\nInitial observation: {initial_state}")
    print(f"Observation breakdown:")
    print(f"  - Elements 0-1: Joint angles")
    print(f"  - Elements 2-7: Joint velocities and angular velocities")
    
    env.close()
    print("\nEnvironment demonstration completed!\n")


def demo_untrained_agent():
    """Demonstrate an untrained agent's behavior."""
    print("Untrained Agent Demonstration")
    print("=" * 30)
    
    # Create environment and agent
    env = gym.make("Swimmer-v5")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    agent = PPOAgent(state_dim, action_dim)
    
    print("Running 1 episode with untrained agent...")
    
    state, _ = env.reset(seed=42)
    episode_reward = 0
    step = 0
    done = False
    
    while not done and step < 50:  # Limit to 50 steps for demo
        action, _, _ = agent.get_action(state, training=False)
        next_state, reward, terminated, truncated, _ = env.step(action)
        
        episode_reward += reward
        step += 1
        done = terminated or truncated
        state = next_state
        
        if step % 10 == 0:
            print(f"  Step {step}: Action = {action}, Reward = {reward:.4f}, Total = {episode_reward:.4f}")
    
    print(f"\nUntrained agent completed {step} steps")
    print(f"Total reward: {episode_reward:.4f}")
    print("Note: Trained agent should achieve much higher rewards (100+)")
    
    env.close()
    print("\nUntrained agent demonstration completed!")


if __name__ == "__main__":
    try:
        demo_environment()
        demo_untrained_agent()
        
        print("\n" + "="*60)
        print("Demo completed successfully!")
        print("To train the agent, run: python swimmer_ppo_agent.py")
        print("To evaluate a trained agent, run: python evaluate_agent.py")
        print("="*60)
        
    except ImportError as e:
        print(f"ImportError: {e}")
        print("Please install the required dependencies:")
        print("pip install -r requirements.txt")
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure all dependencies are installed correctly.")
