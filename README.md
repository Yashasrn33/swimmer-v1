# Swimmer-v5 Reinforcement Learning Agent

This project implements a Proximal Policy Optimization (PPO) agent to master the Swimmer-v5 environment from the Gymnasium library. The goal is to teach a three-segment swimmer to move forward as quickly as possible in a 2D fluid environment by applying torque to its joints.

## Environment Details

- **Environment**: Swimmer-v5 from Gymnasium
- **Observation Space**: 8-dimensional (angles and velocities of swimmer body parts)
- **Action Space**: 2-dimensional continuous torque values in range [-1.0, 1.0]
- **Episode Length**: 1000 timesteps
- **Reward Function**: `total_reward = forward_reward - ctrl_cost`
  - `forward_reward`: Positive reward for forward velocity (weight: 1.0)
  - `ctrl_cost`: Penalty for excessive torque (weight: 1e-4)

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. If you encounter issues with MuJoCo, you may need to install it separately:
```bash
pip install mujoco
```

## Usage

### Training the Agent

To train the PPO agent from scratch:

```bash
python swimmer_ppo_agent.py
```

This will:
- Train the agent for 1,000,000 timesteps
- Save the trained model as `swimmer_ppo_agent.pth`
- Show training progress and periodic evaluations
- Render the final trained agent performance

### Evaluating a Trained Agent

To evaluate a pre-trained agent:

```bash
python evaluate_agent.py
```

This will:
- Load the saved model
- Evaluate performance over 10 episodes
- Optionally render episodes with visualization

## Algorithm Details

### PPO (Proximal Policy Optimization)

The implementation uses PPO, a state-of-the-art policy gradient method that:
- Uses a clipped surrogate objective to prevent large policy updates
- Employs Generalized Advantage Estimation (GAE) for variance reduction
- Includes an entropy bonus to encourage exploration

### Neural Network Architecture

**Actor Network (Policy)**:
- Input: 8-dimensional state
- Hidden layers: 2 × 256 neurons with ReLU activation
- Output: Action mean (tanh-bounded) + learnable log standard deviation

**Critic Network (Value Function)**:
- Input: 8-dimensional state  
- Hidden layers: 2 × 256 neurons with ReLU activation
- Output: State value estimate

### Hyperparameters

- Learning rate: 3e-4
- Clip ratio: 0.2
- Value function coefficient: 0.5
- Entropy coefficient: 0.01
- Discount factor (γ): 0.99
- GAE lambda (λ): 0.95
- Update interval: 2048 timesteps
- PPO epochs per update: 10
- Mini-batch size: 64

## Expected Performance

A well-trained agent should achieve:
- Average episode reward: 100-150+
- Consistent forward swimming motion
- Efficient torque usage (low control cost)

The swimmer should learn to coordinate its three segments to generate forward propulsion while minimizing energy expenditure.

## Files Description

- `swimmer_ppo_agent.py`: Main training script with PPO implementation
- `evaluate_agent.py`: Evaluation script for trained agents
- `requirements.txt`: Python dependencies
- `swimmer_ppo_agent.pth`: Saved model weights (generated after training)

## Troubleshooting

**MuJoCo Installation Issues**: 
- Make sure you have a compatible version of MuJoCo installed
- Try installing with: `pip install mujoco>=2.3.0`

**CUDA Issues**:
- The code automatically detects and uses GPU if available
- CPU training is supported but will be slower

**Performance Issues**:
- Reduce `total_timesteps` for faster training
- Adjust `update_interval` and batch sizes for memory constraints
