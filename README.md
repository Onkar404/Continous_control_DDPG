
# Continuous Control with DDPG

This repository implements a Deep Deterministic Policy Gradient (DDPG) agent for solving continuous control tasks, such as the Reacher environment from Unity ML-Agents or OpenAI Gym.

---

## 📌 Project Overview

The goal of this project is to train an agent to perform continuous control tasks where the action space is continuous (not discrete). Unlike DQN, which only works in discrete environments, DDPG extends reinforcement learning to continuous domains by combining ideas from **Deterministic Policy Gradient** and **Actor-Critic** methods.

---

## 🧠 Algorithm: DDPG (Deep Deterministic Policy Gradient)

DDPG is an **off-policy actor-critic algorithm** where:

- **Actor** learns a deterministic policy mapping states → actions.
- **Critic** learns to approximate the Q-function (state, action → value).
- A **Replay Buffer** stores experience tuples for stability and sample efficiency.
- **Target Networks** are used to stabilize learning (slow updates).
- **Ornstein-Uhlenbeck Noise** is added to actions for better exploration.

---

## 📂 Repository Structure

```
├── Continuous_Control_DDPG.ipynb   # Jupyter Notebook for training & evaluation
├── ddpg_agent.py                   # DDPG Agent implementation
├── model.py                        # Actor & Critic neural network models
└── README.md                       # Project documentation
```

---

## ⚙️ Technical Details

### **1. Neural Network Models (`model.py`)**

- **Actor Network**
  - Input: `state_size`
  - Hidden layers: `[256, 128]`
  - Activation: Leaky ReLU (slope=0.01)
  - Output: `action_size` with **tanh** activation (to bound actions between [-1,1])
  - Batch Normalization applied to input states
  - Weight Initialization: He (Kaiming) initialization

- **Critic Network**
  - Input: `state_size + action_size`
  - Hidden layers: `[256, 128, 128]`
  - Activation: Leaky ReLU (slope=0.01)
  - Output: Scalar Q-value
  - Batch Normalization applied to state input
  - Weight Initialization: He (Kaiming) initialization

---

### **2. Agent (`ddpg_agent.py`)**

- **Replay Buffer**
  - Stores experience tuples `(s, a, r, s', done)`
  - Size: 1e6
  - Batch Size: 1024
  - Samples randomly for training

- **Noise Process**
  - Ornstein-Uhlenbeck (OU) noise for temporally correlated exploration
  - Parameters: θ=0.15, σ=0.2

- **Hyperparameters**
  - Discount Factor (γ): `0.99`
  - Soft Update (τ): `1e-3`
  - Learning Rate (Actor): `1e-4`
  - Learning Rate (Critic): `3e-4`
  - Weight Decay: `1e-4` (disabled by default)

- **Learning Procedure**
  - Every 20 timesteps, sample 10 minibatches from replay buffer
  - Update Critic using MSE loss between predicted Q-values and target Q-values
  - Update Actor by maximizing expected Q-values (policy gradient)
  - Soft update target networks after each step

---

### **3. Training Workflow (`Continuous_Control_DDPG.ipynb`)**

1. Initialize environment (e.g., Unity Reacher)
2. Create `Agent(state_size, action_size)`
3. For each episode:
   - Reset environment & noise
   - Collect experiences (s, a, r, s', done)
   - Store in replay buffer
   - Perform learning updates
4. Track rewards until environment is solved

---

## 🚀 How to Run

### **Requirements**
- Python 3.8+
- PyTorch
- NumPy
- Unity ML-Agents / OpenAI Gym (depending on environment)

### **Steps**
1. Clone this repository
   ```bash
   git clone https://github.com/Onkar404/Continous_control_DDPG
   cd Continous_control_DDPG
   ```

2. Install dependencies
   ```bash
   pip install torch numpy mlagents gym
   ```

3. Run the notebook
   ```bash
   jupyter notebook Continuous_Control_DDPG.ipynb
   ```

---

## 📈 Results

- The agent learns to control the environment using continuous actions.
- Expected to solve the Unity Reacher environment (average score ≥ 30 over 100 episodes).

---

## 📖 References

- Lillicrap et al. (2015), *Continuous Control with Deep Reinforcement Learning* [arXiv:1509.02971](https://arxiv.org/abs/1509.02971)
- OpenAI Spinning Up: [https://spinningup.openai.com](https://spinningup.openai.com)
- Udacity Deep Reinforcement Learning Nanodegree
