
# Project Report: Continuous Control with DDPG

---

## 📌 Implementation Description

This project implements the **Deep Deterministic Policy Gradient (DDPG)** algorithm to solve a continuous control problem using Unity ML-Agents' Reacher environment. The agent is trained to move a double-jointed arm to target locations, learning optimal policies in a continuous action space.

The repository contains:

- `ddpg_agent.py` → Implementation of the DDPG Agent, Replay Buffer, and Ornstein-Uhlenbeck noise process.
- `model.py` → Neural network definitions for the Actor and Critic models.
- `Continuous_Control_DDPG.ipynb` → Training notebook that interacts with the environment and trains the agent.

---

## 🧠 Learning Algorithm

The implemented agent is based on the **DDPG algorithm (Lillicrap et al., 2015)**, an **off-policy actor-critic algorithm** for continuous action spaces.

### Key Components:
1. **Actor Network**
   - Maps states → actions (deterministic policy)
   - Architecture: [256 → 128 → action_size]
   - Activation: Leaky ReLU, final layer with tanh
   - Batch normalization applied to input

2. **Critic Network**
   - Maps (state, action) pairs → Q-values
   - Architecture: [256 → 128 → 128 → 1]
   - Activation: Leaky ReLU
   - Batch normalization on state input

3. **Replay Buffer**
   - Stores `(s, a, r, s', done)` experiences
   - Buffer size: 1e6
   - Batch size: 1024

4. **Noise Process**
   - Ornstein-Uhlenbeck noise for exploration
   - Parameters: θ=0.15, σ=0.2

### Hyperparameters
- Discount factor (γ): 0.99  
- Soft update parameter (τ): 1e-3  
- Learning rate (Actor): 1e-4  
- Learning rate (Critic): 3e-4  
- Weight decay: 1e-4 (disabled in current setup)  
- Update frequency: Every 20 timesteps, with 10 updates each time  

---

## 📊 Plot of Rewards

Below is the training curve, showing rewards per episode. The environment is considered solved when the **average score over 100 episodes ≥ +30**.

*(Insert your actual plot here — for now, a placeholder is provided)*

![Rewards Plot](rewards_plot.png)

**Solved in:** ~XXX episodes (replace with your actual number after running training).

---

## 💡 Ideas for Future Work

1. **Prioritized Experience Replay (PER):** Improve sampling efficiency by replaying more informative transitions.  
2. **Parameter Noise:** Instead of action noise, perturb network parameters for exploration.  
3. **Multi-Agent Extensions (MADDPG):** Extend to environments with multiple cooperating/competing agents.  
4. **Distributional Critics:** Predict full return distributions instead of just mean Q-values.  
5. **Experiment with different activation functions:** e.g., Swish or ELU for better stability.  

---

## 📖 References

- Lillicrap et al. (2015), *Continuous Control with Deep Reinforcement Learning*, arXiv:1509.02971  
- Udacity Deep Reinforcement Learning Nanodegree  
- OpenAI Spinning Up: https://spinningup.openai.com  

