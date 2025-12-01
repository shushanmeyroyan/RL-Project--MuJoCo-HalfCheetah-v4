# HalfCheetah-v4 Deep Reinforcement Learning Project
## Complete Documentation for Presentation

---

# Table of Contents

1. [Project Overview](#1-project-overview)
2. [Environment Description](#2-environment-description)
3. [Algorithms Explained](#3-algorithms-explained)
4. [Hyperparameters & Configuration](#4-hyperparameters--configuration)
5. [Project Structure](#5-project-structure)
6. [Training Process](#6-training-process)
7. [Evaluation Methodology](#7-evaluation-methodology)
8. [How to Compare Algorithms](#8-how-to-compare-algorithms)
9. [Expected Results & Interpretation](#9-expected-results--interpretation)
10. [Common Questions & Answers](#10-common-questions--answers)
11. [Troubleshooting & Failure Cases](#11-troubleshooting--failure-cases)
12. [References](#12-references)

---

# 1. Project Overview

## Goal
Train and compare multiple Deep Reinforcement Learning (DRL) algorithms on the MuJoCo HalfCheetah-v4 environment to understand their learning behavior, sample efficiency, and final performance.

## Algorithms Implemented
| Algorithm | Type | Year | Key Innovation |
|-----------|------|------|----------------|
| **PPO** | On-policy | 2017 | Clipped surrogate objective for stable updates |
| **SAC** | Off-policy | 2018 | Maximum entropy RL for exploration |
| **TD3** | Off-policy | 2018 | Twin critics + delayed policy updates |
| **DDPG** | Off-policy | 2015 | Deterministic policy gradient (baseline) |

## Why These Algorithms?
- All are state-of-the-art for **continuous control** tasks
- They represent different approaches: on-policy vs off-policy, stochastic vs deterministic
- Allow meaningful comparison of sample efficiency and stability

---

# 2. Environment Description

## HalfCheetah-v4 (MuJoCo)

### What is it?
A 2D robot simulation of a cheetah-like creature that must learn to run forward as fast as possible.

### State Space (17 dimensions - continuous)
| Index | Description |
|-------|-------------|
| 0 | z-coordinate of torso (height) |
| 1 | angle of torso |
| 2-7 | angles of 6 joints |
| 8 | velocity of x-coordinate (forward speed) |
| 9 | velocity of z-coordinate |
| 10 | angular velocity of torso |
| 11-16 | angular velocities of joints |

### Action Space (6 dimensions - continuous)
- 6 torque values applied to the joints
- Each action is in range [-1, 1]
- Controls: back thigh, back shin, back foot, front thigh, front shin, front foot

### Reward Function
```
reward = forward_velocity - 0.1 * control_cost

where:
- forward_velocity = x_velocity (how fast moving forward)
- control_cost = sum(action²) (penalizes large torques)
```

### Episode Termination
- Episode ends after **1000 timesteps** (no early termination)
- The agent must learn to run for the full episode

### Why HalfCheetah?
1. **Continuous control** - Both state and action spaces are continuous
2. **Challenging** - Requires learning coordinated leg movements
3. **Standard benchmark** - Widely used in RL research for comparison
4. **Observable learning** - You can visually see if the agent learned to run

---

# 3. Algorithms Explained

## 3.1 PPO (Proximal Policy Optimization)

### Type: On-Policy, Actor-Critic

### How It Works:
1. **Collect trajectories** using current policy
2. **Compute advantages** (how much better an action was than expected)
3. **Update policy** with clipped objective to prevent too large updates
4. **Discard data** and repeat (on-policy = uses only fresh data)

### Key Innovation - Clipped Objective:
```
L(θ) = min(r(θ) * A, clip(r(θ), 1-ε, 1+ε) * A)

where:
- r(θ) = π_new(a|s) / π_old(a|s)  (probability ratio)
- A = advantage estimate
- ε = clip range (typically 0.2)
```

### Why Clipping?
- Prevents the policy from changing too much in one update
- Makes training more stable
- Avoids catastrophic performance collapse

### Pros:
- Very stable training
- Simple to implement and tune
- Works well across many tasks

### Cons:
- Sample inefficient (discards data after each update)
- Slower learning compared to off-policy methods

---

## 3.2 SAC (Soft Actor-Critic)

### Type: Off-Policy, Actor-Critic, Maximum Entropy

### How It Works:
1. **Store experiences** in replay buffer
2. **Sample mini-batches** for training (can reuse old data)
3. **Maximize reward AND entropy** (encourages exploration)
4. **Automatic temperature tuning** adjusts exploration-exploitation balance

### Key Innovation - Maximum Entropy Objective:
```
J(π) = Σ E[r(s,a) + α * H(π(·|s))]

where:
- H(π(·|s)) = entropy of policy (randomness)
- α = temperature parameter (auto-tuned)
```

### Why Entropy Bonus?
- Encourages exploration throughout training
- Prevents premature convergence to suboptimal policies
- Leads to more robust policies

### Architecture:
- **Actor**: Outputs mean and std of Gaussian distribution
- **Two Critics (Q1, Q2)**: Takes minimum to reduce overestimation
- **Target networks**: Slowly updated copies for stability

### Pros:
- Very sample efficient
- Excellent final performance
- Automatic exploration tuning

### Cons:
- More complex to implement
- More hyperparameters
- Can be sensitive to reward scaling

---

## 3.3 TD3 (Twin Delayed Deep Deterministic Policy Gradient)

### Type: Off-Policy, Actor-Critic, Deterministic

### How It Works:
1. **Store experiences** in replay buffer
2. **Train two critics** simultaneously
3. **Use minimum Q-value** to avoid overestimation
4. **Delay policy updates** (update actor less frequently)
5. **Add noise to target actions** for smoothing

### Three Key Innovations:

#### 1. Twin Critics (Clipped Double Q-learning)
```
y = r + γ * min(Q1_target(s', a'), Q2_target(s', a'))
```
- Uses TWO critic networks
- Takes minimum value to reduce overestimation bias

#### 2. Delayed Policy Updates
- Update policy every 2 critic updates
- Gives critics time to converge before policy changes
- Prevents policy exploiting critic errors

#### 3. Target Policy Smoothing
```
a' = π_target(s') + clip(ε, -c, c)   where ε ~ N(0, σ)
```
- Add noise to target actions
- Prevents policy from exploiting Q-function peaks
- Regularizes the value estimate

### Pros:
- More stable than DDPG
- Good sample efficiency
- Strong performance on continuous control

### Cons:
- Deterministic policy (may explore less)
- Still sensitive to hyperparameters

---

## 3.4 DDPG (Deep Deterministic Policy Gradient)

### Type: Off-Policy, Actor-Critic, Deterministic

### How It Works:
1. **Actor network**: Outputs deterministic action a = μ(s)
2. **Critic network**: Estimates Q(s, a)
3. **Replay buffer**: Stores and samples experiences
4. **Target networks**: Soft updates for stability

### Key Equations:
```
Actor update:  ∇J ≈ E[∇_a Q(s,a)|_{a=μ(s)} * ∇_θ μ(s)]
Critic update: minimize (Q(s,a) - (r + γ*Q_target(s', μ_target(s'))))²
```

### Exploration:
- Add noise to actions during training: a = μ(s) + noise
- Typically use Ornstein-Uhlenbeck noise or Gaussian noise

### Pros:
- Simpler than SAC/TD3
- Good baseline algorithm
- Works for continuous actions

### Cons:
- Can be unstable (Q-value overestimation)
- Sensitive to hyperparameters
- Often outperformed by TD3/SAC

---

# 4. Hyperparameters & Configuration

## 4.1 PPO Hyperparameters

| Parameter | Value | Explanation |
|-----------|-------|-------------|
| `learning_rate` | 3e-4 | Step size for gradient descent |
| `n_steps` | 2048 | Steps per environment before update |
| `batch_size` | 64 | Mini-batch size for updates |
| `n_epochs` | 10 | Passes through collected data |
| `gamma` | 0.99 | Discount factor for future rewards |
| `gae_lambda` | 0.95 | GAE parameter for advantage estimation |
| `clip_range` | 0.2 | PPO clipping parameter |
| `ent_coef` | 0.0 | Entropy bonus coefficient |
| `vf_coef` | 0.5 | Value function loss coefficient |
| `max_grad_norm` | 0.5 | Gradient clipping |

### Why These Values?
- `learning_rate=3e-4`: Standard for Adam optimizer, not too fast/slow
- `n_steps=2048`: Enough data per update for stable gradients
- `clip_range=0.2`: Limits policy change, prevents instability
- `gamma=0.99`: Values future rewards highly (important for locomotion)

---

## 4.2 SAC Hyperparameters

| Parameter | Value | Explanation |
|-----------|-------|-------------|
| `learning_rate` | 3e-4 | Learning rate for all networks |
| `buffer_size` | 1,000,000 | Replay buffer capacity |
| `learning_starts` | 10,000 | Random actions before training |
| `batch_size` | 256 | Mini-batch size |
| `tau` | 0.005 | Target network soft update rate |
| `gamma` | 0.99 | Discount factor |
| `ent_coef` | "auto" | Automatic entropy tuning |
| `target_update_interval` | 1 | Update target every N steps |

### Why These Values?
- `buffer_size=1M`: Large buffer for diverse experiences
- `learning_starts=10k`: Fill buffer with random data first
- `tau=0.005`: Slow target updates for stability
- `ent_coef="auto"`: Let algorithm find optimal exploration

---

## 4.3 TD3 Hyperparameters

| Parameter | Value | Explanation |
|-----------|-------|-------------|
| `learning_rate` | 3e-4 | Learning rate |
| `buffer_size` | 1,000,000 | Replay buffer size |
| `learning_starts` | 10,000 | Initial random steps |
| `batch_size` | 256 | Mini-batch size |
| `tau` | 0.005 | Soft update coefficient |
| `gamma` | 0.99 | Discount factor |
| `policy_delay` | 2 | Update policy every N critic updates |
| `target_policy_noise` | 0.2 | Noise added to target actions |
| `target_noise_clip` | 0.5 | Clip for target noise |

### Why These Values?
- `policy_delay=2`: Key TD3 innovation, stabilizes training
- `target_policy_noise=0.2`: Smooths Q-function, prevents exploitation

---

## 4.4 DDPG Hyperparameters

| Parameter | Value | Explanation |
|-----------|-------|-------------|
| `learning_rate` | 1e-3 | Slightly higher for DDPG |
| `buffer_size` | 1,000,000 | Replay buffer size |
| `learning_starts` | 10,000 | Initial random exploration |
| `batch_size` | 256 | Mini-batch size |
| `tau` | 0.005 | Soft update rate |
| `gamma` | 0.99 | Discount factor |

---

## 4.5 Seeds Used

| Seed | Purpose |
|------|---------|
| **42** | Primary seed, standard in ML |
| **123** | Second run for variance estimation |
| **456** | Third run for statistical significance |

### Why Multiple Seeds?
- RL training has high variance
- Results from single seed may be lucky/unlucky
- Multiple seeds give confidence intervals
- Standard practice: 3-5 seeds for reliable comparison

---

# 5. Project Structure

```
RL-Project--MuJoCo-HalfCheetah-v4/
│
├── code/                          # All source code
│   ├── config.py                  # Hyperparameters & settings
│   ├── utils.py                   # Utility functions, callbacks, plotting
│   ├── train.py                   # Main training script
│   ├── evaluate.py                # Greedy policy evaluation
│   ├── compare_algorithms.py      # Generate comparison plots
│   ├── visualize.py               # Beautiful agent visualization
│   └── run_experiments.py         # Run full pipeline
│
├── models/                        # Saved trained models
│   ├── PPO_seed42/
│   │   ├── best_model.zip         # Best performing checkpoint
│   │   ├── final_model.zip        # Model at end of training
│   │   └── checkpoint_*.zip       # Intermediate checkpoints
│   ├── SAC_seed42/
│   ├── TD3_seed42/
│   └── DDPG_seed42/
│
├── logs/                          # Training logs
│   ├── PPO_seed42/
│   │   ├── config.json            # Training configuration
│   │   ├── training_log.json      # Episode rewards over time
│   │   ├── monitor.csv            # Detailed episode data
│   │   └── evaluations.npz        # Evaluation results
│   └── tensorboard/               # TensorBoard event files
│
├── plots/                         # Generated figures
│   ├── learning_curves_comparison.png
│   ├── final_performance.png
│   ├── sample_efficiency.png
│   └── results_table.csv
│
├── requirements.txt               # Python dependencies
├── README.md                      # Quick start guide
└── PROJECT_DOCUMENTATION.md       # This file
```

---

# 6. Training Process

## 6.1 How Training Works

### Step-by-Step:

1. **Initialize** environment and neural networks
2. **Collect experience** by interacting with environment
3. **Store in buffer** (off-policy) or use directly (on-policy)
4. **Compute losses** and update networks
5. **Evaluate periodically** without exploration noise
6. **Save checkpoints** of best and final models
7. **Log metrics** for analysis

### Training Loop (Simplified):
```python
for timestep in range(total_timesteps):
    # 1. Get action from policy
    action = policy(observation)
    
    # 2. Execute in environment
    next_obs, reward, done = env.step(action)
    
    # 3. Store experience
    buffer.add(obs, action, reward, next_obs, done)
    
    # 4. Update networks (if enough data)
    if ready_to_update:
        loss = compute_loss(buffer.sample())
        optimizer.step(loss)
    
    # 5. Periodic evaluation
    if timestep % eval_freq == 0:
        evaluate_without_noise()
```

## 6.2 What Happens During Training

### Early Training (0-100k steps):
- Agent takes mostly random actions
- Begins to learn basic movements
- Reward is low or negative
- May fall over frequently

### Mid Training (100k-500k steps):
- Agent develops basic locomotion
- Learns to maintain balance
- Reward starts increasing
- Gait becomes recognizable

### Late Training (500k-1M steps):
- Agent refines running technique
- Maximizes forward velocity
- Reward plateaus at high value
- Smooth, efficient movements

---

# 7. Evaluation Methodology

## 7.1 Greedy Policy Testing

### What is Greedy Policy?
- **During training**: Actions include exploration noise
- **During evaluation**: Pure policy output, NO noise
- This tests what the agent actually learned

### For Each Algorithm:
| Policy Type | Training | Evaluation |
|-------------|----------|------------|
| PPO | Stochastic (samples from distribution) | Mean of distribution |
| SAC | Stochastic | Mean of distribution |
| TD3 | Deterministic + noise | Pure deterministic |
| DDPG | Deterministic + noise | Pure deterministic |

### Evaluation Protocol:
1. Load trained model
2. Run 10-20 episodes with deterministic actions
3. Record: mean reward, std, min, max
4. No exploration = true policy performance

## 7.2 Metrics Collected

| Metric | Description | Why Important |
|--------|-------------|---------------|
| **Mean Episode Reward** | Average total reward per episode | Primary performance measure |
| **Std Episode Reward** | Variance in rewards | Shows consistency |
| **Mean Episode Length** | Average steps per episode | Should be 1000 (full episode) |
| **Sample Efficiency** | Steps to reach target reward | How fast algorithm learns |
| **Learning Stability** | Variance during training | How smooth the learning is |

---

# 8. How to Compare Algorithms

## 8.1 Comparison Criteria

### 1. Final Performance (Most Important)
- **What**: Mean reward after training
- **Better**: Higher reward = better running
- **Expected ranking**: SAC ≈ TD3 > PPO > DDPG

### 2. Sample Efficiency
- **What**: How many timesteps to reach good performance
- **Better**: Fewer steps = more efficient
- **Expected ranking**: SAC ≈ TD3 > DDPG > PPO

### 3. Learning Stability
- **What**: Variance/smoothness of learning curve
- **Better**: Smoother = more stable
- **Expected ranking**: PPO > TD3 > SAC > DDPG

### 4. Reproducibility
- **What**: Consistency across different seeds
- **Better**: Similar results = more reliable
- **Expected ranking**: PPO > SAC ≈ TD3 > DDPG

## 8.2 Interpretation Guide

### Learning Curves Analysis:
```
Good learning curve:
- Starts low, consistently increases
- Plateaus at high reward
- Low variance (thin band)

Bad learning curve:
- Erratic jumps up and down
- No clear improvement trend
- High variance (wide band)
```

### What Each Plot Shows:

| Plot | What to Look For |
|------|------------------|
| Learning Curves | Upward trend, convergence speed, stability |
| Final Performance | Bar height (mean) and error bars (std) |
| Sample Efficiency | Lower bars = faster learning |
| Episode Rewards | Consistency within and across episodes |

## 8.3 Which Algorithm is Best?

### For HalfCheetah (typical results):

| Criterion | Winner | Why |
|-----------|--------|-----|
| Highest Final Reward | **SAC** | Entropy bonus enables better exploration |
| Fastest Learning | **SAC/TD3** | Off-policy = reuse data efficiently |
| Most Stable | **PPO** | Clipped objective prevents large changes |
| Simplest | **DDPG** | Fewest hyperparameters |

### Overall Recommendation:
**SAC** is typically best for HalfCheetah because:
1. Achieves highest rewards (8000-12000)
2. Sample efficient (reaches good performance faster)
3. Automatic entropy tuning handles exploration
4. Robust to hyperparameter choices

---

# 9. Expected Results & Interpretation

## 9.1 Typical Reward Ranges

| Algorithm | Poor (<100k) | Medium (100k-500k) | Good (>500k) |
|-----------|--------------|-------------------|--------------|
| PPO | -500 to 500 | 500 to 2000 | 3000 to 6000 |
| SAC | -200 to 1000 | 2000 to 5000 | 8000 to 12000 |
| TD3 | -300 to 800 | 1500 to 4000 | 7000 to 10000 |
| DDPG | -500 to 500 | 500 to 2000 | 3000 to 5000 |

## 9.2 What the Agent Learns

### Successful Agent Behavior:
1. **Balanced stance**: Keeps torso level
2. **Coordinated legs**: Front and back legs work together
3. **Efficient gait**: Smooth, rhythmic running motion
4. **Forward velocity**: Maximizes speed in x-direction
5. **Energy efficient**: Uses minimal torque

### Signs of Poor Learning:
1. **Falling over**: Can't maintain balance
2. **Spinning**: Rotating instead of moving forward
3. **Jerky movements**: Uncoordinated, inefficient
4. **Backwards movement**: Negative velocity

## 9.3 Interpreting Reward Components

```
Total Reward ≈ Forward Velocity - 0.1 × Control Cost

Example:
- Running at 10 m/s with actions averaging 0.5
- Reward ≈ 10 - 0.1 × (6 × 0.5²) = 10 - 0.15 = 9.85 per step
- Episode reward ≈ 9.85 × 1000 = 9850
```

---

# 10. Common Questions & Answers

## Q1: Why does the cheetah only run in one direction?
**A**: The reward function rewards forward velocity (positive x direction). The agent learns to maximize this, so it always runs forward. This is correct behavior!

## Q2: Why does the agent make repetitive movements?
**A**: The agent learned an efficient **gait** (running pattern). Like a real animal, it repeats the same leg movements because that's the optimal way to run. Different algorithms may learn slightly different gaits.

## Q3: Why is PPO's reward lower than SAC?
**A**: PPO is **on-policy** - it discards experience after each update. SAC is **off-policy** - it reuses all past experience. This makes SAC more sample efficient and often achieves higher final performance.

## Q4: What is the replay buffer and why is it important?
**A**: The replay buffer stores past experiences (s, a, r, s'). Off-policy algorithms (SAC, TD3, DDPG) sample from this buffer to learn, allowing them to reuse data multiple times. This dramatically improves sample efficiency.

## Q5: Why use multiple seeds?
**A**: RL training has high variance due to:
- Random weight initialization
- Stochastic environment interactions
- Random sampling from replay buffer

Multiple seeds give statistically meaningful results.

## Q6: What is the difference between actor and critic?
**A**: 
- **Actor**: The policy network that decides actions
- **Critic**: Estimates how good a state or action is (Q-value or V-value)

Both are neural networks that are trained together.

## Q7: Why does training take so long?
**A**: The agent needs millions of interactions to:
1. Explore the state-action space
2. Learn which actions lead to rewards
3. Refine the policy to maximize long-term reward

HalfCheetah typically needs 500k-1M steps for good performance.

## Q8: How do we know training is working?
**A**: Look for:
1. Increasing average reward over time
2. Decreasing loss values
3. Agent learning to balance and move forward
4. Learning curve trending upward

## Q9: What hyperparameters are most important?
**A**: Key hyperparameters:
1. **Learning rate**: Too high = unstable, too low = slow
2. **Batch size**: Affects gradient estimate quality
3. **Gamma (discount)**: How much to value future rewards
4. **Buffer size**: How much experience to store (off-policy)

## Q10: How is this different from supervised learning?
**A**: 
| Aspect | Supervised Learning | Reinforcement Learning |
|--------|--------------------|-----------------------|
| Data | Fixed dataset | Generated by interaction |
| Labels | Provided | Discovered through rewards |
| Objective | Minimize prediction error | Maximize cumulative reward |
| Feedback | Immediate | Delayed (credit assignment) |

---

# 11. Troubleshooting & Failure Cases

## 11.1 Common Failures

### Failure: Agent Falls Over
- **Cause**: Early training, hasn't learned balance
- **Solution**: Train longer, agent will learn

### Failure: No Learning Progress
- **Cause**: Learning rate too high/low, hyperparameters wrong
- **Solution**: Try different learning rates, check rewards are being logged

### Failure: Performance Collapse
- **Cause**: Policy became unstable (especially DDPG)
- **Solution**: Use TD3 instead, or reduce learning rate

### Failure: Very Slow Training
- **Cause**: CPU training, inefficient code
- **Solution**: Use GPU if available, reduce logging frequency

## 11.2 Debugging Tips

1. **Check learning curves**: Should trend upward
2. **Watch agent behavior**: Should improve over time
3. **Monitor losses**: Should decrease (mostly)
4. **Check rewards**: Individual step rewards should be reasonable

---

# 12. References

## Papers

1. **PPO**: Schulman et al., "Proximal Policy Optimization Algorithms", 2017
   - https://arxiv.org/abs/1707.06347

2. **SAC**: Haarnoja et al., "Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL", 2018
   - https://arxiv.org/abs/1801.01290

3. **TD3**: Fujimoto et al., "Addressing Function Approximation Error in Actor-Critic Methods", 2018
   - https://arxiv.org/abs/1802.09477

4. **DDPG**: Lillicrap et al., "Continuous Control with Deep Reinforcement Learning", 2015
   - https://arxiv.org/abs/1509.02971

## Libraries Used

- **Stable-Baselines3**: RL algorithm implementations
  - https://stable-baselines3.readthedocs.io/

- **Gymnasium**: Environment interface
  - https://gymnasium.farama.org/

- **MuJoCo**: Physics simulation
  - https://mujoco.org/

---

# Quick Reference Card

## Commands to Run

```bash
# Train single algorithm
python train.py --algorithm SAC --seed 42 --timesteps 1000000

# Train all algorithms
python train.py --all --seeds 42 123 456

# Evaluate trained models
python evaluate.py --evaluate-all --episodes 20

# Generate comparison plots
python compare_algorithms.py --generate-all

# Visualize trained agent
python visualize.py --model ../models/SAC_seed42/best_model.zip
```

## Key Takeaways

1. **SAC** usually achieves highest performance on HalfCheetah
2. **PPO** is most stable but less sample efficient
3. **TD3** improves on DDPG with twin critics and delayed updates
4. **DDPG** is simplest but often unstable
5. Use **multiple seeds** for reliable comparison
6. **Greedy evaluation** shows true policy performance
7. Training needs **500k-1M steps** for good results

---

*Document prepared for RL Course Project - HalfCheetah-v4*


