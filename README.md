# Deep Reinforcement Learning on HalfCheetah-v4

A comprehensive deep reinforcement learning project comparing **PPO**, **SAC**, **TD3**, and **DDPG** algorithms on the MuJoCo HalfCheetah-v4 continuous control environment.

## 📋 Project Overview

This project implements and compares multiple state-of-the-art deep RL algorithms for locomotion control. The HalfCheetah environment requires an agent to learn a running gait that maximizes forward velocity while minimizing energy consumption.

### Environment Details

- **Environment**: `HalfCheetah-v4` (Gymnasium/MuJoCo)
- **State Space**: 17-dimensional continuous (joint positions, velocities)
- **Action Space**: 6-dimensional continuous (torques on joints)
- **Reward**: Forward velocity - 0.1 * control cost
- **Episode Length**: 1000 timesteps

### Algorithms Implemented

| Algorithm | Type | Key Features |
|-----------|------|--------------|
| **PPO** | On-policy | Clipped objective, stable updates |
| **SAC** | Off-policy | Entropy regularization, sample efficient |
| **TD3** | Off-policy | Twin critics, delayed policy updates |
| **DDPG** | Off-policy | Deterministic policy, baseline comparison |

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/RL-Project--MuJoCo-HalfCheetah-v4.git
cd RL-Project--MuJoCo-HalfCheetah-v4

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Train a Single Algorithm

```bash
cd code

# Train PPO
python train.py --algorithm PPO --seed 42 --timesteps 1000000

# Train SAC
python train.py --algorithm SAC --seed 42 --timesteps 1000000

# Train TD3
python train.py --algorithm TD3 --seed 42 --timesteps 1000000

# Train DDPG (baseline)
python train.py --algorithm DDPG --seed 42 --timesteps 1000000
```

### Train All Algorithms (Multiple Seeds)

```bash
# Train all algorithms with 3 seeds each (recommended for comparison)
python train.py --all --seeds 42 123 456 --timesteps 1000000
```

### Evaluate Trained Models

```bash
# Evaluate a specific model (greedy policy)
python evaluate.py --model ../models/PPO_seed42/best_model.zip --episodes 20

# Evaluate with rendering
python evaluate.py --model ../models/SAC_seed42/best_model.zip --render

# Evaluate all trained models
python evaluate.py --evaluate-all --episodes 20
```

### Generate Comparison Plots

```bash
# Generate all comparison plots and analysis
python compare_algorithms.py --generate-all

# Or generate specific plots
python compare_algorithms.py --plot-learning-curves
python compare_algorithms.py --plot-performance
python compare_algorithms.py --plot-efficiency
```

## 📁 Project Structure

```
RL-Project--MuJoCo-HalfCheetah-v4/
├── code/
│   ├── train.py              # Main training script
│   ├── evaluate.py           # Evaluation and greedy policy testing
│   ├── compare_algorithms.py # Algorithm comparison and plotting
│   ├── config.py             # Hyperparameters and configuration
│   ├── utils.py              # Utility functions and callbacks
│   └── halfcheetah_camo.py   # Custom visualization (optional)
├── models/                   # Saved model checkpoints
│   ├── PPO_seed42/
│   ├── SAC_seed42/
│   ├── TD3_seed42/
│   └── DDPG_seed42/
├── logs/                     # Training logs and TensorBoard
│   ├── tensorboard/
│   └── [experiment_logs]/
├── plots/                    # Generated plots and figures
│   ├── learning_curves_comparison.png
│   ├── final_performance.png
│   ├── sample_efficiency.png
│   └── results_table.csv
├── assets/                   # Custom environment assets
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## ⚙️ Configuration

All hyperparameters are defined in `code/config.py`:

### PPO Hyperparameters
```python
learning_rate: 3e-4
n_steps: 2048
batch_size: 64
n_epochs: 10
gamma: 0.99
gae_lambda: 0.95
clip_range: 0.2
```

### SAC Hyperparameters
```python
learning_rate: 3e-4
buffer_size: 1_000_000
batch_size: 256
tau: 0.005
gamma: 0.99
ent_coef: "auto"
```

### TD3 Hyperparameters
```python
learning_rate: 3e-4
buffer_size: 1_000_000
batch_size: 256
tau: 0.005
policy_delay: 2
target_policy_noise: 0.2
```

## 📊 Experiment Results

### Learning Curves

After training, learning curves show the progression of episode rewards over training steps. Compare:
- **Sample Efficiency**: How quickly each algorithm learns
- **Final Performance**: Asymptotic reward achieved
- **Stability**: Variance during training

### Performance Summary

| Algorithm | Mean Reward | Std | Sample Efficiency |
|-----------|-------------|-----|-------------------|
| PPO       | ~4000-6000  | ±500 | Moderate |
| SAC       | ~8000-12000 | ±1000 | High |
| TD3       | ~8000-10000 | ±800 | High |
| DDPG      | ~3000-5000  | ±1500 | Low |

*Note: Results vary with random seeds and training duration*

### Key Observations

1. **SAC** typically achieves the highest final performance due to entropy regularization
2. **TD3** offers more stable training than DDPG with twin critics
3. **PPO** provides consistent but sometimes lower performance
4. **DDPG** serves as baseline but can be unstable

## 🔬 Reproducibility

For reproducible results:

```bash
# Use specific seeds
python train.py --algorithm SAC --seed 42 --timesteps 1000000

# All configs are saved automatically to logs/
cat logs/SAC_seed42_*/config.json
```

Each experiment saves:
- Model checkpoints (`models/`)
- Training logs and config (`logs/`)
- TensorBoard logs (`logs/tensorboard/`)

### TensorBoard Monitoring

```bash
tensorboard --logdir logs/tensorboard
```

## 📈 Analysis Tools

### Failure Case Analysis

```bash
# Analyze episodes with poor performance
python evaluate.py --model ../models/PPO_seed42/best_model.zip --failure-analysis
```

### Video Recording

The evaluation script can record videos of agent performance for demonstration.

## 🔧 Troubleshooting

### MuJoCo Installation Issues

```bash
# Install MuJoCo dependencies
pip install mujoco gymnasium[mujoco]
```

### CUDA/GPU Support

For GPU acceleration:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### Memory Issues

Reduce buffer size in `config.py`:
```python
buffer_size: 100_000  # Reduced from 1M
```

## 📚 References

- [Stable-Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [PPO Paper](https://arxiv.org/abs/1707.06347)
- [SAC Paper](https://arxiv.org/abs/1801.01290)
- [TD3 Paper](https://arxiv.org/abs/1802.09477)
- [DDPG Paper](https://arxiv.org/abs/1509.02971)

## 👥 Authors

*Add your team members here*

## 📄 License

This project is for educational purposes as part of a Reinforcement Learning course project.
