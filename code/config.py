"""
Configuration file for HalfCheetah-v4 Deep RL experiments.
Contains hyperparameters for PPO, SAC, TD3, and DDPG algorithms.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Any, List

# Base paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")

# Environment settings
ENV_ID = "HalfCheetah-v4"
EVAL_ENV_ID = "HalfCheetah-v4"

# Training settings
TOTAL_TIMESTEPS = 1_000_000  # 1M timesteps for training
EVAL_FREQ = 10_000  # Evaluate every 10k steps
N_EVAL_EPISODES = 10  # Number of episodes for evaluation
CHECKPOINT_FREQ = 50_000  # Save model every 50k steps

# Seeds for reproducibility
SEEDS = [42, 123, 456]  # Multiple seeds for statistical significance

@dataclass
class PPOConfig:
    """PPO (Proximal Policy Optimization) hyperparameters."""
    algorithm: str = "PPO"
    policy: str = "MlpPolicy"
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    clip_range_vf: float = None
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "n_steps": self.n_steps,
            "batch_size": self.batch_size,
            "n_epochs": self.n_epochs,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_range": self.clip_range,
            "clip_range_vf": self.clip_range_vf,
            "ent_coef": self.ent_coef,
            "vf_coef": self.vf_coef,
            "max_grad_norm": self.max_grad_norm,
        }

@dataclass
class SACConfig:
    """SAC (Soft Actor-Critic) hyperparameters."""
    algorithm: str = "SAC"
    policy: str = "MlpPolicy"
    learning_rate: float = 3e-4
    buffer_size: int = 1_000_000
    learning_starts: int = 10_000
    batch_size: int = 256
    tau: float = 0.005
    gamma: float = 0.99
    train_freq: int = 1
    gradient_steps: int = 1
    ent_coef: str = "auto"  # Automatic entropy coefficient
    target_update_interval: int = 1
    target_entropy: str = "auto"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "buffer_size": self.buffer_size,
            "learning_starts": self.learning_starts,
            "batch_size": self.batch_size,
            "tau": self.tau,
            "gamma": self.gamma,
            "train_freq": self.train_freq,
            "gradient_steps": self.gradient_steps,
            "ent_coef": self.ent_coef,
            "target_update_interval": self.target_update_interval,
            "target_entropy": self.target_entropy,
        }

@dataclass
class TD3Config:
    """TD3 (Twin Delayed DDPG) hyperparameters."""
    algorithm: str = "TD3"
    policy: str = "MlpPolicy"
    learning_rate: float = 3e-4
    buffer_size: int = 1_000_000
    learning_starts: int = 10_000
    batch_size: int = 256
    tau: float = 0.005
    gamma: float = 0.99
    train_freq: int = 1
    gradient_steps: int = 1
    policy_delay: int = 2
    target_policy_noise: float = 0.2
    target_noise_clip: float = 0.5
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "buffer_size": self.buffer_size,
            "learning_starts": self.learning_starts,
            "batch_size": self.batch_size,
            "tau": self.tau,
            "gamma": self.gamma,
            "train_freq": self.train_freq,
            "gradient_steps": self.gradient_steps,
            "policy_delay": self.policy_delay,
            "target_policy_noise": self.target_policy_noise,
            "target_noise_clip": self.target_noise_clip,
        }

@dataclass
class DDPGConfig:
    """DDPG (Deep Deterministic Policy Gradient) hyperparameters."""
    algorithm: str = "DDPG"
    policy: str = "MlpPolicy"
    learning_rate: float = 1e-3
    buffer_size: int = 1_000_000
    learning_starts: int = 10_000
    batch_size: int = 256
    tau: float = 0.005
    gamma: float = 0.99
    train_freq: int = 1
    gradient_steps: int = 1
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "buffer_size": self.buffer_size,
            "learning_starts": self.learning_starts,
            "batch_size": self.batch_size,
            "tau": self.tau,
            "gamma": self.gamma,
            "train_freq": self.train_freq,
            "gradient_steps": self.gradient_steps,
        }

# Algorithm configurations mapping
ALGORITHM_CONFIGS = {
    "PPO": PPOConfig(),
    "SAC": SACConfig(),
    "TD3": TD3Config(),
    "DDPG": DDPGConfig(),
}

def get_config(algorithm: str):
    """Get configuration for a specific algorithm."""
    if algorithm not in ALGORITHM_CONFIGS:
        raise ValueError(f"Unknown algorithm: {algorithm}. Choose from {list(ALGORITHM_CONFIGS.keys())}")
    return ALGORITHM_CONFIGS[algorithm]

def ensure_dirs():
    """Create necessary directories if they don't exist."""
    for directory in [LOGS_DIR, MODELS_DIR, PLOTS_DIR]:
        os.makedirs(directory, exist_ok=True)



