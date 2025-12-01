"""
Utility functions for training, evaluation, and visualization.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.results_plotter import load_results, ts2xy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import gymnasium as gym

from config import LOGS_DIR, MODELS_DIR, PLOTS_DIR, ensure_dirs


class TrainingCallback(BaseCallback):
    """
    Custom callback for logging training progress.
    Saves episodic returns, tracks learning progress, and creates checkpoints.
    """
    
    def __init__(
        self,
        check_freq: int = 1000,
        log_dir: str = None,
        model_dir: str = None,
        verbose: int = 1,
        save_freq: int = 50000,
    ):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.log_dir = log_dir
        self.model_dir = model_dir
        self.save_freq = save_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.timesteps = []
        
    def _init_callback(self) -> None:
        if self.log_dir is not None:
            os.makedirs(self.log_dir, exist_ok=True)
        if self.model_dir is not None:
            os.makedirs(self.model_dir, exist_ok=True)
            
    def _on_step(self) -> bool:
        # Save checkpoint
        if self.n_calls % self.save_freq == 0:
            if self.model_dir is not None:
                path = os.path.join(self.model_dir, f"checkpoint_{self.n_calls}")
                self.model.save(path)
                if self.verbose > 0:
                    print(f"Saved checkpoint at step {self.n_calls}")
        
        # Log progress
        if self.n_calls % self.check_freq == 0:
            if len(self.model.ep_info_buffer) > 0:
                ep_rewards = [ep_info["r"] for ep_info in self.model.ep_info_buffer]
                ep_lengths = [ep_info["l"] for ep_info in self.model.ep_info_buffer]
                
                mean_reward = np.mean(ep_rewards)
                mean_length = np.mean(ep_lengths)
                
                self.episode_rewards.append(mean_reward)
                self.episode_lengths.append(mean_length)
                self.timesteps.append(self.n_calls)
                
                if self.verbose > 0:
                    print(f"Step: {self.n_calls}, Mean Reward: {mean_reward:.2f}, Mean Length: {mean_length:.0f}")
        
        return True
    
    def _on_training_end(self) -> None:
        """Save training logs when training ends."""
        if self.log_dir is not None:
            log_data = {
                "timesteps": self.timesteps,
                "episode_rewards": self.episode_rewards,
                "episode_lengths": self.episode_lengths,
            }
            log_path = os.path.join(self.log_dir, "training_log.json")
            with open(log_path, "w") as f:
                json.dump(log_data, f, indent=2)
            print(f"Training logs saved to {log_path}")


def create_env(env_id: str, seed: int = None, log_dir: str = None) -> gym.Env:
    """Create and wrap a Gymnasium environment."""
    env = gym.make(env_id)
    if seed is not None:
        env.reset(seed=seed)
    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)
        env = Monitor(env, log_dir)
    return env


def create_vec_env(env_id: str, n_envs: int = 1, seed: int = None, log_dir: str = None) -> DummyVecEnv:
    """Create a vectorized environment."""
    def make_env(rank):
        def _init():
            env = gym.make(env_id)
            if seed is not None:
                env.reset(seed=seed + rank)
            if log_dir is not None:
                env = Monitor(env, os.path.join(log_dir, str(rank)))
            return env
        return _init
    
    env = DummyVecEnv([make_env(i) for i in range(n_envs)])
    return env


def load_training_logs(log_dir: str) -> Dict[str, List]:
    """Load training logs from a directory."""
    log_path = os.path.join(log_dir, "training_log.json")
    if os.path.exists(log_path):
        with open(log_path, "r") as f:
            return json.load(f)
    return None


def smooth_curve(values: np.ndarray, window: int = 10) -> np.ndarray:
    """Apply smoothing to a curve using moving average."""
    if len(values) < window:
        return values
    smoothed = np.convolve(values, np.ones(window) / window, mode='valid')
    return smoothed


def plot_learning_curve(
    timesteps: List[int],
    rewards: List[float],
    title: str = "Learning Curve",
    save_path: str = None,
    smooth_window: int = 10,
):
    """Plot a single learning curve."""
    ensure_dirs()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Raw data (light color)
    ax.plot(timesteps, rewards, alpha=0.3, color='blue', label='Raw')
    
    # Smoothed data
    if len(rewards) > smooth_window:
        smoothed = smooth_curve(np.array(rewards), smooth_window)
        smoothed_timesteps = timesteps[smooth_window-1:]
        ax.plot(smoothed_timesteps, smoothed, color='blue', linewidth=2, label='Smoothed')
    
    ax.set_xlabel('Timesteps', fontsize=12)
    ax.set_ylabel('Episode Reward', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.close()
    return fig


def plot_comparison(
    results: Dict[str, Dict],
    title: str = "Algorithm Comparison",
    save_path: str = None,
    smooth_window: int = 10,
):
    """
    Plot comparison of multiple algorithms.
    
    Args:
        results: Dictionary with algorithm names as keys, containing 'timesteps' and 'rewards'
    """
    ensure_dirs()
    
    colors = {
        'PPO': '#2ecc71',
        'SAC': '#3498db',
        'TD3': '#e74c3c',
        'DDPG': '#9b59b6',
    }
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    for algo_name, data in results.items():
        timesteps = data['timesteps']
        rewards = data['rewards']
        color = colors.get(algo_name, 'gray')
        
        # Raw data (very light)
        ax.plot(timesteps, rewards, alpha=0.15, color=color)
        
        # Smoothed data
        if len(rewards) > smooth_window:
            smoothed = smooth_curve(np.array(rewards), smooth_window)
            smoothed_timesteps = timesteps[smooth_window-1:]
            ax.plot(smoothed_timesteps, smoothed, color=color, linewidth=2.5, label=algo_name)
        else:
            ax.plot(timesteps, rewards, color=color, linewidth=2.5, label=algo_name)
    
    ax.set_xlabel('Timesteps', fontsize=12)
    ax.set_ylabel('Episode Reward', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Comparison plot saved to {save_path}")
    
    plt.close()
    return fig


def plot_multi_seed_comparison(
    results: Dict[str, Dict[int, Dict]],
    title: str = "Algorithm Comparison (Multiple Seeds)",
    save_path: str = None,
    smooth_window: int = 10,
):
    """
    Plot comparison with confidence intervals from multiple seeds.
    
    Args:
        results: Nested dict {algo_name: {seed: {timesteps, rewards}}}
    """
    ensure_dirs()
    
    colors = {
        'PPO': '#2ecc71',
        'SAC': '#3498db',
        'TD3': '#e74c3c',
        'DDPG': '#9b59b6',
    }
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    for algo_name, seed_results in results.items():
        color = colors.get(algo_name, 'gray')
        
        # Collect all runs for this algorithm
        all_timesteps = []
        all_rewards = []
        
        for seed, data in seed_results.items():
            all_timesteps.append(data['timesteps'])
            all_rewards.append(data['rewards'])
        
        # Find common length for averaging
        min_len = min(len(r) for r in all_rewards)
        truncated_rewards = [r[:min_len] for r in all_rewards]
        common_timesteps = all_timesteps[0][:min_len]
        
        # Calculate mean and std
        rewards_array = np.array(truncated_rewards)
        mean_rewards = np.mean(rewards_array, axis=0)
        std_rewards = np.std(rewards_array, axis=0)
        
        # Smooth the curves
        if len(mean_rewards) > smooth_window:
            smoothed_mean = smooth_curve(mean_rewards, smooth_window)
            smoothed_std = smooth_curve(std_rewards, smooth_window)
            smoothed_timesteps = common_timesteps[smooth_window-1:]
            
            ax.plot(smoothed_timesteps, smoothed_mean, color=color, linewidth=2.5, label=algo_name)
            ax.fill_between(
                smoothed_timesteps,
                smoothed_mean - smoothed_std,
                smoothed_mean + smoothed_std,
                color=color,
                alpha=0.2
            )
        else:
            ax.plot(common_timesteps, mean_rewards, color=color, linewidth=2.5, label=algo_name)
            ax.fill_between(
                common_timesteps,
                mean_rewards - std_rewards,
                mean_rewards + std_rewards,
                color=color,
                alpha=0.2
            )
    
    ax.set_xlabel('Timesteps', fontsize=12)
    ax.set_ylabel('Episode Reward', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Multi-seed comparison plot saved to {save_path}")
    
    plt.close()
    return fig


def create_results_table(
    eval_results: Dict[str, Dict],
    save_path: str = None,
) -> pd.DataFrame:
    """
    Create a results summary table.
    
    Args:
        eval_results: Dict with algorithm names as keys, containing evaluation metrics
    """
    ensure_dirs()
    
    data = []
    for algo_name, metrics in eval_results.items():
        data.append({
            'Algorithm': algo_name,
            'Mean Reward': f"{metrics['mean_reward']:.2f}",
            'Std Reward': f"{metrics['std_reward']:.2f}",
            'Min Reward': f"{metrics['min_reward']:.2f}",
            'Max Reward': f"{metrics['max_reward']:.2f}",
            'Mean Episode Length': f"{metrics['mean_length']:.0f}",
        })
    
    df = pd.DataFrame(data)
    
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Results table saved to {save_path}")
        
        # Also save as formatted text
        txt_path = save_path.replace('.csv', '.txt')
        with open(txt_path, 'w') as f:
            f.write(df.to_string(index=False))
        print(f"Results table (text) saved to {txt_path}")
    
    return df


def save_config(config: Dict, save_path: str):
    """Save configuration to JSON file."""
    with open(save_path, 'w') as f:
        json.dump(config, f, indent=2, default=str)
    print(f"Configuration saved to {save_path}")


def load_monitor_results(log_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load results from Monitor wrapper."""
    try:
        timesteps, rewards = ts2xy(load_results(log_dir), 'timesteps')
        return timesteps, rewards
    except Exception as e:
        print(f"Could not load monitor results: {e}")
        return np.array([]), np.array([])


def record_video(
    model,
    env_id: str,
    video_path: str,
    n_episodes: int = 1,
    deterministic: bool = True,
):
    """Record a video of the agent's performance."""
    from gymnasium.wrappers import RecordVideo
    
    ensure_dirs()
    video_dir = os.path.dirname(video_path)
    os.makedirs(video_dir, exist_ok=True)
    
    env = gym.make(env_id, render_mode="rgb_array")
    env = RecordVideo(env, video_dir, episode_trigger=lambda x: True)
    
    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
        
        print(f"Episode {episode + 1}: Total Reward = {total_reward:.2f}")
    
    env.close()
    print(f"Video saved to {video_dir}")


