#!/usr/bin/env python3
"""
Beautiful unified visualization of trained HalfCheetah agents.
Shows the cheetah and real-time rewards in a SINGLE window with camera tracking.

Usage:
    python visualize.py --model ../models/PPO_seed42/best_model.zip
    python visualize.py --model ../models/SAC_seed42/best_model.zip --episodes 3
    python visualize.py --random
"""

import os
import sys
import argparse
import time
from collections import deque
from typing import Optional, Tuple

import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib
matplotlib.use('TkAgg')

from stable_baselines3 import PPO, SAC, TD3, DDPG

# Algorithm mapping
ALGORITHMS = {
    "PPO": PPO,
    "SAC": SAC,
    "TD3": TD3,
    "DDPG": DDPG,
}


class UnifiedVisualizer:
    """
    Unified visualization - cheetah rendering + rewards in ONE window.
    Camera automatically follows the cheetah.
    """
    
    def __init__(self, max_history: int = 300):
        self.max_history = max_history
        
        # Data storage
        self.rewards_history = deque(maxlen=max_history)
        self.velocities_history = deque(maxlen=max_history)
        self.cumulative_rewards = []
        self.episode_rewards = []
        
        # Current tracking
        self.current_reward = 0
        self.current_step = 0
        self.current_episode = 0
        self.current_velocity = 0
        self.episode_total = 0
        
        # Beautiful color scheme
        self.colors = {
            'bg': '#0d1117',
            'panel': '#161b22',
            'border': '#30363d',
            'green': '#3fb950',
            'red': '#f85149',
            'blue': '#58a6ff',
            'yellow': '#d29922',
            'purple': '#a371f7',
            'text': '#c9d1d9',
            'text_dim': '#8b949e',
        }
        
    def setup_figure(self):
        """Setup unified matplotlib figure."""
        plt.style.use('dark_background')
        
        self.fig = plt.figure(figsize=(16, 9), facecolor=self.colors['bg'])
        
        # Grid: environment on left (larger), stats on right
        gs = GridSpec(3, 4, figure=self.fig, hspace=0.25, wspace=0.2,
                      left=0.02, right=0.98, top=0.95, bottom=0.05)
        
        # Main environment view (large, left side)
        self.ax_env = self.fig.add_subplot(gs[:, :3])
        self.ax_env.set_facecolor(self.colors['bg'])
        self.ax_env.axis('off')
        self.ax_env.set_title('HalfCheetah-v4', fontsize=16, color=self.colors['yellow'], 
                              fontweight='bold', pad=10)
        self.env_image = None
        
        # Reward bar (top right)
        self.ax_reward_bar = self.fig.add_subplot(gs[0, 3])
        self.ax_reward_bar.set_facecolor(self.colors['panel'])
        self._style_axis(self.ax_reward_bar)
        
        # Velocity gauge (middle right)
        self.ax_velocity = self.fig.add_subplot(gs[1, 3])
        self.ax_velocity.set_facecolor(self.colors['panel'])
        self._style_axis(self.ax_velocity)
        
        # Episode progress (bottom right)
        self.ax_episodes = self.fig.add_subplot(gs[2, 3])
        self.ax_episodes.set_facecolor(self.colors['panel'])
        self._style_axis(self.ax_episodes)
        
        plt.ion()
        self.fig.canvas.draw()
        plt.pause(0.001)
        
    def _style_axis(self, ax):
        """Apply consistent styling to axis."""
        for spine in ax.spines.values():
            spine.set_color(self.colors['border'])
            spine.set_linewidth(1.5)
        ax.tick_params(colors=self.colors['text_dim'], labelsize=8)
        
    def update(self, frame: np.ndarray, reward: float, velocity: float, done: bool = False):
        """Update visualization with new frame and data."""
        self.current_reward = reward
        self.current_velocity = velocity
        self.current_step += 1
        self.episode_total += reward
        
        self.rewards_history.append(reward)
        self.velocities_history.append(velocity)
        self.cumulative_rewards.append(self.episode_total)
        
        # Update environment frame
        self.ax_env.clear()
        self.ax_env.set_facecolor(self.colors['bg'])
        self.ax_env.axis('off')
        self.ax_env.imshow(frame)
        
        # Title with live stats
        status_color = self.colors['green'] if self.episode_total > 0 else self.colors['red']
        self.ax_env.set_title(
            f"Episode {self.current_episode + 1}  |  Step {self.current_step}  |  "
            f"Total: {self.episode_total:+.0f}  |  Velocity: {velocity:.1f} m/s",
            fontsize=14, color=self.colors['text'], fontweight='bold', pad=8
        )
        
        # Update reward bar chart
        self._update_reward_bar()
        
        # Update velocity display
        self._update_velocity()
        
        # Update episode history
        self._update_episodes()
        
        # Refresh
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        
    def _update_reward_bar(self):
        """Update the step rewards visualization."""
        self.ax_reward_bar.clear()
        self.ax_reward_bar.set_facecolor(self.colors['panel'])
        self._style_axis(self.ax_reward_bar)
        
        if len(self.rewards_history) > 0:
            rewards = list(self.rewards_history)[-50:]  # Last 50 steps
            steps = range(len(rewards))
            
            colors = [self.colors['green'] if r >= 0 else self.colors['red'] for r in rewards]
            self.ax_reward_bar.bar(steps, rewards, color=colors, alpha=0.8, width=1.0)
            self.ax_reward_bar.axhline(y=0, color=self.colors['text_dim'], linewidth=0.5, alpha=0.5)
            
            # Current reward highlight
            if rewards:
                self.ax_reward_bar.axhline(y=rewards[-1], color=self.colors['yellow'], 
                                           linewidth=2, linestyle='--', alpha=0.7)
        
        self.ax_reward_bar.set_title(f'Step Reward: {self.current_reward:+.2f}', 
                                      fontsize=10, color=self.colors['text'], pad=5)
        self.ax_reward_bar.set_xlabel('')
        self.ax_reward_bar.set_ylabel('')
        
    def _update_velocity(self):
        """Update velocity visualization."""
        self.ax_velocity.clear()
        self.ax_velocity.set_facecolor(self.colors['panel'])
        self._style_axis(self.ax_velocity)
        
        if len(self.velocities_history) > 0:
            velocities = list(self.velocities_history)[-50:]
            steps = range(len(velocities))
            
            self.ax_velocity.fill_between(steps, velocities, alpha=0.4, color=self.colors['blue'])
            self.ax_velocity.plot(steps, velocities, color=self.colors['blue'], linewidth=2)
            self.ax_velocity.axhline(y=0, color=self.colors['text_dim'], linewidth=0.5, alpha=0.5)
            
            # Average line
            avg_vel = np.mean(velocities)
            self.ax_velocity.axhline(y=avg_vel, color=self.colors['purple'], 
                                     linewidth=1.5, linestyle=':', alpha=0.7)
        
        vel_color = self.colors['green'] if self.current_velocity > 0 else self.colors['red']
        self.ax_velocity.set_title(f'Velocity: {self.current_velocity:+.1f} m/s', 
                                    fontsize=10, color=vel_color, pad=5)
        
    def _update_episodes(self):
        """Update episode history visualization."""
        self.ax_episodes.clear()
        self.ax_episodes.set_facecolor(self.colors['panel'])
        self._style_axis(self.ax_episodes)
        
        if len(self.cumulative_rewards) > 0:
            steps = range(len(self.cumulative_rewards))
            
            # Gradient fill
            color = self.colors['green'] if self.episode_total >= 0 else self.colors['red']
            self.ax_episodes.fill_between(steps, self.cumulative_rewards, alpha=0.3, color=color)
            self.ax_episodes.plot(steps, self.cumulative_rewards, color=color, linewidth=2)
            self.ax_episodes.axhline(y=0, color=self.colors['text_dim'], linewidth=0.5, alpha=0.5)
        
        # Show previous episode results as text
        if self.episode_rewards:
            last_rewards = self.episode_rewards[-3:]  # Last 3 episodes
            text = "  ".join([f"E{i+1}: {r:+.0f}" for i, r in enumerate(self.episode_rewards[-3:])])
            self.ax_episodes.text(0.5, 0.02, f"Previous: {text}", transform=self.ax_episodes.transAxes,
                                  fontsize=8, color=self.colors['text_dim'], ha='center')
        
        self.ax_episodes.set_title(f'Episode Total: {self.episode_total:+.0f}', 
                                    fontsize=10, color=self.colors['yellow'], pad=5)
        
    def end_episode(self):
        """End current episode."""
        self.episode_rewards.append(self.episode_total)
        
        # Reset
        self.rewards_history.clear()
        self.velocities_history.clear()
        self.cumulative_rewards = []
        self.current_step = 0
        self.episode_total = 0
        self.current_episode += 1
        
    def close(self):
        """Close visualization."""
        plt.ioff()
        plt.close(self.fig)


def detect_algorithm(model_path: str) -> str:
    """Detect algorithm from model path."""
    path_lower = model_path.lower()
    for algo in ALGORITHMS.keys():
        if algo.lower() in path_lower:
            return algo
    raise ValueError(f"Could not detect algorithm from path: {model_path}")


def load_model(model_path: str, algorithm: str = None):
    """Load a trained model."""
    if algorithm is None:
        algorithm = detect_algorithm(model_path)
    
    AlgorithmClass = ALGORITHMS[algorithm]
    
    if not model_path.endswith('.zip'):
        model_path = model_path + '.zip'
    
    if not os.path.exists(model_path):
        model_path_no_zip = model_path[:-4]
        if os.path.exists(model_path_no_zip):
            model_path = model_path_no_zip
        else:
            raise FileNotFoundError(f"Model not found: {model_path}")
    
    return AlgorithmClass.load(model_path), algorithm


def visualize_agent(
    model_path: str,
    algorithm: str = None,
    n_episodes: int = 3,
    deterministic: bool = True,
    fps: int = 30,
):
    """
    Visualize a trained agent with unified display.
    Camera follows the cheetah automatically.
    """
    print("=" * 60)
    print("  HalfCheetah Unified Visualization")
    print("=" * 60)
    
    # Load model
    model, detected_algo = load_model(model_path, algorithm)
    print(f"  Model: {detected_algo}")
    print(f"  Path: {model_path}")
    
    # Create environment with RGB array rendering (camera follows agent)
    env = gym.make("HalfCheetah-v4", render_mode="rgb_array")
    print(f"  Environment ready (camera tracking enabled)")
    print("=" * 60)
    
    # Create visualizer
    viz = UnifiedVisualizer()
    viz.setup_figure()
    
    frame_delay = 1.0 / fps
    
    try:
        for episode in range(n_episodes):
            obs, _ = env.reset()
            done = False
            step = 0
            
            print(f"\n  Episode {episode + 1}/{n_episodes}")
            
            while not done:
                # Get action
                action, _ = model.predict(obs, deterministic=deterministic)
                
                # Step environment
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                # Render frame (camera follows cheetah automatically)
                frame = env.render()
                
                # Extract velocity (forward velocity)
                velocity = obs[8] if len(obs) > 8 else 0
                
                # Update unified visualization
                viz.update(frame, reward, velocity, done)
                
                step += 1
                
                # Control frame rate
                plt.pause(frame_delay)
            
            # End of episode
            episode_total = viz.episode_total
            viz.end_episode()
            print(f"    Total Reward: {episode_total:+.1f} | Steps: {step}")
        
        print("\n" + "=" * 60)
        print("  Visualization Complete!")
        if viz.episode_rewards:
            print(f"  Average: {np.mean(viz.episode_rewards):+.1f}")
            print(f"  Best: {max(viz.episode_rewards):+.1f}")
        print("=" * 60)
        
        # Keep window open
        print("\n  Close the window to exit...")
        plt.ioff()
        plt.show()
        
    except KeyboardInterrupt:
        print("\n\n  Stopped by user.")
    finally:
        env.close()
        viz.close()


def visualize_random_agent(n_episodes: int = 2, fps: int = 30):
    """Visualize random agent for comparison."""
    print("=" * 60)
    print("  Random Agent (Baseline)")
    print("=" * 60)
    
    env = gym.make("HalfCheetah-v4", render_mode="rgb_array")
    viz = UnifiedVisualizer()
    viz.setup_figure()
    
    frame_delay = 1.0 / fps
    
    try:
        for episode in range(n_episodes):
            obs, _ = env.reset()
            done = False
            step = 0
            
            print(f"\n  Episode {episode + 1}/{n_episodes}")
            
            while not done:
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                frame = env.render()
                velocity = obs[8] if len(obs) > 8 else 0
                
                viz.update(frame, reward, velocity, done)
                step += 1
                
                plt.pause(frame_delay)
            
            episode_total = viz.episode_total
            viz.end_episode()
            print(f"    Total Reward: {episode_total:+.1f} | Steps: {step}")
        
        print("\n  Close the window to exit...")
        plt.ioff()
        plt.show()
        
    except KeyboardInterrupt:
        print("\n  Stopped.")
    finally:
        env.close()
        viz.close()


def main():
    parser = argparse.ArgumentParser(
        description="Unified HalfCheetah visualization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python visualize.py --model ../models/PPO_seed42/best_model.zip
  python visualize.py --random
  python visualize.py --model ../models/SAC_seed42/best_model.zip --fps 60
        """
    )
    
    parser.add_argument("--model", "-m", type=str, default=None, help="Path to trained model")
    parser.add_argument("--algorithm", "-a", type=str, choices=list(ALGORITHMS.keys()), default=None)
    parser.add_argument("--episodes", "-e", type=int, default=3, help="Number of episodes")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second (default: 30)")
    parser.add_argument("--stochastic", action="store_true", help="Use stochastic policy")
    parser.add_argument("--random", action="store_true", help="Visualize random agent")
    
    args = parser.parse_args()
    
    if args.random:
        visualize_random_agent(n_episodes=args.episodes, fps=args.fps)
    elif args.model:
        visualize_agent(
            model_path=args.model,
            algorithm=args.algorithm,
            n_episodes=args.episodes,
            deterministic=not args.stochastic,
            fps=args.fps,
        )
    else:
        # Auto-find a model
        import glob
        models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
        model_files = glob.glob(os.path.join(models_dir, "**/best_model.zip"), recursive=True)
        
        if model_files:
            print(f"Auto-found model: {model_files[0]}")
            visualize_agent(
                model_path=model_files[0],
                n_episodes=args.episodes,
                deterministic=not args.stochastic,
                fps=args.fps,
            )
        else:
            print("No model found. Options:")
            print("  python visualize.py --model <path_to_model>")
            print("  python visualize.py --random")


if __name__ == "__main__":
    main()
