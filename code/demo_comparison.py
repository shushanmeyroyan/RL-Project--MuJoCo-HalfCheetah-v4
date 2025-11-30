#!/usr/bin/env python3
"""
BEFORE vs AFTER Comparison Demo for Presentation
Shows the dramatic difference between:
  - UNTRAINED agent (random actions, falling, flailing)
  - TRAINED agent (smooth running)

Perfect for demonstrating to your professor!

Usage:
    python demo_comparison.py
    python demo_comparison.py --model ../models/SAC_seed42/best_model.zip
"""

import os
import sys
import argparse
import glob
import time
from collections import deque

import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib
matplotlib.use('TkAgg')

from stable_baselines3 import PPO, SAC, TD3, DDPG

ALGORITHMS = {"PPO": PPO, "SAC": SAC, "TD3": TD3, "DDPG": DDPG}


class ComparisonDemo:
    """Side-by-side comparison of untrained vs trained agent."""
    
    def __init__(self):
        self.colors = {
            'bg': '#0f0f1a',
            'panel': '#1a1a2e',
            'red': '#ff4757',
            'green': '#2ed573',
            'blue': '#3742fa',
            'yellow': '#ffa502',
            'text': '#ffffff',
            'text_dim': '#747d8c',
        }
        
        # Tracking data
        self.untrained_rewards = []
        self.trained_rewards = []
        self.untrained_velocities = []
        self.trained_velocities = []
        
    def setup_figure(self):
        """Create the comparison figure."""
        plt.style.use('dark_background')
        self.fig = plt.figure(figsize=(18, 10), facecolor=self.colors['bg'])
        
        # Title
        self.fig.suptitle(
            'BEFORE vs AFTER Training Comparison',
            fontsize=20, fontweight='bold', color=self.colors['yellow'], y=0.98
        )
        
        gs = GridSpec(3, 2, figure=self.fig, hspace=0.3, wspace=0.15,
                      left=0.05, right=0.95, top=0.92, bottom=0.08)
        
        # Left side: UNTRAINED
        self.ax_untrained = self.fig.add_subplot(gs[0:2, 0])
        self.ax_untrained.set_facecolor(self.colors['panel'])
        self.ax_untrained.axis('off')
        self.ax_untrained.set_title('UNTRAINED (Random Actions)', 
                                     fontsize=16, color=self.colors['red'], 
                                     fontweight='bold', pad=10)
        
        # Right side: TRAINED  
        self.ax_trained = self.fig.add_subplot(gs[0:2, 1])
        self.ax_trained.set_facecolor(self.colors['panel'])
        self.ax_trained.axis('off')
        self.ax_trained.set_title('TRAINED Agent', 
                                   fontsize=16, color=self.colors['green'],
                                   fontweight='bold', pad=10)
        
        # Bottom left: Untrained stats
        self.ax_stats_untrained = self.fig.add_subplot(gs[2, 0])
        self.ax_stats_untrained.set_facecolor(self.colors['panel'])
        self._style_axis(self.ax_stats_untrained)
        
        # Bottom right: Trained stats
        self.ax_stats_trained = self.fig.add_subplot(gs[2, 1])
        self.ax_stats_trained.set_facecolor(self.colors['panel'])
        self._style_axis(self.ax_stats_trained)
        
        plt.ion()
        self.fig.canvas.draw()
        plt.pause(0.01)
        
    def _style_axis(self, ax):
        for spine in ax.spines.values():
            spine.set_color(self.colors['text_dim'])
        ax.tick_params(colors=self.colors['text_dim'])
        
    def update(self, untrained_frame, trained_frame, 
               untrained_reward, trained_reward,
               untrained_vel, trained_vel,
               untrained_total, trained_total, step):
        """Update the comparison display."""
        
        self.untrained_rewards.append(untrained_reward)
        self.trained_rewards.append(trained_reward)
        self.untrained_velocities.append(untrained_vel)
        self.trained_velocities.append(trained_vel)
        
        # Update frames
        self.ax_untrained.clear()
        self.ax_untrained.set_facecolor(self.colors['panel'])
        self.ax_untrained.axis('off')
        self.ax_untrained.imshow(untrained_frame)
        self.ax_untrained.set_title(
            f'UNTRAINED - Step {step} | Total: {untrained_total:+.0f}',
            fontsize=14, color=self.colors['red'], fontweight='bold', pad=8
        )
        
        self.ax_trained.clear()
        self.ax_trained.set_facecolor(self.colors['panel'])
        self.ax_trained.axis('off')
        self.ax_trained.imshow(trained_frame)
        self.ax_trained.set_title(
            f'TRAINED - Step {step} | Total: {trained_total:+.0f}',
            fontsize=14, color=self.colors['green'], fontweight='bold', pad=8
        )
        
        # Update stats - Untrained
        self.ax_stats_untrained.clear()
        self.ax_stats_untrained.set_facecolor(self.colors['panel'])
        self._style_axis(self.ax_stats_untrained)
        
        if len(self.untrained_rewards) > 1:
            x = range(len(self.untrained_rewards[-100:]))
            y = self.untrained_rewards[-100:]
            colors = [self.colors['green'] if r >= 0 else self.colors['red'] for r in y]
            self.ax_stats_untrained.bar(x, y, color=colors, alpha=0.7, width=1.0)
            self.ax_stats_untrained.axhline(y=0, color=self.colors['text_dim'], linewidth=0.5)
            self.ax_stats_untrained.set_title(
                f'Velocity: {untrained_vel:+.1f} m/s | Reward: {untrained_reward:+.2f}',
                fontsize=11, color=self.colors['red'], pad=5
            )
        
        # Update stats - Trained
        self.ax_stats_trained.clear()
        self.ax_stats_trained.set_facecolor(self.colors['panel'])
        self._style_axis(self.ax_stats_trained)
        
        if len(self.trained_rewards) > 1:
            x = range(len(self.trained_rewards[-100:]))
            y = self.trained_rewards[-100:]
            colors = [self.colors['green'] if r >= 0 else self.colors['red'] for r in y]
            self.ax_stats_trained.bar(x, y, color=colors, alpha=0.7, width=1.0)
            self.ax_stats_trained.axhline(y=0, color=self.colors['text_dim'], linewidth=0.5)
            self.ax_stats_trained.set_title(
                f'Velocity: {trained_vel:+.1f} m/s | Reward: {trained_reward:+.2f}',
                fontsize=11, color=self.colors['green'], pad=5
            )
        
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        
    def reset_episode(self):
        """Reset for new episode."""
        self.untrained_rewards = []
        self.trained_rewards = []
        self.untrained_velocities = []
        self.trained_velocities = []
        
    def close(self):
        plt.ioff()
        plt.close(self.fig)


def find_model():
    """Find a trained model automatically."""
    models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
    patterns = ["**/best_model.zip", "**/final_model.zip"]
    
    for pattern in patterns:
        files = glob.glob(os.path.join(models_dir, pattern), recursive=True)
        if files:
            return files[0]
    return None


def load_model(model_path):
    """Load trained model."""
    path_lower = model_path.lower()
    for algo_name, algo_class in ALGORITHMS.items():
        if algo_name.lower() in path_lower:
            if not model_path.endswith('.zip'):
                model_path += '.zip'
            return algo_class.load(model_path), algo_name
    
    # Default to PPO if can't detect
    return PPO.load(model_path), "PPO"


def run_comparison(model_path: str = None, n_episodes: int = 2, fps: int = 30):
    """
    Run side-by-side comparison of untrained vs trained agent.
    """
    print("=" * 70)
    print("  BEFORE vs AFTER Training Comparison Demo")
    print("=" * 70)
    
    # Find model if not provided
    if model_path is None:
        model_path = find_model()
        if model_path is None:
            print("\n  No trained model found!")
            print("  Running UNTRAINED only demo...\n")
            run_untrained_only(n_episodes, fps)
            return
    
    # Load trained model
    model, algo_name = load_model(model_path)
    print(f"  Trained Model: {algo_name}")
    print(f"  Path: {model_path}")
    
    # Create two environments
    env_untrained = gym.make("HalfCheetah-v4", render_mode="rgb_array")
    env_trained = gym.make("HalfCheetah-v4", render_mode="rgb_array")
    
    print(f"  Episodes: {n_episodes}")
    print("=" * 70)
    print("\n  Watch the DRAMATIC difference!\n")
    print("  LEFT: Random actions (falling, flailing)")
    print("  RIGHT: Trained policy (smooth running)\n")
    
    # Create visualizer
    demo = ComparisonDemo()
    demo.setup_figure()
    
    frame_delay = 1.0 / fps
    
    try:
        for episode in range(n_episodes):
            # Reset both environments with same seed for fair comparison
            seed = np.random.randint(0, 10000)
            obs_untrained, _ = env_untrained.reset(seed=seed)
            obs_trained, _ = env_trained.reset(seed=seed)
            
            demo.reset_episode()
            
            done_untrained = False
            done_trained = False
            
            untrained_total = 0
            trained_total = 0
            step = 0
            
            print(f"  Episode {episode + 1}/{n_episodes}")
            
            while not (done_untrained and done_trained):
                step += 1
                
                # UNTRAINED: Random actions
                if not done_untrained:
                    action_untrained = env_untrained.action_space.sample()
                    obs_untrained, reward_untrained, term_u, trunc_u, _ = env_untrained.step(action_untrained)
                    done_untrained = term_u or trunc_u
                    untrained_total += reward_untrained
                    frame_untrained = env_untrained.render()
                    vel_untrained = obs_untrained[8] if len(obs_untrained) > 8 else 0
                else:
                    reward_untrained = 0
                    vel_untrained = 0
                    frame_untrained = env_untrained.render()
                
                # TRAINED: Policy actions
                if not done_trained:
                    action_trained, _ = model.predict(obs_trained, deterministic=True)
                    obs_trained, reward_trained, term_t, trunc_t, _ = env_trained.step(action_trained)
                    done_trained = term_t or trunc_t
                    trained_total += reward_trained
                    frame_trained = env_trained.render()
                    vel_trained = obs_trained[8] if len(obs_trained) > 8 else 0
                else:
                    reward_trained = 0
                    vel_trained = 0
                    frame_trained = env_trained.render()
                
                # Update display
                demo.update(
                    frame_untrained, frame_trained,
                    reward_untrained, reward_trained,
                    vel_untrained, vel_trained,
                    untrained_total, trained_total,
                    step
                )
                
                plt.pause(frame_delay)
            
            print(f"    Untrained Total: {untrained_total:+.1f}")
            print(f"    Trained Total:   {trained_total:+.1f}")
            print(f"    Improvement:     {trained_total - untrained_total:+.1f} ({(trained_total/max(abs(untrained_total), 1))*100:+.0f}%)\n")
        
        print("=" * 70)
        print("  Demo Complete!")
        print("  Notice how the trained agent runs smoothly while")
        print("  the untrained agent falls and flails randomly.")
        print("=" * 70)
        
        print("\n  Close the window to exit...")
        plt.ioff()
        plt.show()
        
    except KeyboardInterrupt:
        print("\n  Demo stopped.")
    finally:
        env_untrained.close()
        env_trained.close()
        demo.close()


def run_untrained_only(n_episodes: int = 2, fps: int = 30):
    """Show only untrained agent behavior (for when no model exists)."""
    print("\n  Showing UNTRAINED agent only (random actions)")
    print("  This demonstrates what the agent looks like BEFORE training.\n")
    
    env = gym.make("HalfCheetah-v4", render_mode="rgb_array")
    
    plt.style.use('dark_background')
    fig, (ax_frame, ax_reward) = plt.subplots(2, 1, figsize=(10, 8),
                                               gridspec_kw={'height_ratios': [3, 1]})
    fig.suptitle('UNTRAINED Agent - Random Actions (Falling & Flailing)', 
                 fontsize=16, color='#ff4757', fontweight='bold')
    
    plt.ion()
    
    rewards = []
    frame_delay = 1.0 / fps
    
    try:
        for episode in range(n_episodes):
            obs, _ = env.reset()
            done = False
            total = 0
            step = 0
            rewards = []
            
            print(f"  Episode {episode + 1}")
            
            while not done:
                action = env.action_space.sample()
                obs, reward, term, trunc, _ = env.step(action)
                done = term or trunc
                total += reward
                step += 1
                rewards.append(reward)
                
                # Update frame
                ax_frame.clear()
                ax_frame.imshow(env.render())
                ax_frame.axis('off')
                ax_frame.set_title(f'Step {step} | Total Reward: {total:+.0f}', 
                                   fontsize=12, color='white')
                
                # Update reward plot
                ax_reward.clear()
                colors = ['#2ed573' if r >= 0 else '#ff4757' for r in rewards[-50:]]
                ax_reward.bar(range(len(rewards[-50:])), rewards[-50:], color=colors, width=1.0)
                ax_reward.axhline(y=0, color='gray', linewidth=0.5)
                ax_reward.set_title(f'Step Rewards (Velocity: {obs[8]:+.1f} m/s)', fontsize=10)
                
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                plt.pause(frame_delay)
            
            print(f"    Total Reward: {total:+.1f}")
        
        print("\n  Close window to exit...")
        plt.ioff()
        plt.show()
        
    except KeyboardInterrupt:
        print("\n  Stopped.")
    finally:
        env.close()
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Before vs After Training Comparison Demo"
    )
    parser.add_argument("--model", "-m", type=str, default=None,
                        help="Path to trained model (auto-detected if not provided)")
    parser.add_argument("--episodes", "-e", type=int, default=2,
                        help="Number of episodes to show")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second")
    parser.add_argument("--untrained-only", action="store_true",
                        help="Show only untrained agent")
    
    args = parser.parse_args()
    
    if args.untrained_only:
        run_untrained_only(args.episodes, args.fps)
    else:
        run_comparison(args.model, args.episodes, args.fps)


if __name__ == "__main__":
    main()

