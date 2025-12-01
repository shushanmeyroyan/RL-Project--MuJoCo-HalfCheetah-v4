#!/usr/bin/env python3
"""
BEFORE vs AFTER Comparison Demo
Beautiful cheetah-themed visualization!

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


class CheetahVisualizer:
    """Beautiful cheetah-themed visualization."""
    
    def __init__(self):
        # Cheetah color palette
        self.colors = {
            'bg_dark': '#1A1208',
            'bg_medium': '#2C1810',
            'panel': '#3D2914',
            'golden': '#D4A84B',
            'tan': '#C4956A',
            'cream': '#F5E6C8',
            'orange': '#E8913A',
            'amber': '#FFBF47',
            'text_dim': '#8B7355',
            'reward_positive': '#2ed573',
            'reward_negative': '#ff4757',
            'border': '#5C4A32',
        }
        
        self.untrained_rewards = []
        self.trained_rewards = []
        
    def setup_figure(self):
        """Create the figure."""
        plt.style.use('dark_background')
        
        self.fig = plt.figure(figsize=(18, 10), facecolor=self.colors['bg_dark'])
        
        # Simple title
        self.fig.suptitle(
            'BEFORE   vs   AFTER   Training',
            fontsize=22, 
            fontweight='bold', 
            color=self.colors['golden'],
            y=0.96,
            fontfamily='serif'
        )
        
        gs = GridSpec(3, 2, figure=self.fig, hspace=0.22, wspace=0.1,
                      left=0.04, right=0.96, top=0.90, bottom=0.06)
        
        # UNTRAINED (left)
        self.ax_untrained = self.fig.add_subplot(gs[0:2, 0])
        self.ax_untrained.set_facecolor(self.colors['bg_medium'])
        self.ax_untrained.axis('off')
        
        # TRAINED (right)
        self.ax_trained = self.fig.add_subplot(gs[0:2, 1])
        self.ax_trained.set_facecolor(self.colors['bg_medium'])
        self.ax_trained.axis('off')
        
        # Stats panels
        self.ax_stats_untrained = self.fig.add_subplot(gs[2, 0])
        self.ax_stats_untrained.set_facecolor(self.colors['panel'])
        self._style_stats(self.ax_stats_untrained)
        
        self.ax_stats_trained = self.fig.add_subplot(gs[2, 1])
        self.ax_stats_trained.set_facecolor(self.colors['panel'])
        self._style_stats(self.ax_stats_trained)
        
        plt.ion()
        self.fig.canvas.draw()
        plt.pause(0.01)
    
    def _style_stats(self, ax):
        for spine in ax.spines.values():
            spine.set_color(self.colors['border'])
            spine.set_linewidth(2)
        ax.tick_params(colors=self.colors['text_dim'], labelsize=9)
        
    def update(self, untrained_frame, trained_frame, 
               untrained_reward, trained_reward,
               untrained_vel, trained_vel,
               untrained_total, trained_total, step):
        
        self.untrained_rewards.append(untrained_reward)
        self.trained_rewards.append(trained_reward)
        
        # UNTRAINED frame
        self.ax_untrained.clear()
        self.ax_untrained.set_facecolor(self.colors['bg_medium'])
        self.ax_untrained.axis('off')
        self.ax_untrained.imshow(untrained_frame)
        
        self.ax_untrained.set_title(
            f'UNTRAINED  •  Step {step}  •  Total: {untrained_total:+.0f}',
            fontsize=14, 
            color=self.colors['reward_negative'] if untrained_total < 0 else self.colors['cream'], 
            fontweight='bold', 
            pad=10,
            fontfamily='serif'
        )
        
        # TRAINED frame
        self.ax_trained.clear()
        self.ax_trained.set_facecolor(self.colors['bg_medium'])
        self.ax_trained.axis('off')
        self.ax_trained.imshow(trained_frame)
        
        self.ax_trained.set_title(
            f'TRAINED  •  Step {step}  •  Total: {trained_total:+.0f}',
            fontsize=14, 
            color=self.colors['reward_positive'] if trained_total > 0 else self.colors['cream'],
            fontweight='bold', 
            pad=10,
            fontfamily='serif'
        )
        
        # Update stats
        self._update_stats(self.ax_stats_untrained, self.untrained_rewards, 
                          untrained_vel, untrained_reward)
        self._update_stats(self.ax_stats_trained, self.trained_rewards,
                          trained_vel, trained_reward)
        
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
    
    def _update_stats(self, ax, rewards, velocity, current_reward):
        ax.clear()
        ax.set_facecolor(self.colors['panel'])
        self._style_stats(ax)
        
        if len(rewards) > 1:
            display_rewards = list(rewards)[-60:]
            x = range(len(display_rewards))
            
            colors = [self.colors['reward_positive'] if r >= 0 else self.colors['reward_negative'] 
                     for r in display_rewards]
            
            ax.bar(x, display_rewards, color=colors, alpha=0.85, width=1.0,
                  edgecolor=self.colors['border'], linewidth=0.2)
            
            ax.axhline(y=0, color=self.colors['tan'], linewidth=1, alpha=0.5)
            
            if display_rewards:
                ax.axhline(y=display_rewards[-1], color=self.colors['amber'], 
                          linewidth=2, linestyle='--', alpha=0.7)
        
        ax.set_title(
            f'Velocity: {velocity:+.1f} m/s   |   Reward: {current_reward:+.2f}',
            fontsize=11, color=self.colors['cream'], fontweight='bold',
            fontfamily='serif', pad=8
        )
        ax.grid(True, axis='y', alpha=0.2, color=self.colors['tan'], linestyle=':')
        
    def reset_episode(self):
        self.untrained_rewards = []
        self.trained_rewards = []
        
    def close(self):
        plt.ioff()
        plt.close(self.fig)


def find_model():
    models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
    patterns = ["**/best_model.zip", "**/final_model.zip"]
    for pattern in patterns:
        files = glob.glob(os.path.join(models_dir, pattern), recursive=True)
        if files:
            return files[0]
    return None


def load_model(model_path):
    path_lower = model_path.lower()
    for algo_name, algo_class in ALGORITHMS.items():
        if algo_name.lower() in path_lower:
            if not model_path.endswith('.zip'):
                model_path += '.zip'
            return algo_class.load(model_path), algo_name
    return PPO.load(model_path), "PPO"


def run_comparison(model_path: str = None, n_episodes: int = 2, fps: int = 30):
    """Run the comparison demo."""
    
    print("\n" + "=" * 60)
    print("   Before vs After Training Demo")
    print("=" * 60)
    
    if model_path is None:
        model_path = find_model()
        if model_path is None:
            print("   No model found! Use --untrained-only")
            return
    
    model, algo_name = load_model(model_path)
    print(f"   Model: {algo_name}")
    print("=" * 60)
    
    env_untrained = gym.make("HalfCheetah-v4", render_mode="rgb_array")
    env_trained = gym.make("HalfCheetah-v4", render_mode="rgb_array")
    
    demo = CheetahVisualizer()
    demo.setup_figure()
    
    frame_delay = 1.0 / fps
    
    try:
        for episode in range(n_episodes):
            seed = np.random.randint(0, 10000)
            obs_untrained, _ = env_untrained.reset(seed=seed)
            obs_trained, _ = env_trained.reset(seed=seed)
            
            demo.reset_episode()
            
            done_untrained = False
            done_trained = False
            untrained_total = 0
            trained_total = 0
            step = 0
            
            print(f"\n   Episode {episode + 1}/{n_episodes}")
            
            while not (done_untrained and done_trained):
                step += 1
                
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
                
                demo.update(
                    frame_untrained, frame_trained,
                    reward_untrained, reward_trained,
                    vel_untrained, vel_trained,
                    untrained_total, trained_total,
                    step
                )
                
                plt.pause(frame_delay)
            
            print(f"      Untrained: {untrained_total:+.0f}")
            print(f"      Trained:   {trained_total:+.0f}")
            print(f"      Improvement: {trained_total - untrained_total:+.0f}")
        
        print("\n" + "=" * 60)
        print("   Close window to exit...")
        plt.ioff()
        plt.show()
        
    except KeyboardInterrupt:
        print("\n   Stopped.")
    finally:
        env_untrained.close()
        env_trained.close()
        demo.close()


def run_untrained_only(n_episodes: int = 2, fps: int = 30):
    """Show only untrained agent."""
    print("\n   Showing UNTRAINED agent only\n")
    
    env = gym.make("HalfCheetah-v4", render_mode="rgb_array")
    
    colors = {
        'bg': '#1A1208', 'panel': '#3D2914', 'golden': '#D4A84B',
        'cream': '#F5E6C8', 'tan': '#C4956A', 'green': '#2ed573', 'red': '#ff4757',
    }
    
    plt.style.use('dark_background')
    fig, (ax_frame, ax_reward) = plt.subplots(2, 1, figsize=(12, 9),
                                               gridspec_kw={'height_ratios': [3, 1]},
                                               facecolor=colors['bg'])
    
    fig.suptitle('UNTRAINED Agent', fontsize=18, color=colors['golden'], 
                 fontweight='bold', fontfamily='serif')
    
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
            
            while not done:
                action = env.action_space.sample()
                obs, reward, term, trunc, _ = env.step(action)
                done = term or trunc
                total += reward
                step += 1
                rewards.append(reward)
                
                frame = env.render()
                
                ax_frame.clear()
                ax_frame.imshow(frame)
                ax_frame.axis('off')
                ax_frame.set_title(f'Step {step}  |  Total: {total:+.0f}', 
                                   fontsize=14, color=colors['cream'], fontfamily='serif')
                
                ax_reward.clear()
                ax_reward.set_facecolor(colors['panel'])
                bar_colors = [colors['green'] if r >= 0 else colors['red'] for r in rewards[-50:]]
                ax_reward.bar(range(len(rewards[-50:])), rewards[-50:], color=bar_colors, width=1.0)
                ax_reward.axhline(y=0, color=colors['tan'], linewidth=0.5)
                ax_reward.tick_params(colors=colors['tan'])
                
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                plt.pause(frame_delay)
            
            print(f"   Episode {episode + 1}: {total:+.0f}")
        
        plt.ioff()
        plt.show()
        
    finally:
        env.close()
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Before vs After Training Demo")
    parser.add_argument("--model", "-m", type=str, default=None)
    parser.add_argument("--episodes", "-e", type=int, default=2)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--untrained-only", action="store_true")
    
    args = parser.parse_args()
    
    if args.untrained_only:
        run_untrained_only(args.episodes, args.fps)
    else:
        run_comparison(args.model, args.episodes, args.fps)


if __name__ == "__main__":
    main()
