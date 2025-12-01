#!/usr/bin/env python3
"""
Algorithm comparison and analysis script.
Generates comparison plots, learning curves, and performance tables.

Usage:
    python compare_algorithms.py
    python compare_algorithms.py --plot-learning-curves
    python compare_algorithms.py --generate-all
"""

import os
import sys
import argparse
import json
import glob
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from config import LOGS_DIR, MODELS_DIR, PLOTS_DIR, ensure_dirs, SEEDS
from utils import (
    load_training_logs,
    plot_comparison,
    plot_multi_seed_comparison,
    create_results_table,
    smooth_curve,
)


def load_all_training_logs() -> Dict[str, Dict[int, Dict]]:
    """
    Load training logs for all algorithms and seeds.
    
    Returns:
        Nested dict: {algorithm: {seed: {timesteps, rewards}}}
    """
    results = {}
    
    log_dirs = glob.glob(os.path.join(LOGS_DIR, "*"))
    
    for log_dir in log_dirs:
        if not os.path.isdir(log_dir):
            continue
        
        dir_name = os.path.basename(log_dir)
        
        # Skip tensorboard directory
        if dir_name == "tensorboard":
            continue
        
        # Parse algorithm and seed from directory name
        # Expected format: ALGO_seedN or ALGO_seedN_timestamp
        parts = dir_name.split("_")
        if len(parts) < 2:
            continue
        
        algo = parts[0].upper()
        seed_str = parts[1] if len(parts) > 1 else None
        
        if seed_str and seed_str.startswith("seed"):
            try:
                seed = int(seed_str.replace("seed", ""))
            except ValueError:
                seed = 0
        else:
            seed = 0
        
        # Load training log
        logs = load_training_logs(log_dir)
        
        if logs is None:
            # Try loading from evaluations.npz
            eval_path = os.path.join(log_dir, "evaluations.npz")
            if os.path.exists(eval_path):
                data = np.load(eval_path)
                logs = {
                    "timesteps": data["timesteps"].tolist(),
                    "rewards": data["results"].mean(axis=1).tolist(),
                }
        
        if logs is None:
            continue
        
        # Store results
        if algo not in results:
            results[algo] = {}
        
        results[algo][seed] = {
            "timesteps": logs.get("timesteps", []),
            "rewards": logs.get("episode_rewards", logs.get("rewards", [])),
        }
    
    return results


def plot_learning_curves_comparison(
    results: Dict[str, Dict[int, Dict]] = None,
    save_path: str = None,
    smooth_window: int = 10,
):
    """Plot learning curves for all algorithms."""
    ensure_dirs()
    
    if results is None:
        results = load_all_training_logs()
    
    if not results:
        print("No training logs found!")
        return
    
    if save_path is None:
        save_path = os.path.join(PLOTS_DIR, "learning_curves_comparison.png")
    
    # Plot with confidence intervals if multiple seeds
    has_multiple_seeds = any(len(seeds) > 1 for seeds in results.values())
    
    if has_multiple_seeds:
        plot_multi_seed_comparison(
            results,
            title="Algorithm Comparison on HalfCheetah-v4",
            save_path=save_path,
            smooth_window=smooth_window,
        )
    else:
        # Flatten results for single seed
        flat_results = {}
        for algo, seed_data in results.items():
            for seed, data in seed_data.items():
                flat_results[algo] = data
                break
        
        plot_comparison(
            flat_results,
            title="Algorithm Comparison on HalfCheetah-v4",
            save_path=save_path,
            smooth_window=smooth_window,
        )


def plot_sample_efficiency(
    results: Dict[str, Dict[int, Dict]] = None,
    target_reward: float = 3000,
    save_path: str = None,
):
    """
    Plot sample efficiency comparison.
    Shows how many timesteps each algorithm needs to reach target reward.
    """
    ensure_dirs()
    
    if results is None:
        results = load_all_training_logs()
    
    if not results:
        print("No training logs found!")
        return
    
    if save_path is None:
        save_path = os.path.join(PLOTS_DIR, "sample_efficiency.png")
    
    colors = {
        'PPO': '#2ecc71',
        'SAC': '#3498db',
        'TD3': '#e74c3c',
        'DDPG': '#9b59b6',
    }
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    algo_samples = {}
    
    for algo, seed_data in results.items():
        samples_to_target = []
        
        for seed, data in seed_data.items():
            timesteps = np.array(data["timesteps"])
            rewards = np.array(data["rewards"])
            
            # Smooth rewards
            if len(rewards) > 10:
                rewards = smooth_curve(rewards, 10)
                timesteps = timesteps[9:]
            
            # Find first timestep where reward exceeds target
            above_target = np.where(rewards >= target_reward)[0]
            if len(above_target) > 0:
                samples_to_target.append(timesteps[above_target[0]])
        
        if samples_to_target:
            algo_samples[algo] = {
                "mean": np.mean(samples_to_target),
                "std": np.std(samples_to_target),
                "values": samples_to_target,
            }
    
    if not algo_samples:
        print(f"No algorithm reached target reward of {target_reward}")
        return
    
    # Sort by mean samples
    sorted_algos = sorted(algo_samples.keys(), key=lambda x: algo_samples[x]["mean"])
    
    x_pos = np.arange(len(sorted_algos))
    means = [algo_samples[a]["mean"] for a in sorted_algos]
    stds = [algo_samples[a]["std"] for a in sorted_algos]
    bar_colors = [colors.get(a, 'gray') for a in sorted_algos]
    
    bars = ax.bar(x_pos, means, yerr=stds, capsize=5, color=bar_colors, alpha=0.8, edgecolor='black')
    
    ax.set_ylabel('Timesteps to Target Reward', fontsize=12)
    ax.set_xlabel('Algorithm', fontsize=12)
    ax.set_title(f'Sample Efficiency (Target Reward: {target_reward})', fontsize=14)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(sorted_algos, fontsize=11)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x/1000:.0f}K'))
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, mean in zip(bars, means):
        height = bar.get_height()
        ax.annotate(f'{mean/1000:.0f}K',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Sample efficiency plot saved to {save_path}")
    plt.close()


def plot_final_performance(
    eval_results: Dict[str, Dict] = None,
    save_path: str = None,
):
    """Plot final performance comparison as bar chart."""
    ensure_dirs()
    
    if eval_results is None:
        # Load from evaluation summary
        summary_path = os.path.join(LOGS_DIR, "evaluation_summary.json")
        if os.path.exists(summary_path):
            with open(summary_path, "r") as f:
                eval_results = json.load(f)
        else:
            print("No evaluation results found. Run evaluate.py --evaluate-all first.")
            return
    
    if save_path is None:
        save_path = os.path.join(PLOTS_DIR, "final_performance.png")
    
    colors = {
        'PPO': '#2ecc71',
        'SAC': '#3498db',
        'TD3': '#e74c3c',
        'DDPG': '#9b59b6',
    }
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    algos = list(eval_results.keys())
    x_pos = np.arange(len(algos))
    
    means = [eval_results[a]["mean_reward"] for a in algos]
    stds = [eval_results[a]["std_reward"] for a in algos]
    bar_colors = [colors.get(a, 'gray') for a in algos]
    
    bars = ax.bar(x_pos, means, yerr=stds, capsize=5, color=bar_colors, alpha=0.8, edgecolor='black')
    
    ax.set_ylabel('Mean Episode Reward', fontsize=12)
    ax.set_xlabel('Algorithm', fontsize=12)
    ax.set_title('Final Performance Comparison on HalfCheetah-v4', fontsize=14)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(algos, fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, mean, std in zip(bars, means, stds):
        height = bar.get_height()
        ax.annotate(f'{mean:.0f}±{std:.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height + std),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Final performance plot saved to {save_path}")
    plt.close()


def plot_learning_stability(
    results: Dict[str, Dict[int, Dict]] = None,
    save_path: str = None,
):
    """
    Plot learning stability - variance of rewards during training.
    """
    ensure_dirs()
    
    if results is None:
        results = load_all_training_logs()
    
    if not results:
        print("No training logs found!")
        return
    
    if save_path is None:
        save_path = os.path.join(PLOTS_DIR, "learning_stability.png")
    
    colors = {
        'PPO': '#2ecc71',
        'SAC': '#3498db',
        'TD3': '#e74c3c',
        'DDPG': '#9b59b6',
    }
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Rolling standard deviation
    ax1 = axes[0]
    
    for algo, seed_data in results.items():
        for seed, data in seed_data.items():
            rewards = np.array(data["rewards"])
            timesteps = np.array(data["timesteps"])
            
            if len(rewards) < 20:
                continue
            
            # Calculate rolling std
            window = 20
            rolling_std = pd.Series(rewards).rolling(window=window).std().values[window-1:]
            ts = timesteps[window-1:]
            
            color = colors.get(algo, 'gray')
            ax1.plot(ts, rolling_std, color=color, alpha=0.7, label=algo if seed == list(seed_data.keys())[0] else None)
    
    ax1.set_xlabel('Timesteps', fontsize=12)
    ax1.set_ylabel('Rolling Std Dev of Rewards', fontsize=12)
    ax1.set_title('Learning Stability (Lower is Better)', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Final variance comparison
    ax2 = axes[1]
    
    algo_final_stds = {}
    for algo, seed_data in results.items():
        final_stds = []
        for seed, data in seed_data.items():
            rewards = np.array(data["rewards"])
            if len(rewards) >= 20:
                final_stds.append(np.std(rewards[-20:]))
        if final_stds:
            algo_final_stds[algo] = {
                "mean": np.mean(final_stds),
                "std": np.std(final_stds),
            }
    
    if algo_final_stds:
        algos = list(algo_final_stds.keys())
        x_pos = np.arange(len(algos))
        means = [algo_final_stds[a]["mean"] for a in algos]
        stds = [algo_final_stds[a]["std"] for a in algos]
        bar_colors = [colors.get(a, 'gray') for a in algos]
        
        ax2.bar(x_pos, means, yerr=stds, capsize=5, color=bar_colors, alpha=0.8, edgecolor='black')
        ax2.set_xlabel('Algorithm', fontsize=12)
        ax2.set_ylabel('Final Reward Variance', fontsize=12)
        ax2.set_title('Final Training Stability', fontsize=14)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(algos, fontsize=11)
        ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Learning stability plot saved to {save_path}")
    plt.close()


def generate_results_summary(
    training_results: Dict[str, Dict[int, Dict]] = None,
    eval_results: Dict[str, Dict] = None,
    save_path: str = None,
):
    """Generate comprehensive results summary."""
    ensure_dirs()
    
    if training_results is None:
        training_results = load_all_training_logs()
    
    if eval_results is None:
        summary_path = os.path.join(LOGS_DIR, "evaluation_summary.json")
        if os.path.exists(summary_path):
            with open(summary_path, "r") as f:
                eval_results = json.load(f)
    
    if save_path is None:
        save_path = os.path.join(PLOTS_DIR, "results_summary.txt")
    
    with open(save_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("HALFCHEETAH-V4 EXPERIMENT RESULTS SUMMARY\n")
        f.write("=" * 60 + "\n\n")
        
        # Training statistics
        f.write("TRAINING RESULTS\n")
        f.write("-" * 40 + "\n\n")
        
        for algo, seed_data in sorted(training_results.items()):
            f.write(f"{algo}:\n")
            
            final_rewards = []
            for seed, data in seed_data.items():
                rewards = data["rewards"]
                if len(rewards) > 0:
                    # Take last 10% as "final"
                    final_idx = max(1, len(rewards) // 10)
                    final_reward = np.mean(rewards[-final_idx:])
                    final_rewards.append(final_reward)
                    f.write(f"  Seed {seed}: Final Avg Reward = {final_reward:.2f}\n")
            
            if final_rewards:
                f.write(f"  Overall: {np.mean(final_rewards):.2f} ± {np.std(final_rewards):.2f}\n")
            f.write("\n")
        
        # Evaluation results
        if eval_results:
            f.write("\nEVALUATION RESULTS (Greedy Policy)\n")
            f.write("-" * 40 + "\n\n")
            
            for algo, metrics in sorted(eval_results.items()):
                f.write(f"{algo}:\n")
                f.write(f"  Mean Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}\n")
                f.write(f"  Min/Max: {metrics['min_reward']:.2f} / {metrics['max_reward']:.2f}\n")
                f.write(f"  Mean Episode Length: {metrics['mean_length']:.0f}\n")
                f.write("\n")
        
        # Key findings
        f.write("\nKEY FINDINGS\n")
        f.write("-" * 40 + "\n\n")
        
        if training_results:
            # Best algorithm by final performance
            best_algo = None
            best_reward = -float('inf')
            
            for algo, seed_data in training_results.items():
                for seed, data in seed_data.items():
                    if len(data["rewards"]) > 0:
                        final_reward = np.mean(data["rewards"][-10:])
                        if final_reward > best_reward:
                            best_reward = final_reward
                            best_algo = algo
            
            if best_algo:
                f.write(f"- Best final performance: {best_algo} ({best_reward:.2f})\n")
        
        f.write("\n" + "=" * 60 + "\n")
    
    print(f"Results summary saved to {save_path}")
    
    # Also print to console
    with open(save_path, "r") as f:
        print(f.read())


def generate_all_plots():
    """Generate all comparison plots and tables."""
    ensure_dirs()
    
    print("=" * 60)
    print("Generating all comparison plots and analysis")
    print("=" * 60)
    
    # Load data
    training_results = load_all_training_logs()
    
    if not training_results:
        print("\nNo training results found. Please run training first:")
        print("  python train.py --all")
        return
    
    print(f"\nFound training logs for: {list(training_results.keys())}")
    
    # Generate plots
    print("\n1. Generating learning curves comparison...")
    plot_learning_curves_comparison(training_results)
    
    print("\n2. Generating sample efficiency plot...")
    plot_sample_efficiency(training_results)
    
    print("\n3. Generating learning stability plot...")
    plot_learning_stability(training_results)
    
    # Load evaluation results
    summary_path = os.path.join(LOGS_DIR, "evaluation_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            eval_results = json.load(f)
        
        print("\n4. Generating final performance plot...")
        plot_final_performance(eval_results)
        
        print("\n5. Creating results table...")
        table_path = os.path.join(PLOTS_DIR, "results_table.csv")
        create_results_table(eval_results, save_path=table_path)
    else:
        print("\n4-5. Skipping evaluation plots (run evaluate.py --evaluate-all first)")
    
    print("\n6. Generating results summary...")
    generate_results_summary(training_results)
    
    print("\n" + "=" * 60)
    print("All plots generated successfully!")
    print(f"Check the {PLOTS_DIR} directory for outputs.")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Compare and analyze DRL algorithms on HalfCheetah-v4",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python compare_algorithms.py --generate-all
  python compare_algorithms.py --plot-learning-curves
  python compare_algorithms.py --plot-performance
        """
    )
    
    parser.add_argument(
        "--generate-all",
        action="store_true",
        help="Generate all plots and analysis"
    )
    parser.add_argument(
        "--plot-learning-curves",
        action="store_true",
        help="Plot learning curves comparison"
    )
    parser.add_argument(
        "--plot-performance",
        action="store_true",
        help="Plot final performance comparison"
    )
    parser.add_argument(
        "--plot-efficiency",
        action="store_true",
        help="Plot sample efficiency comparison"
    )
    parser.add_argument(
        "--plot-stability",
        action="store_true",
        help="Plot learning stability comparison"
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Generate results summary"
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=10,
        help="Smoothing window for learning curves (default: 10)"
    )
    
    args = parser.parse_args()
    
    if args.generate_all:
        generate_all_plots()
    elif args.plot_learning_curves:
        plot_learning_curves_comparison(smooth_window=args.smooth_window)
    elif args.plot_performance:
        plot_final_performance()
    elif args.plot_efficiency:
        plot_sample_efficiency()
    elif args.plot_stability:
        plot_learning_stability()
    elif args.summary:
        generate_results_summary()
    else:
        # Default: generate all
        generate_all_plots()


if __name__ == "__main__":
    main()



