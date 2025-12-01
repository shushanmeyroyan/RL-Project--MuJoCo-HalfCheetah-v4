#!/usr/bin/env python3
"""
Main training script for HalfCheetah-v4 with multiple DRL algorithms.
Supports: PPO, SAC, TD3, DDPG

Usage:
    python train.py --algorithm PPO --seed 42
    python train.py --algorithm SAC --timesteps 500000
    python train.py --algorithm TD3 --seed 123 --eval-freq 5000
"""

import os
import sys
import argparse
import json
from datetime import datetime
from typing import Optional

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC, TD3, DDPG
from stable_baselines3.common.callbacks import EvalCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from config import (
    ENV_ID, LOGS_DIR, MODELS_DIR, PLOTS_DIR,
    TOTAL_TIMESTEPS, EVAL_FREQ, N_EVAL_EPISODES, CHECKPOINT_FREQ,
    get_config, ensure_dirs, ALGORITHM_CONFIGS
)
from utils import TrainingCallback, create_env, plot_learning_curve, save_config


# Algorithm mapping
ALGORITHMS = {
    "PPO": PPO,
    "SAC": SAC,
    "TD3": TD3,
    "DDPG": DDPG,
}


def train(
    algorithm: str,
    seed: int = 42,
    total_timesteps: int = TOTAL_TIMESTEPS,
    eval_freq: int = EVAL_FREQ,
    n_eval_episodes: int = N_EVAL_EPISODES,
    checkpoint_freq: int = CHECKPOINT_FREQ,
    verbose: int = 1,
    tensorboard: bool = True,
    experiment_name: str = None,
) -> str:
    """
    Train a DRL agent on HalfCheetah-v4.
    
    Args:
        algorithm: Algorithm name (PPO, SAC, TD3, DDPG)
        seed: Random seed for reproducibility
        total_timesteps: Total training timesteps
        eval_freq: Evaluation frequency
        n_eval_episodes: Number of evaluation episodes
        checkpoint_freq: Checkpoint saving frequency
        verbose: Verbosity level
        tensorboard: Enable TensorBoard logging
        experiment_name: Custom experiment name
    
    Returns:
        Path to the saved model
    """
    ensure_dirs()
    
    # Validate algorithm
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm}. Choose from {list(ALGORITHMS.keys())}")
    
    # Get algorithm config
    config = get_config(algorithm)
    
    # Create experiment name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if experiment_name is None:
        experiment_name = f"{algorithm}_seed{seed}_{timestamp}"
    
    # Setup directories
    log_dir = os.path.join(LOGS_DIR, experiment_name)
    model_dir = os.path.join(MODELS_DIR, experiment_name)
    tensorboard_log = os.path.join(LOGS_DIR, "tensorboard") if tensorboard else None
    
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    print("=" * 60)
    print(f"Training {algorithm} on {ENV_ID}")
    print(f"Seed: {seed}")
    print(f"Total Timesteps: {total_timesteps:,}")
    print(f"Experiment: {experiment_name}")
    print("=" * 60)
    
    # Create environments
    train_env = create_env(ENV_ID, seed=seed, log_dir=log_dir)
    eval_env = create_env(ENV_ID, seed=seed + 1000)
    
    # Save configuration
    experiment_config = {
        "algorithm": algorithm,
        "env_id": ENV_ID,
        "seed": seed,
        "total_timesteps": total_timesteps,
        "eval_freq": eval_freq,
        "n_eval_episodes": n_eval_episodes,
        "checkpoint_freq": checkpoint_freq,
        "hyperparameters": config.to_dict(),
        "timestamp": timestamp,
    }
    save_config(experiment_config, os.path.join(log_dir, "config.json"))
    
    # Create callbacks
    training_callback = TrainingCallback(
        check_freq=1000,
        log_dir=log_dir,
        model_dir=model_dir,
        verbose=verbose,
        save_freq=checkpoint_freq,
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=model_dir,
        log_path=log_dir,
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        render=False,
        verbose=verbose,
    )
    
    callbacks = CallbackList([training_callback, eval_callback])
    
    # Create model
    AlgorithmClass = ALGORITHMS[algorithm]
    model = AlgorithmClass(
        config.policy,
        train_env,
        seed=seed,
        verbose=verbose,
        tensorboard_log=tensorboard_log,
        **config.to_dict()
    )
    
    # Print model architecture
    print("\nModel Architecture:")
    print(model.policy)
    print()
    
    # Train
    print("\nStarting training...")
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    
    # Save final model
    final_model_path = os.path.join(model_dir, "final_model")
    model.save(final_model_path)
    print(f"\nFinal model saved to: {final_model_path}")
    
    # Plot learning curve
    if len(training_callback.timesteps) > 0:
        plot_path = os.path.join(PLOTS_DIR, f"{experiment_name}_learning_curve.png")
        plot_learning_curve(
            training_callback.timesteps,
            training_callback.episode_rewards,
            title=f"{algorithm} Learning Curve on {ENV_ID}",
            save_path=plot_path,
        )
    
    # Cleanup
    train_env.close()
    eval_env.close()
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print(f"Model saved to: {model_dir}")
    print(f"Logs saved to: {log_dir}")
    print("=" * 60)
    
    return model_dir


def train_all_algorithms(
    seeds: list = None,
    total_timesteps: int = TOTAL_TIMESTEPS,
    algorithms: list = None,
):
    """
    Train all algorithms with multiple seeds.
    
    Args:
        seeds: List of random seeds
        total_timesteps: Total training timesteps per run
        algorithms: List of algorithms to train
    """
    if seeds is None:
        seeds = [42, 123, 456]
    
    if algorithms is None:
        algorithms = ["PPO", "SAC", "TD3", "DDPG"]
    
    print("=" * 60)
    print("Training all algorithms with multiple seeds")
    print(f"Algorithms: {algorithms}")
    print(f"Seeds: {seeds}")
    print(f"Total runs: {len(algorithms) * len(seeds)}")
    print("=" * 60)
    
    results = {}
    
    for algo in algorithms:
        results[algo] = {}
        for seed in seeds:
            print(f"\n>>> Training {algo} with seed {seed}")
            try:
                model_dir = train(
                    algorithm=algo,
                    seed=seed,
                    total_timesteps=total_timesteps,
                    experiment_name=f"{algo}_seed{seed}",
                )
                results[algo][seed] = model_dir
            except Exception as e:
                print(f"Error training {algo} with seed {seed}: {e}")
                results[algo][seed] = None
    
    # Save results summary
    summary_path = os.path.join(LOGS_DIR, "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nTraining summary saved to: {summary_path}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Train DRL agents on HalfCheetah-v4",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train.py --algorithm PPO --seed 42
  python train.py --algorithm SAC --timesteps 500000
  python train.py --all --seeds 42 123 456
        """
    )
    
    parser.add_argument(
        "--algorithm", "-a",
        type=str,
        choices=list(ALGORITHMS.keys()),
        default="PPO",
        help="DRL algorithm to use (default: PPO)"
    )
    parser.add_argument(
        "--seed", "-s",
        type=int,
        default=42,
        help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--timesteps", "-t",
        type=int,
        default=TOTAL_TIMESTEPS,
        help=f"Total training timesteps (default: {TOTAL_TIMESTEPS:,})"
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=EVAL_FREQ,
        help=f"Evaluation frequency (default: {EVAL_FREQ:,})"
    )
    parser.add_argument(
        "--n-eval",
        type=int,
        default=N_EVAL_EPISODES,
        help=f"Number of evaluation episodes (default: {N_EVAL_EPISODES})"
    )
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=CHECKPOINT_FREQ,
        help=f"Checkpoint frequency (default: {CHECKPOINT_FREQ:,})"
    )
    parser.add_argument(
        "--no-tensorboard",
        action="store_true",
        help="Disable TensorBoard logging"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Train all algorithms with multiple seeds"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 123, 456],
        help="Seeds for --all mode (default: 42 123 456)"
    )
    parser.add_argument(
        "--algorithms",
        type=str,
        nargs="+",
        choices=list(ALGORITHMS.keys()),
        default=list(ALGORITHMS.keys()),
        help="Algorithms for --all mode"
    )
    parser.add_argument(
        "--verbose", "-v",
        type=int,
        default=1,
        help="Verbosity level (default: 1)"
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Custom experiment name"
    )
    
    args = parser.parse_args()
    
    if args.all:
        train_all_algorithms(
            seeds=args.seeds,
            total_timesteps=args.timesteps,
            algorithms=args.algorithms,
        )
    else:
        train(
            algorithm=args.algorithm,
            seed=args.seed,
            total_timesteps=args.timesteps,
            eval_freq=args.eval_freq,
            n_eval_episodes=args.n_eval,
            checkpoint_freq=args.checkpoint_freq,
            verbose=args.verbose,
            tensorboard=not args.no_tensorboard,
            experiment_name=args.name,
        )


if __name__ == "__main__":
    main()



