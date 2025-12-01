#!/usr/bin/env python3
"""
Evaluation script for trained HalfCheetah-v4 agents.
Performs greedy policy testing without exploration noise.

Usage:
    python evaluate.py --model models/PPO_seed42/final_model.zip
    python evaluate.py --model models/PPO_seed42/best_model.zip --episodes 20 --render
    python evaluate.py --evaluate-all
"""

import os
import sys
import argparse
import json
import glob
from typing import Dict, List, Tuple, Optional

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC, TD3, DDPG
from stable_baselines3.common.evaluation import evaluate_policy

from config import ENV_ID, MODELS_DIR, LOGS_DIR, PLOTS_DIR, ensure_dirs
from utils import create_results_table


# Algorithm mapping for loading models
ALGORITHMS = {
    "PPO": PPO,
    "SAC": SAC,
    "TD3": TD3,
    "DDPG": DDPG,
}


def detect_algorithm(model_path: str) -> str:
    """Detect algorithm from model path or directory name."""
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
    
    # Add .zip extension if not present
    if not model_path.endswith('.zip'):
        model_path = model_path + '.zip'
    
    if not os.path.exists(model_path):
        # Try without .zip
        model_path_no_zip = model_path[:-4]
        if os.path.exists(model_path_no_zip):
            model_path = model_path_no_zip
        else:
            raise FileNotFoundError(f"Model not found: {model_path}")
    
    model = AlgorithmClass.load(model_path)
    return model, algorithm


def evaluate_agent(
    model,
    env_id: str = ENV_ID,
    n_episodes: int = 10,
    deterministic: bool = True,
    render: bool = False,
    verbose: int = 1,
) -> Dict:
    """
    Evaluate a trained agent with greedy policy (no exploration noise).
    
    Args:
        model: Trained model
        env_id: Environment ID
        n_episodes: Number of evaluation episodes
        deterministic: Use deterministic actions (greedy policy)
        render: Render the environment
        verbose: Verbosity level
    
    Returns:
        Dictionary with evaluation metrics
    """
    render_mode = "human" if render else None
    env = gym.make(env_id, render_mode=render_mode)
    
    episode_rewards = []
    episode_lengths = []
    
    if verbose > 0:
        print(f"\nEvaluating agent for {n_episodes} episodes...")
        print(f"Deterministic (greedy) policy: {deterministic}")
        print("-" * 40)
    
    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        step_count = 0
        
        while not done:
            # Get action from policy (deterministic = greedy, no exploration)
            action, _ = model.predict(obs, deterministic=deterministic)
            
            # Take step
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            total_reward += reward
            step_count += 1
        
        episode_rewards.append(total_reward)
        episode_lengths.append(step_count)
        
        if verbose > 0:
            print(f"Episode {episode + 1:3d}: Reward = {total_reward:8.2f}, Length = {step_count:4d}")
    
    env.close()
    
    # Calculate statistics
    results = {
        "n_episodes": n_episodes,
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "min_reward": float(np.min(episode_rewards)),
        "max_reward": float(np.max(episode_rewards)),
        "median_reward": float(np.median(episode_rewards)),
        "mean_length": float(np.mean(episode_lengths)),
        "std_length": float(np.std(episode_lengths)),
        "all_rewards": episode_rewards,
        "all_lengths": episode_lengths,
    }
    
    if verbose > 0:
        print("-" * 40)
        print(f"Mean Reward:   {results['mean_reward']:8.2f} ± {results['std_reward']:.2f}")
        print(f"Min Reward:    {results['min_reward']:8.2f}")
        print(f"Max Reward:    {results['max_reward']:8.2f}")
        print(f"Mean Length:   {results['mean_length']:8.0f}")
    
    return results


def evaluate_single_model(
    model_path: str,
    algorithm: str = None,
    n_episodes: int = 10,
    deterministic: bool = True,
    render: bool = False,
    save_results: bool = True,
    verbose: int = 1,
) -> Dict:
    """
    Evaluate a single model.
    
    Args:
        model_path: Path to the model file
        algorithm: Algorithm name (auto-detected if None)
        n_episodes: Number of evaluation episodes
        deterministic: Use greedy policy
        render: Render environment
        save_results: Save results to file
        verbose: Verbosity level
    
    Returns:
        Evaluation results dictionary
    """
    ensure_dirs()
    
    print("=" * 60)
    print(f"Evaluating model: {model_path}")
    print("=" * 60)
    
    # Load model
    model, detected_algo = load_model(model_path, algorithm)
    print(f"Algorithm: {detected_algo}")
    
    # Evaluate
    results = evaluate_agent(
        model,
        n_episodes=n_episodes,
        deterministic=deterministic,
        render=render,
        verbose=verbose,
    )
    
    results["model_path"] = model_path
    results["algorithm"] = detected_algo
    results["deterministic"] = deterministic
    
    # Save results
    if save_results:
        model_name = os.path.basename(os.path.dirname(model_path))
        if not model_name:
            model_name = os.path.basename(model_path).replace(".zip", "")
        
        results_path = os.path.join(LOGS_DIR, f"eval_{model_name}.json")
        with open(results_path, "w") as f:
            json.dump({k: v for k, v in results.items() if k not in ["all_rewards", "all_lengths"]}, f, indent=2)
        print(f"\nResults saved to: {results_path}")
    
    return results


def evaluate_all_models(
    n_episodes: int = 10,
    deterministic: bool = True,
    verbose: int = 1,
) -> Dict[str, Dict]:
    """
    Evaluate all trained models in the models directory.
    
    Returns:
        Dictionary with results for each model
    """
    ensure_dirs()
    
    print("=" * 60)
    print("Evaluating all trained models")
    print("=" * 60)
    
    all_results = {}
    
    # Find all model directories
    model_dirs = glob.glob(os.path.join(MODELS_DIR, "*"))
    
    for model_dir in sorted(model_dirs):
        if not os.path.isdir(model_dir):
            continue
        
        # Look for best_model or final_model
        best_model = os.path.join(model_dir, "best_model.zip")
        final_model = os.path.join(model_dir, "final_model.zip")
        
        model_path = None
        if os.path.exists(best_model):
            model_path = best_model
        elif os.path.exists(final_model):
            model_path = final_model
        
        if model_path is None:
            print(f"No model found in {model_dir}, skipping...")
            continue
        
        try:
            results = evaluate_single_model(
                model_path,
                n_episodes=n_episodes,
                deterministic=deterministic,
                save_results=False,
                verbose=verbose,
            )
            
            model_name = os.path.basename(model_dir)
            all_results[model_name] = results
            
        except Exception as e:
            print(f"Error evaluating {model_dir}: {e}")
    
    # Create summary table
    if all_results:
        # Aggregate by algorithm
        algo_results = {}
        for model_name, results in all_results.items():
            algo = results["algorithm"]
            if algo not in algo_results:
                algo_results[algo] = []
            algo_results[algo].append(results)
        
        # Calculate aggregate statistics
        summary_results = {}
        for algo, results_list in algo_results.items():
            all_rewards = [r["mean_reward"] for r in results_list]
            summary_results[algo] = {
                "mean_reward": float(np.mean(all_rewards)),
                "std_reward": float(np.std(all_rewards)),
                "min_reward": float(np.min(all_rewards)),
                "max_reward": float(np.max(all_rewards)),
                "mean_length": float(np.mean([r["mean_length"] for r in results_list])),
                "n_runs": len(results_list),
            }
        
        # Save summary
        summary_path = os.path.join(LOGS_DIR, "evaluation_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary_results, f, indent=2)
        print(f"\nSummary saved to: {summary_path}")
        
        # Create and save table
        table_path = os.path.join(PLOTS_DIR, "results_table.csv")
        create_results_table(summary_results, save_path=table_path)
        
        # Print summary
        print("\n" + "=" * 60)
        print("Evaluation Summary")
        print("=" * 60)
        for algo, stats in sorted(summary_results.items()):
            print(f"\n{algo}:")
            print(f"  Mean Reward: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
            print(f"  Min/Max: {stats['min_reward']:.2f} / {stats['max_reward']:.2f}")
            print(f"  N Runs: {stats['n_runs']}")
    
    return all_results


def analyze_failure_cases(
    model,
    env_id: str = ENV_ID,
    n_episodes: int = 10,
    reward_threshold: float = None,
    verbose: int = 1,
) -> List[Dict]:
    """
    Analyze failure cases - episodes with poor performance.
    
    Args:
        model: Trained model
        env_id: Environment ID
        n_episodes: Number of episodes to analyze
        reward_threshold: Threshold below which an episode is considered a failure
        verbose: Verbosity level
    
    Returns:
        List of failure case analyses
    """
    env = gym.make(env_id)
    
    episodes_data = []
    
    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        step_count = 0
        
        trajectory = {
            "observations": [],
            "actions": [],
            "rewards": [],
        }
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            
            trajectory["observations"].append(obs.tolist())
            trajectory["actions"].append(action.tolist())
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            trajectory["rewards"].append(float(reward))
            total_reward += reward
            step_count += 1
        
        episodes_data.append({
            "episode": episode,
            "total_reward": total_reward,
            "length": step_count,
            "trajectory": trajectory,
        })
    
    env.close()
    
    # Determine threshold if not provided
    all_rewards = [ep["total_reward"] for ep in episodes_data]
    if reward_threshold is None:
        reward_threshold = np.percentile(all_rewards, 25)  # Bottom 25%
    
    # Identify failure cases
    failure_cases = []
    for ep_data in episodes_data:
        if ep_data["total_reward"] < reward_threshold:
            # Analyze why it failed
            rewards = ep_data["trajectory"]["rewards"]
            
            analysis = {
                "episode": ep_data["episode"],
                "total_reward": ep_data["total_reward"],
                "length": ep_data["length"],
                "threshold": reward_threshold,
                "reward_trend": "decreasing" if rewards[-10:] < rewards[:10] else "stable" if np.std(rewards) < 1 else "variable",
                "min_reward_step": int(np.argmin(rewards)),
                "max_negative_streak": _count_negative_streak(rewards),
            }
            failure_cases.append(analysis)
    
    if verbose > 0:
        print(f"\nFailure Case Analysis (threshold: {reward_threshold:.2f})")
        print("-" * 40)
        print(f"Total episodes: {n_episodes}")
        print(f"Failure cases: {len(failure_cases)}")
        
        for fc in failure_cases:
            print(f"\n  Episode {fc['episode']}:")
            print(f"    Reward: {fc['total_reward']:.2f}")
            print(f"    Length: {fc['length']}")
            print(f"    Trend: {fc['reward_trend']}")
    
    return failure_cases


def _count_negative_streak(rewards: List[float]) -> int:
    """Count the longest streak of negative rewards."""
    max_streak = 0
    current_streak = 0
    for r in rewards:
        if r < 0:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 0
    return max_streak


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained DRL agents on HalfCheetah-v4",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluate.py --model models/PPO_seed42/final_model.zip
  python evaluate.py --model models/SAC_seed42/best_model.zip --render
  python evaluate.py --evaluate-all --episodes 20
        """
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="Path to trained model"
    )
    parser.add_argument(
        "--algorithm", "-a",
        type=str,
        choices=list(ALGORITHMS.keys()),
        default=None,
        help="Algorithm (auto-detected if not provided)"
    )
    parser.add_argument(
        "--episodes", "-e",
        type=int,
        default=10,
        help="Number of evaluation episodes (default: 10)"
    )
    parser.add_argument(
        "--render", "-r",
        action="store_true",
        help="Render the environment"
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic policy instead of greedy"
    )
    parser.add_argument(
        "--evaluate-all",
        action="store_true",
        help="Evaluate all models in the models directory"
    )
    parser.add_argument(
        "--failure-analysis",
        action="store_true",
        help="Perform failure case analysis"
    )
    parser.add_argument(
        "--verbose", "-v",
        type=int,
        default=1,
        help="Verbosity level (default: 1)"
    )
    
    args = parser.parse_args()
    
    if args.evaluate_all:
        evaluate_all_models(
            n_episodes=args.episodes,
            deterministic=not args.stochastic,
            verbose=args.verbose,
        )
    elif args.model:
        results = evaluate_single_model(
            args.model,
            algorithm=args.algorithm,
            n_episodes=args.episodes,
            deterministic=not args.stochastic,
            render=args.render,
            verbose=args.verbose,
        )
        
        if args.failure_analysis:
            model, _ = load_model(args.model, args.algorithm)
            analyze_failure_cases(
                model,
                n_episodes=args.episodes,
                verbose=args.verbose,
            )
    else:
        print("Error: Please provide --model or use --evaluate-all")
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()



