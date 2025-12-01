#!/usr/bin/env python3
"""
Complete experiment pipeline script.
Runs all training, evaluation, and analysis in sequence.

Usage:
    python run_experiments.py --full           # Full pipeline with 1M steps
    python run_experiments.py --quick          # Quick test with 100k steps
    python run_experiments.py --train-only     # Only training
    python run_experiments.py --eval-only      # Only evaluation
"""

import os
import sys
import argparse
import subprocess
import time
from datetime import datetime

# Add code directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import ensure_dirs, LOGS_DIR, MODELS_DIR, PLOTS_DIR


def run_command(cmd: list, description: str = ""):
    """Run a command and handle errors."""
    print("\n" + "=" * 60)
    print(f">>> {description}")
    print(f">>> Command: {' '.join(cmd)}")
    print("=" * 60 + "\n")
    
    try:
        result = subprocess.run(cmd, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error: Command failed with exit code {e.returncode}")
        return False
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return False


def run_training(algorithms: list, seeds: list, timesteps: int):
    """Run training for all algorithms and seeds."""
    print("\n" + "#" * 60)
    print("# TRAINING PHASE")
    print("#" * 60)
    
    for algo in algorithms:
        for seed in seeds:
            cmd = [
                sys.executable, "train.py",
                "--algorithm", algo,
                "--seed", str(seed),
                "--timesteps", str(timesteps),
            ]
            success = run_command(
                cmd,
                f"Training {algo} with seed {seed}"
            )
            if not success:
                print(f"Warning: Training {algo} seed {seed} may have failed")


def run_evaluation(episodes: int = 20):
    """Run evaluation on all trained models."""
    print("\n" + "#" * 60)
    print("# EVALUATION PHASE")
    print("#" * 60)
    
    cmd = [
        sys.executable, "evaluate.py",
        "--evaluate-all",
        "--episodes", str(episodes),
    ]
    run_command(cmd, "Evaluating all trained models")


def run_analysis():
    """Run comparison and analysis."""
    print("\n" + "#" * 60)
    print("# ANALYSIS PHASE")
    print("#" * 60)
    
    cmd = [
        sys.executable, "compare_algorithms.py",
        "--generate-all",
    ]
    run_command(cmd, "Generating comparison plots and analysis")


def run_full_pipeline(
    algorithms: list = None,
    seeds: list = None,
    timesteps: int = 1_000_000,
    eval_episodes: int = 20,
):
    """Run the complete experiment pipeline."""
    if algorithms is None:
        algorithms = ["PPO", "SAC", "TD3", "DDPG"]
    if seeds is None:
        seeds = [42, 123, 456]
    
    ensure_dirs()
    
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    print("\n" + "=" * 60)
    print("HALFCHEETAH-V4 EXPERIMENT PIPELINE")
    print("=" * 60)
    print(f"Start Time: {timestamp}")
    print(f"Algorithms: {algorithms}")
    print(f"Seeds: {seeds}")
    print(f"Timesteps per run: {timesteps:,}")
    print(f"Total training runs: {len(algorithms) * len(seeds)}")
    print("=" * 60)
    
    # Phase 1: Training
    run_training(algorithms, seeds, timesteps)
    
    # Phase 2: Evaluation
    run_evaluation(eval_episodes)
    
    # Phase 3: Analysis
    run_analysis()
    
    # Summary
    elapsed = time.time() - start_time
    hours, remainder = divmod(elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Total Time: {int(hours)}h {int(minutes)}m {int(seconds)}s")
    print(f"\nOutputs:")
    print(f"  Models: {MODELS_DIR}")
    print(f"  Logs: {LOGS_DIR}")
    print(f"  Plots: {PLOTS_DIR}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Run HalfCheetah-v4 experiment pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full pipeline (1M timesteps, 3 seeds)"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick test run (100K timesteps, 1 seed)"
    )
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Only run training"
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Only run evaluation"
    )
    parser.add_argument(
        "--analysis-only",
        action="store_true",
        help="Only run analysis/plotting"
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=["PPO", "SAC", "TD3", "DDPG"],
        help="Algorithms to train"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 123, 456],
        help="Random seeds"
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=1_000_000,
        help="Training timesteps per run"
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=20,
        help="Evaluation episodes"
    )
    
    args = parser.parse_args()
    
    ensure_dirs()
    
    if args.quick:
        # Quick test with reduced settings
        run_full_pipeline(
            algorithms=["PPO", "SAC"],
            seeds=[42],
            timesteps=100_000,
            eval_episodes=10,
        )
    elif args.train_only:
        run_training(args.algorithms, args.seeds, args.timesteps)
    elif args.eval_only:
        run_evaluation(args.eval_episodes)
    elif args.analysis_only:
        run_analysis()
    elif args.full:
        run_full_pipeline(
            algorithms=args.algorithms,
            seeds=args.seeds,
            timesteps=args.timesteps,
            eval_episodes=args.eval_episodes,
        )
    else:
        # Default: show help
        print("Please specify a mode:")
        print("  --full     : Complete pipeline (recommended)")
        print("  --quick    : Quick test run")
        print("  --train-only")
        print("  --eval-only")
        print("  --analysis-only")
        parser.print_help()


if __name__ == "__main__":
    main()



