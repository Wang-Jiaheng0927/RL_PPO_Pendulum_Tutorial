import argparse
import json
import os
from datetime import datetime

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.utils import set_random_seed


def make_run_dir(base_dir: str, run_name: str) -> str:
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(base_dir, f"{ts}_{run_name}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Baseline PPO training on Pendulum-v1 (SB3).")
    parser.add_argument("--env-id", type=str, default="Pendulum-v1")
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", type=str, default="baseline")

    # Key PPO hyperparameters (keep defaults unless experimenting)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--n-steps", type=int, default=2048)   # rollout length
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.99)

    # Evaluation settings
    parser.add_argument("--eval-freq", type=int, default=5_000)  # evaluate every N timesteps
    parser.add_argument("--n-eval-episodes", type=int, default=5)

    args = parser.parse_args()

    # Reproducibility
    set_random_seed(args.seed)

    # Create run directory
    run_dir = make_run_dir(base_dir="runs", run_name=args.run_name)

    # Save config for reproducibility
    config_path = os.path.join(run_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=2)

    # Training environment + Monitor (records episode reward/length)
    env = gym.make(args.env_id)
    env = Monitor(env, filename=os.path.join(run_dir, "monitor.csv"))
    env.reset(seed=args.seed)

    # Separate evaluation environment (recommended)
    eval_env = gym.make(args.env_id)
    eval_env = Monitor(eval_env)
    eval_env.reset(seed=args.seed + 10_000)

    # Eval callback: saves best model + logs eval results
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(run_dir, "best_model"),
        log_path=os.path.join(run_dir, "eval"),
        eval_freq=args.eval_freq,
        n_eval_episodes=args.n_eval_episodes,
        deterministic=True,
        render=False,
    )

    # Create model
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=args.learning_rate,
        clip_range=args.clip_range,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        gamma=args.gamma,
        seed=args.seed,
        verbose=1,
    )

    # Train
    model.learn(total_timesteps=args.timesteps, callback=eval_callback)

    # Save final model
    model.save(os.path.join(run_dir, "final_model"))

    print("\n✅ Training finished.")
    print(f"Run directory: {run_dir}")
    print(f"- Config: {config_path}")
    print(f"- Training monitor: {os.path.join(run_dir, 'monitor.csv')}")
    print(f"- Eval logs: {os.path.join(run_dir, 'eval')}")
    print(f"- Best model: {os.path.join(run_dir, 'best_model')}")
    print(f"- Final model: {os.path.join(run_dir, 'final_model.zip')}")


if __name__ == "__main__":
    main()
