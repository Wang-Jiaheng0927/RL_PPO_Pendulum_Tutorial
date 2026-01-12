import argparse
import subprocess
from itertools import product
from pathlib import Path


def run_command(cmd):
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def clip_range_experiments(base_args, seeds):
    clip_ranges = [0.05, 0.2, 0.4]

    for clip, seed in product(clip_ranges, seeds):
        run_name = f"clip_{clip}_seed{seed}"
        cmd = [
            "python", "train.py",
            "--clip-range", str(clip),
            "--seed", str(seed),
            "--run-name", run_name,
            *base_args,
        ]
        run_command(cmd)


def learning_rate_experiments(base_args, seeds):
    learning_rates = [1e-4, 3e-4, 1e-3]

    for lr, seed in product(learning_rates, seeds):
        run_name = f"lr_{lr}_seed{seed}"
        cmd = [
            "python", "train.py",
            "--learning-rate", str(lr),
            "--seed", str(seed),
            "--run-name", run_name,
            *base_args,
        ]
        run_command(cmd)


def main():
    parser = argparse.ArgumentParser(description="Launcher for PPO tutorial experiments.")
    parser.add_argument("--experiment", type=str, required=True,
                        choices=["clip_range", "learning_rate"])
    parser.add_argument("--timesteps", type=int, default=150_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])

    args = parser.parse_args()

    base_args = [
        "--timesteps", str(args.timesteps),
    ]

    if args.experiment == "clip_range":
        clip_range_experiments(base_args, args.seeds)

    elif args.experiment == "learning_rate":
        learning_rate_experiments(base_args, args.seeds)


if __name__ == "__main__":
    main()
