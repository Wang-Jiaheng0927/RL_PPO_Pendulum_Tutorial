import argparse
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def find_latest_run(runs_dir: str = "runs") -> str:
    candidates = [p for p in glob.glob(os.path.join(runs_dir, "*")) if os.path.isdir(p)]
    if not candidates:
        raise FileNotFoundError(f"No runs found under: {runs_dir}")
    return sorted(candidates)[-1]


def load_eval_data(run_dir: str) -> pd.DataFrame:
    # SB3 EvalCallback writes evaluations.npz under log_path
    npz_path = os.path.join(run_dir, "eval", "evaluations.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Evaluation file not found: {npz_path}")

    data = np.load(npz_path)
    timesteps = data["timesteps"]               # shape: (K,)
    results = data["results"]                   # shape: (K, n_eval_episodes)
    mean_reward = results.mean(axis=1)
    std_reward = results.std(axis=1)

    df = pd.DataFrame({
        "timesteps": timesteps,
        "mean_reward": mean_reward,
        "std_reward": std_reward,
    })
    return df


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x
    window = min(window, len(x))
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="same")


def main():
    parser = argparse.ArgumentParser(description="Plot SB3 PPO eval learning curve.")
    parser.add_argument("--run-dir", type=str, default=None,
                        help="Path to a run directory under runs/. If omitted, uses latest run.")
    parser.add_argument("--smooth", type=int, default=1,
                        help="Moving average window (in number of eval points). 1 = no smoothing.")
    parser.add_argument("--out", type=str, default=None,
                        help="Output path. If omitted, saves to figures/<run_name>_eval_curve.png")
    args = parser.parse_args()

    run_dir = args.run_dir or find_latest_run("runs")
    df = load_eval_data(run_dir)

    y = df["mean_reward"].to_numpy()
    y_s = moving_average(y, args.smooth) if args.smooth > 1 else y

    # Plot
    plt.figure()
    plt.plot(df["timesteps"], y_s, label="Eval mean reward")
    plt.fill_between(
        df["timesteps"],
        df["mean_reward"] - df["std_reward"],
        df["mean_reward"] + df["std_reward"],
        alpha=0.2,
        label="Eval ±1 std",
    )
    plt.xlabel("Timesteps")
    plt.ylabel("Evaluation reward")
    plt.title("PPO on Pendulum-v1 (Evaluation curve)")
    plt.legend()
    plt.tight_layout()

    # Save
    os.makedirs("figures", exist_ok=True)
    run_name = os.path.basename(run_dir)
    out_path = args.out or os.path.join("figures", f"{run_name}_eval_curve.png")
    plt.savefig(out_path, dpi=300)
    print(f"✅ Saved: {out_path}")


if __name__ == "__main__":
    main()
