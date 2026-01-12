import os
import glob
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt


def load_eval_curve(run_dir: str):
    npz_path = os.path.join(run_dir, "eval", "evaluations.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Missing evaluations.npz in {run_dir}")
    data = np.load(npz_path)
    timesteps = data["timesteps"]
    results = data["results"]  # (K, n_eval_episodes)
    mean = results.mean(axis=1)
    return timesteps, mean


def load_config(run_dir: str):
    cfg_path = os.path.join(run_dir, "config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Missing config.json in {run_dir}")
    with open(cfg_path, "r") as f:
        return json.load(f)


def moving_average(x: np.ndarray, window: int):
    if window <= 1:
        return x
    window = min(window, len(x))
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="same")


def main():
    parser = argparse.ArgumentParser(description="Aggregate and plot learning_rate sweep (SB3 PPO).")
    parser.add_argument("--runs-dir", type=str, default="runs")
    parser.add_argument("--env-id", type=str, default="Pendulum-v1")
    parser.add_argument("--timesteps", type=int, default=150_000)
    parser.add_argument("--eval-freq", type=int, default=2_500)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[1e-4, 3e-4, 1e-3])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--smooth", type=int, default=3)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    run_dirs = [p for p in glob.glob(os.path.join(args.runs_dir, "*")) if os.path.isdir(p)]
    if not run_dirs:
        raise FileNotFoundError(f"No run directories found under {args.runs_dir}/")

    curves = {lr: [] for lr in args.learning_rates}
    timestep_ref = None

    for rd in run_dirs:
        cfg = load_config(rd)
        if cfg.get("env_id") != args.env_id:
            continue
        if int(cfg.get("timesteps", -1)) != int(args.timesteps):
            continue
        if int(cfg.get("eval_freq", -1)) != int(args.eval_freq):
            continue
        if float(cfg.get("clip_range", -999)) != float(args.clip_range):
            continue

        lr = float(cfg.get("learning_rate"))
        seed = int(cfg.get("seed"))
        if lr not in curves or seed not in args.seeds:
            continue

        ts, mean = load_eval_curve(rd)
        if timestep_ref is None:
            timestep_ref = ts
        else:
            if len(ts) != len(timestep_ref) or np.any(ts != timestep_ref):
                raise ValueError("Evaluation timestep grids differ across runs.")

        curves[lr].append(mean)

    for lr in args.learning_rates:
        if len(curves[lr]) == 0:
            raise RuntimeError(f"No runs found for learning_rate={lr}")

    plt.figure()
    for lr in args.learning_rates:
        arr = np.vstack(curves[lr])  # (n_seeds, K)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        mean_s = moving_average(mean, args.smooth)

        plt.plot(timestep_ref, mean_s, label=f"learning_rate={lr} (mean over seeds)")
        plt.fill_between(timestep_ref, mean - std, mean + std, alpha=0.2)

    plt.xlabel("Timesteps")
    plt.ylabel("Evaluation reward")
    plt.title("PPO on Pendulum-v1: Effect of learning_rate (Eval mean ±1 std over seeds)")
    plt.legend()
    plt.tight_layout()

    os.makedirs("figures", exist_ok=True)
    out_path = args.out or os.path.join("figures", "learning_rate_sweep_eval.png")
    plt.savefig(out_path, dpi=300)
    print(f"✅ Saved: {out_path}")


if __name__ == "__main__":
    main()
