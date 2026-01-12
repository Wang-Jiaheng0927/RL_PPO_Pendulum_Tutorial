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
    timesteps = data["timesteps"]              # (K,)
    results = data["results"]                  # (K, n_eval_episodes)
    mean = results.mean(axis=1)                # (K,)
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
    parser = argparse.ArgumentParser(description="Aggregate and plot clip_range sweep (SB3 PPO).")
    parser.add_argument("--runs-dir", type=str, default="runs")
    parser.add_argument("--env-id", type=str, default="Pendulum-v1")
    parser.add_argument("--timesteps", type=int, default=150_000)
    parser.add_argument("--eval-freq", type=int, default=2_500)
    parser.add_argument("--clip-values", type=float, nargs="+", default=[0.05, 0.2, 0.4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--smooth", type=int, default=1, help="Moving average over eval points.")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    # Find all run directories
    run_dirs = [p for p in glob.glob(os.path.join(args.runs_dir, "*")) if os.path.isdir(p)]
    if not run_dirs:
        raise FileNotFoundError(f"No run directories found under {args.runs_dir}/")

    # Collect curves by clip_range
    curves = {c: [] for c in args.clip_values}
    timestep_ref = None

    for rd in run_dirs:
        cfg = load_config(rd)
        if cfg.get("env_id") != args.env_id:
            continue
        if int(cfg.get("timesteps", -1)) != int(args.timesteps):
            continue
        if int(cfg.get("eval_freq", -1)) != int(args.eval_freq):
            continue

        clip = float(cfg.get("clip_range"))
        seed = int(cfg.get("seed"))
        if clip not in curves or seed not in args.seeds:
            continue

        ts, mean = load_eval_curve(rd)
        if timestep_ref is None:
            timestep_ref = ts
        else:
            # Ensure same evaluation grid
            if len(ts) != len(timestep_ref) or np.any(ts != timestep_ref):
                raise ValueError(
                    "Evaluation timestep grids differ across runs. "
                    "Make sure eval_freq and total timesteps are consistent."
                )

        curves[clip].append(mean)

    # Check we have enough runs
    for clip in args.clip_values:
        if len(curves[clip]) == 0:
            raise RuntimeError(f"No runs found for clip_range={clip}.")
        # If you expect exactly 2 seeds, you can enforce it:
        # if len(curves[clip]) != len(args.seeds): ...

    # Plot
    plt.figure()
    for clip in args.clip_values:
        arr = np.vstack(curves[clip])  # shape: (n_seeds, K)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)

        if args.smooth > 1:
            mean_s = moving_average(mean, args.smooth)
        else:
            mean_s = mean

        plt.plot(timestep_ref, mean_s, label=f"clip_range={clip} (mean over seeds)")
        plt.fill_between(timestep_ref, mean - std, mean + std, alpha=0.2)

    plt.xlabel("Timesteps")
    plt.ylabel("Evaluation reward")
    plt.title("PPO on Pendulum-v1: Effect of clip_range (Eval mean ±1 std over seeds)")
    plt.legend()
    plt.tight_layout()

    os.makedirs("figures", exist_ok=True)
    out_path = args.out or os.path.join("figures", "clip_range_sweep_eval.png")
    plt.savefig(out_path, dpi=300)
    print(f"✅ Saved: {out_path}")


if __name__ == "__main__":
    main()
