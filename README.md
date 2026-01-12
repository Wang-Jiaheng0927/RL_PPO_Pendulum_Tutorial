# PPO Tutorial Experiments

This repository contains the code used to generate the experiments and figures presented in the tutorial:

**“Understanding PPO Through Simple Experiments: Why Clipping and Learning Rate Matter”**

The code is intended to support **reproducibility and clarity**, rather than performance optimisation or large-scale benchmarking.

---

## Overview

The experiments use the Stable-Baselines3 implementation of Proximal Policy Optimisation (PPO) on the
`Pendulum-v1` environment. Two simple experimental studies are included:

- **Clipping range experiments**: examining how the PPO clipping parameter affects learning stability and speed.
- **Learning rate experiments**: examining how the learning rate influences convergence and variability.

Each experiment is run with multiple random seeds, and evaluation results are averaged across runs.

---

## Environment

The experiments were run with the following setup:

- Python 3.10
- Stable-Baselines3
- Gymnasium
- PyTorch

Install dependencies using:

```bash
pip install -r requirements.txt
```

## Repository structure

```text
RL_PPO_Pendulum_Tutorial/
│
├── figures/                 # Final figures used in the tutorial
│   ├── baseline_eval_curve.png
│   ├── clip_sweep_final.png
│   └── learning_rate_sweep_final.png
│
├── runs/                    # Automatically generated experiment outputs
│
├── scripts/
│   ├── train.py             # Single-run PPO training script (one seed, one setting)
│   ├── train_ppo.py         # Launcher for running experiment sweeps
│   ├── plot_clip_sweep.py   # Plotting script for clip_range experiments
│   ├── plot_lr_sweep.py     # Plotting script for learning_rate experiments
│   └── plot_results.py      # Baseline Plotting
│
├── README.md
└── requirements.txt
```

## Running the experiments

### Clipping range experiments

```bash
python train_ppo.py --experiment clip_range
```

This runs PPO training with different clipping ranges and multiple random seeds.
Each run is saved to a separate subdirectory under runs/, including configuration files and evaluation logs.

### Learning rate experiments

```bash
python train_ppo.py --experiment learning_rate
```

This runs PPO training with different learning rates while keeping other hyperparameters fixed.

## Generating Figures

After running the sweeps, figures can be generated using the plotting scripts:

### Clipping range figure
```bash
python scripts/plot_clip_sweep.py --out figures/clip_sweep_final.png
```

### Learning rate figure
```bash
python scripts/plot_lr_sweep.py --out figures/learning_rate_sweep_final.png
```

Plots will be saved under the `figures/` directory by default.

## Notes on reproducibility

* All runs are fully parameterised and controlled via command-line arguments.

* Each experiment directory includes a config.json file recording all hyperparameters and settings.

* Evaluation is performed using a separate environment and averaged across multiple episodes.

* The code prioritises transparency and interpretability over computational efficiency.

## Disclaimer
This repository accompanies a course tutorial and is provided for educational purposes.
The experiments are intentionally simple and are not intended to represent optimal PPO performance or exhaustive benchmarking.