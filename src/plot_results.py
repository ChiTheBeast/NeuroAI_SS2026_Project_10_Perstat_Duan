"""
Plot training results from randman_results.json and/or shd_results.json.

Produces three figures per dataset (as laid out in TRAINING_PLAN.md):
  1. Accuracy curves  — val accuracy mean ± std across seeds, per config
  2. Peak accuracy bar chart — comparing configs side-by-side
  3. IM penalty curve — λ·L_IM over epochs (only for spiking_im config)

Usage:
    python -m src.plot_results                   # auto-detect available results
    python -m src.plot_results --dataset randman
    python -m src.plot_results --dataset shd
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "./results"
PLOTS_DIR   = "./results/plots"

CONFIG_LABELS = {
    "spiking_ce":     "Spiking CE",
    "spiking_im":     "Spiking CE + IM-Loss",
    "non_spiking_ce": "Non-Spiking CE",
}
CONFIG_COLORS = {
    "spiking_ce":     "#2196F3",   # blue
    "spiking_im":     "#FF9800",   # orange
    "non_spiking_ce": "#4CAF50",   # green
}


def _load(dataset: str) -> dict:
    path = os.path.join(RESULTS_DIR, f"{dataset}_results.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No results file found: {path}")
    with open(path) as f:
        return json.load(f)


def _gather(data: dict, key: str):
    """Return (configs, means, stds) for a scalar history key or 'peak'."""
    configs, means, stds = [], [], []
    for config, cdata in data.items():
        seeds = [v for k, v in cdata.items() if k.startswith("seed_")]
        if key == "peak":
            vals = [s["peak_val_accuracy"] for s in seeds]
        else:
            # stack histories across seeds: [n_seeds, n_epochs]
            arrs = np.array([s["history"][key] for s in seeds])
            means.append(arrs.mean(axis=0))
            stds.append(arrs.std(axis=0))
            configs.append(config)
            continue
        configs.append(config)
        means.append(float(np.mean(vals)))
        stds.append(float(np.std(vals)))
    return configs, means, stds


def plot_accuracy_curves(data: dict, dataset: str, out_dir: str):
    """Figure 1 — validation accuracy mean ± std per config."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for config, cdata in data.items():
        seeds = [v for k, v in cdata.items() if k.startswith("seed_")]
        arrs  = np.array([s["history"]["val_acc"] for s in seeds])  # [n_seeds, T]
        mean  = arrs.mean(axis=0)
        std   = arrs.std(axis=0)
        epochs = np.arange(1, len(mean) + 1)
        label  = CONFIG_LABELS.get(config, config)
        color  = CONFIG_COLORS.get(config, None)

        ax.plot(epochs, mean, label=label, color=color, linewidth=2)
        ax.fill_between(epochs, mean - std, mean + std, alpha=0.2, color=color)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title(f"{dataset.upper()} — Validation Accuracy (mean ± std, {len(seeds)} seeds)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)

    path = os.path.join(out_dir, f"{dataset}_accuracy_curves.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_peak_accuracy_bar(data: dict, dataset: str, out_dir: str):
    """Figure 2 — peak val accuracy bar chart per config."""
    configs, means, stds = _gather(data, "peak")

    labels = [CONFIG_LABELS.get(c, c) for c in configs]
    colors = [CONFIG_COLORS.get(c, "#999") for c in configs]
    x = np.arange(len(configs))

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(x, means, yerr=stds, capsize=6, color=colors, width=0.5,
                  error_kw=dict(elinewidth=1.5, capthick=1.5))

    for bar, mean, std in zip(bars, means, stds):
        label = f"{mean:.1f}%" + (f"\n±{std:.1f}%" if std > 0 else "")
        ax.text(bar.get_x() + bar.get_width() / 2, mean + max(std, 1) + 1,
                label, ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Peak Validation Accuracy (%)")
    ax.set_title(f"{dataset.upper()} — Peak Accuracy Comparison")
    ax.set_ylim(0, 115)
    ax.grid(True, axis="y", alpha=0.3)

    path = os.path.join(out_dir, f"{dataset}_peak_accuracy_bar.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_im_penalty(data: dict, dataset: str, out_dir: str):
    """Figure 3 — IM penalty (λ·L_IM) over epochs for spiking_im config."""
    if "spiking_im" not in data:
        print(f"  [skip] No spiking_im config in {dataset} results — skipping IM penalty plot.")
        return

    cdata  = data["spiking_im"]
    seeds  = [v for k, v in cdata.items() if k.startswith("seed_")]
    arrs   = np.array([s["history"]["im_penalty"] for s in seeds])
    mean   = arrs.mean(axis=0)
    std    = arrs.std(axis=0)
    epochs = np.arange(1, len(mean) + 1)
    color  = CONFIG_COLORS["spiking_im"]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, mean, color=color, linewidth=2, label="IM penalty (λ·L_IM)")
    ax.fill_between(epochs, mean - std, mean + std, alpha=0.2, color=color)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("IM Penalty Value")
    ax.set_title(f"{dataset.upper()} — Information Maximization Penalty over Training")
    ax.legend()
    ax.grid(True, alpha=0.3)

    path = os.path.join(out_dir, f"{dataset}_im_penalty.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_train_vs_val(data: dict, dataset: str, out_dir: str):
    """Bonus — train vs val accuracy to check for overfitting."""
    n_configs = len(data)
    fig, axes = plt.subplots(1, n_configs, figsize=(5 * n_configs, 4), sharey=True)
    if n_configs == 1:
        axes = [axes]

    for ax, (config, cdata) in zip(axes, data.items()):
        seeds  = [v for k, v in cdata.items() if k.startswith("seed_")]
        epochs = np.arange(1, len(seeds[0]["history"]["val_acc"]) + 1)
        color  = CONFIG_COLORS.get(config, None)

        tr_arr  = np.array([s["history"]["train_acc"] for s in seeds])
        val_arr = np.array([s["history"]["val_acc"]   for s in seeds])

        ax.plot(epochs, tr_arr.mean(0),  label="Train", color=color, linewidth=2)
        ax.plot(epochs, val_arr.mean(0), label="Val",   color=color, linewidth=2, linestyle="--")
        ax.fill_between(epochs, val_arr.mean(0) - val_arr.std(0),
                        val_arr.mean(0) + val_arr.std(0), alpha=0.15, color=color)
        ax.set_title(CONFIG_LABELS.get(config, config))
        ax.set_xlabel("Epoch")
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

    axes[0].set_ylabel("Accuracy (%)")
    fig.suptitle(f"{dataset.upper()} — Train vs. Validation Accuracy", fontsize=13)

    path = os.path.join(out_dir, f"{dataset}_train_vs_val.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_dataset(dataset: str):
    data    = _load(dataset)
    out_dir = PLOTS_DIR
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n--- {dataset.upper()} plots ---")
    print(f"  Configs present: {list(data.keys())}")

    plot_accuracy_curves(data, dataset, out_dir)
    plot_peak_accuracy_bar(data, dataset, out_dir)
    plot_im_penalty(data, dataset, out_dir)
    plot_train_vs_val(data, dataset, out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["randman", "shd", "both"], default="both")
    args = parser.parse_args()

    datasets = ["randman", "shd"] if args.dataset == "both" else [args.dataset]
    for ds in datasets:
        try:
            plot_dataset(ds)
        except FileNotFoundError as e:
            print(f"  Skipping {ds}: {e}")

    print("\nDone. Plots saved to ./results/plots/")
