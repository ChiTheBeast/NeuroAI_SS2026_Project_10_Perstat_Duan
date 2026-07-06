"""
Visualization Utility
=====================
Contains functions for plotting training metrics, accuracy curves,
and SNN-specific visualizations using matplotlib and snnTorch.

1. Accuracy curves — comparing multiple experiments over time
2. Peak accuracy bar chart — comparing configs side-by-side
3. Final test accuracy bar chart — evaluating held-out benchmark performance
4. Convergence speed trajectory — epoch curves with grey uncertainty areas
5. IM penalty curve — λ·L_IM over epochs (only for spiking_im config)
6. Spike Raster & Membrane Traces — visual proof of network activity (snnTorch)
"""

import matplotlib
matplotlib.use('Agg')  # MUST be called before importing pyplot!
import matplotlib.pyplot as plt
import os
import numpy as np
import snntorch.spikeplot as splt


def plot_accuracy_curve(train_acc_list, val_acc_list, test_acc=None, save_path='accuracy_curve.png'):
    """Plots training and validation accuracy over epochs, and adds a horizontal line for final test accuracy."""
    epochs = range(1, len(train_acc_list) + 1)

    plt.figure(figsize=(10, 6))
    if train_acc_list:
        plt.plot(epochs, train_acc_list, label='Train Accuracy', marker='o', color='blue', alpha=0.7)
    if val_acc_list:
        plt.plot(epochs, val_acc_list, label='Validation Accuracy', marker='s', color='orange', alpha=0.7)

    if test_acc is not None:
        plt.axhline(y=test_acc, color='red', linestyle='--', linewidth=2, label=f'Final Test Acc ({test_acc:.2f}%)')

    plt.title('Model Accuracy vs. Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='lower right')

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Accuracy curve saved to: {save_path}")


def plot_experiment_comparison_curves(mean_dict, std_dict, metric_name='Validation Accuracy', save_path='experiment_comparison.png'):
    """Plots the accuracy curves of different experiments on the same graph with colored std dev shading."""
    plt.figure(figsize=(10, 6))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']

    for i, (exp_name, mean_list) in enumerate(mean_dict.items()):
        epochs = range(1, len(mean_list) + 1)
        std_list = std_dict[exp_name]

        plt.plot(epochs, mean_list, label=exp_name, marker='o', color=colors[i % len(colors)])
        lower_bound = np.array(mean_list) - np.array(std_list)
        upper_bound = np.array(mean_list) + np.array(std_list)
        plt.fill_between(epochs, lower_bound, upper_bound, color=colors[i % len(colors)], alpha=0.2)

    plt.title(f'{metric_name} Comparison Over Time (with Std Dev)')
    plt.xlabel('Epoch')
    plt.ylabel(f'{metric_name} (%)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Experiment comparison curve saved to: {save_path}")


def plot_peak_accuracy_bar(peak_means, peak_stds, save_path='peak_accuracy_bar.png'):
    """Creates a side-by-side bar chart of peak validation accuracies with standard deviation error bars."""
    plt.figure(figsize=(8, 6))

    experiments = list(peak_means.keys())
    means = list(peak_means.values())
    stds = [peak_stds[exp] for exp in experiments]

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']
    bars = plt.bar(experiments, means, yerr=stds, capsize=5, color=colors[:len(experiments)], width=0.6)

    for bar, std in zip(bars, stds):
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + std + 1, f'{yval:.2f}%', ha='center', va='bottom', fontweight='bold')

    plt.title('Peak Validation Accuracy Comparison (with Std Dev)')
    plt.ylabel('Accuracy (%)')
    max_height = max([m + s for m, s in zip(means, stds)]) if means else 100
    plt.ylim(0, max_height * 1.15)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Peak accuracy bar chart saved to: {save_path}")


# =====================================================================
# NEW: TEST ACCURACY BAR PLOT & CONVERGENCE SPEED TRAJECTORY
# =====================================================================

def plot_test_accuracy_bar(test_means, test_stds, save_path='test_accuracy_bar.png'):
    """
    Creates a side-by-side bar chart of final held-out Test Accuracies across experiments
    with standard deviation error bars based on seed variations.
    """
    plt.figure(figsize=(8, 6))

    experiments = list(test_means.keys())
    means = list(test_means.values())
    stds = [test_stds[exp] for exp in experiments]

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    bars = plt.bar(experiments, means, yerr=stds, capsize=5, color=colors[:len(experiments)], width=0.6, alpha=0.88)

    for bar, std in zip(bars, stds):
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + std + 1.2, f'{yval:.2f}%\n(±{std:.2f})', ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.title('Final Test Accuracy Comparison (Mean ± Std Dev Over Seeds)')
    plt.ylabel('Test Accuracy (%)')
    max_height = max([m + s for m, s in zip(means, stds)]) if means else 100
    plt.ylim(0, max_height * 1.20)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Test accuracy bar chart saved to: {save_path}")


def plot_convergence_speed_curves(mean_dict, std_dict, target_accuracy=None, save_path='convergence_speed.png'):
    """
    Plots validation accuracy convergence trajectory over epochs comparing experiments.
    Uses grey shaded areas for standard deviation uncertainty across seeds and overlays
    a horizontal convergence benchmark target line.
    """
    plt.figure(figsize=(10, 6))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    for i, (exp_name, mean_list) in enumerate(mean_dict.items()):
        epochs = range(1, len(mean_list) + 1)
        std_list = std_dict[exp_name]

        # Plot solid mean trajectory
        plt.plot(epochs, mean_list, label=f"{exp_name} (Mean)", linewidth=2.2, color=colors[i % len(colors)])

        # Shaded grey area representing standard deviation uncertainty across seeds
        lower_bound = np.array(mean_list) - np.array(std_list)
        upper_bound = np.array(mean_list) + np.array(std_list)
        plt.fill_between(
            epochs, lower_bound, upper_bound, color='grey', alpha=0.18, 
            label="±1 Std Dev Uncertainty" if i == 0 else None
        )

    if target_accuracy is not None:
        plt.axhline(y=target_accuracy, color='black', linestyle='-.', linewidth=1.8, label=f'Target Benchmark ({target_accuracy}%)')

    plt.title('Convergence Speed Trajectory Over Epochs (with Grey Seed Uncertainty)')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy (%)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='lower right')

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Convergence speed plot saved to: {save_path}")


def plot_im_penalty_curve(im_loss_list, save_path='im_penalty_curve.png'):
    """Plots the IM loss penalty over epochs."""
    epochs = range(1, len(im_loss_list) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, im_loss_list, label='IM Penalty (λ·L_IM)', marker='x', color='red')

    plt.title('Information Maximization Penalty Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Penalty Loss')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"IM penalty curve saved to: {save_path}")


# ---------------------------------------------------------
# SNN-SPECIFIC VISUALIZATIONS (snnTorch)
# ---------------------------------------------------------

def plot_spike_raster(spikes, title="Hidden Layer Spike Raster", save_path="spike_raster.png"):
    spikes_sample = spikes[:, 0, :].detach().cpu()
    fig, ax = plt.subplots(figsize=(10, 6))
    splt.raster(spikes_sample, ax, s=1.5, c="black")
    plt.title(title)
    plt.xlabel("Time Step")
    plt.ylabel("Neuron ID")
    plt.grid(True, linestyle='--', alpha=0.4)
    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


def plot_membrane_traces(mems, spikes, num_neurons=3, title="Membrane Potentials", save_path="membrane_traces.png"):
    mem_sample = mems[:, 0, :num_neurons].detach().cpu()
    spk_sample = spikes[:, 0, :num_neurons].detach().cpu()
    fig, axes = plt.subplots(num_neurons, 1, figsize=(10, 2.5 * num_neurons), sharex=True)
    if num_neurons == 1:
        axes = [axes]
    splt.traces(mem_sample, spk=spk_sample, dim=(num_neurons, 1), spk_height=1.2, axes=axes)
    plt.suptitle(title, fontsize=14)
    plt.xlabel("Time Step")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)

