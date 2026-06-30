"""
Visualization Utility
=====================
Contains functions for plotting training metrics, accuracy curves,
and SNN-specific visualizations using matplotlib and snnTorch.

1. Accuracy curves — comparing multiple experiments over time
2. Peak accuracy bar chart — comparing configs side-by-side
3. IM penalty curve — λ·L_IM over epochs (only for spiking_im config)
4. Spike Raster plots — visual proof of network activity (snnTorch)
5. Membrane Traces — visual proof of LIF dynamics (snnTorch)
"""

import matplotlib.pyplot as plt
import os
import snntorch.spikeplot as splt


def plot_accuracy_curve(train_acc_list, val_acc_list, test_acc=None, save_path='accuracy_curve.png'):
    """
    Plots training and validation accuracy over epochs, and adds a horizontal line for final test accuracy.
    """
    epochs = range(1, len(train_acc_list) + 1)

    plt.figure(figsize=(10, 6))
    if train_acc_list:
        plt.plot(epochs, train_acc_list, label='Train Accuracy', marker='o', color='blue', alpha=0.7)
    if val_acc_list:
        plt.plot(epochs, val_acc_list, label='Validation Accuracy', marker='s', color='orange', alpha=0.7)

    # NEW: Plot the final Test Accuracy as a horizontal line
    if test_acc is not None:
        plt.axhline(y=test_acc, color='red', linestyle='--', linewidth=2, label=f'Final Test Acc ({test_acc:.2f}%)')

    plt.title('Model Accuracy vs. Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='lower right') # Moved legend to bottom right so it doesn't block the data

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Accuracy curve saved to: {save_path}")


def plot_experiment_comparison_curves(experiment_dict, metric_name='Validation Accuracy', save_path='experiment_comparison.png'):
    """
    Plots the accuracy curves of 3 different experiments on the same graph.

    Args:
        experiment_dict (dict): Dictionary where keys are experiment names
                                (e.g., 'Non-Spiking', 'Spiking', 'Spiking + IM')
                                and values are lists of accuracy over epochs.
        metric_name (str): Y-axis label.
        save_path (str): File path to save the image.
    """
    plt.figure(figsize=(10, 6))

    # Standard colors for distinct lines
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']

    for i, (exp_name, acc_list) in enumerate(experiment_dict.items()):
        epochs = range(1, len(acc_list) + 1)
        plt.plot(epochs, acc_list, label=exp_name, marker='o', color=colors[i % len(colors)])

    plt.title(f'{metric_name} Comparison Over Time')
    plt.xlabel('Epoch')
    plt.ylabel(f'{metric_name} (%)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Experiment comparison curve saved to: {save_path}")


def plot_peak_accuracy_bar(peak_accuracies, save_path='peak_accuracy_bar.png'):
    """
    Creates a side-by-side bar chart of peak accuracies.

    Args:
        peak_accuracies (dict): Dictionary of format {'Experiment Name': Peak_Acc_Value}
        save_path (str): File path to save the image.
    """
    plt.figure(figsize=(8, 6))

    experiments = list(peak_accuracies.keys())
    accuracies = list(peak_accuracies.values())

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']
    bars = plt.bar(experiments, accuracies, color=colors[:len(experiments)], width=0.6)

    # Add the exact percentage text on top of each bar
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 1, f'{yval:.2f}%', ha='center', va='bottom', fontweight='bold')

    plt.title('Peak Accuracy Comparison')
    plt.ylabel('Accuracy (%)')
    # Pad the top of the Y-axis so the text labels don't get cut off
    plt.ylim(0, max(accuracies) * 1.15)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Peak accuracy bar chart saved to: {save_path}")


def plot_im_penalty_curve(im_loss_list, save_path='im_penalty_curve.png'):
    """
    Plots the IM loss penalty over epochs.
    """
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
    """
    Generates a raster plot showing which neurons fired at what timestep.

    Args:
        spikes (Tensor): Expected shape [Time, Batch, Neurons].
        title (str): Graph title.
        save_path (str): File path.
    """
    # Extract the first sample from the batch and move to CPU
    spikes_sample = spikes[:, 0, :].detach().cpu()

    fig, ax = plt.subplots(figsize=(10, 6))

    # snnTorch raster plot
    splt.raster(spikes_sample, ax, s=1.5, c="black")

    plt.title(title)
    plt.xlabel("Time Step")
    plt.ylabel("Neuron ID")
    plt.grid(True, linestyle='--', alpha=0.4)

    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Spike raster saved to: {save_path}")


def plot_membrane_traces(mems, spikes, num_neurons=3, title="Membrane Potentials", save_path="membrane_traces.png"):
    """
    Plots the continuous membrane voltage of a few selected neurons over time.

    Args:
        mems (Tensor): Expected shape [Time, Batch, Neurons].
        spikes (Tensor): Expected shape [Time, Batch, Neurons].
        num_neurons (int): How many neurons to visualize (stacked vertically).
        title (str): Graph title.
        save_path (str): File path.
    """
    # Extract the first sample in the batch, and isolate just a few neurons
    mem_sample = mems[:, 0, :num_neurons].detach().cpu()
    spk_sample = spikes[:, 0, :num_neurons].detach().cpu()

    fig, axes = plt.subplots(num_neurons, 1, figsize=(10, 2.5 * num_neurons), sharex=True)

    # Handle single-neuron edge case
    if num_neurons == 1:
        axes = [axes]

    # snnTorch traces plot
    splt.traces(mem_sample, spk=spk_sample, dim=(num_neurons, 1), spk_height=1.2, axes=axes)

    plt.suptitle(title, fontsize=14)
    plt.xlabel("Time Step")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Membrane traces saved to: {save_path}")