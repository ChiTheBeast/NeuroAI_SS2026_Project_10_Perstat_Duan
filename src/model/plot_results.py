"""
Visualization Utility
=====================
Contains functions for plotting training metrics, accuracy curves,
and SNN-specific visualizations.
1. Accuracy curves — comparing multiple experiments over time
2. Peak accuracy bar chart — comparing configs side-by-side
3. IM penalty curve — λ·L_IM over epochs (only for spiking_im config)
"""

import matplotlib.pyplot as plt
import os


def plot_accuracy_curve(train_acc_list, test_acc_list, save_path='accuracy_curve.png'):
    """
    Plots training and testing accuracy over epochs and saves the figure.
    """
    epochs = range(1, len(train_acc_list) + 1)

    plt.figure(figsize=(10, 6))
    if train_acc_list:
        plt.plot(epochs, train_acc_list, label='Train Accuracy', marker='o', color='blue')
    if test_acc_list:
        plt.plot(epochs, test_acc_list, label='Validation Accuracy', marker='s', color='orange')

    plt.title('Model Accuracy vs. Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()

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
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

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

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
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