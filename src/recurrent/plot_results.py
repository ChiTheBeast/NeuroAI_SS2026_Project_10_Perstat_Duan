# """
# Visualization Utility
# =====================
# Contains functions for plotting training metrics, accuracy curves,
# and SNN-specific visualizations using matplotlib and snnTorch.

# 1. Accuracy curves — comparing multiple experiments over time
# 2. Peak accuracy bar chart — comparing configs side-by-side
# 3. Final test accuracy bar chart — evaluating held-out benchmark performance
# 4. Convergence speed trajectory — epoch curves with grey uncertainty areas
# 5. IM penalty curve — λ·L_IM over epochs (only for spiking_im config)
# 6. Spike Raster & Membrane Traces — visual proof of network activity (snnTorch)
# """

# import matplotlib
# matplotlib.use('Agg')  # MUST be called before importing pyplot!
# import matplotlib.pyplot as plt
# import os
# import numpy as np
# import snntorch.spikeplot as splt


# def plot_accuracy_curve(train_acc_list, val_acc_list, test_acc=None, save_path='accuracy_curve.png'):
#     """Plots training and validation accuracy over epochs, and adds a horizontal line for final test accuracy."""
#     epochs = range(1, len(train_acc_list) + 1)

#     plt.figure(figsize=(10, 6))
#     if train_acc_list:
#         plt.plot(epochs, train_acc_list, label='Train Accuracy', marker='o', color='blue', alpha=0.7)
#     if val_acc_list:
#         plt.plot(epochs, val_acc_list, label='Validation Accuracy', marker='s', color='orange', alpha=0.7)

#     if test_acc is not None:
#         plt.axhline(y=test_acc, color='red', linestyle='--', linewidth=2, label=f'Final Test Acc ({test_acc:.2f}%)')

#     plt.title('Model Accuracy vs. Epochs')
#     plt.xlabel('Epoch')
#     plt.ylabel('Accuracy (%)')
#     plt.grid(True, linestyle='--', alpha=0.7)
#     plt.legend(loc='lower right')

#     os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
#     plt.savefig(save_path, bbox_inches='tight')
#     plt.close()
#     print(f"Accuracy curve saved to: {save_path}")


# def plot_experiment_comparison_curves(mean_dict, std_dict, metric_name='Validation Accuracy', save_path='experiment_comparison.png'):
#     """Plots the accuracy curves of different experiments on the same graph with colored std dev shading."""
#     plt.figure(figsize=(10, 6))
#     colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']

#     for i, (exp_name, mean_list) in enumerate(mean_dict.items()):
#         epochs = range(1, len(mean_list) + 1)
#         std_list = std_dict[exp_name]

#         plt.plot(epochs, mean_list, label=exp_name, marker='o', color=colors[i % len(colors)])
#         lower_bound = np.array(mean_list) - np.array(std_list)
#         upper_bound = np.array(mean_list) + np.array(std_list)
#         plt.fill_between(epochs, lower_bound, upper_bound, color=colors[i % len(colors)], alpha=0.2)

#     plt.title(f'{metric_name} Comparison Over Time (with Std Dev)')
#     plt.xlabel('Epoch')
#     plt.ylabel(f'{metric_name} (%)')
#     plt.grid(True, linestyle='--', alpha=0.7)
#     plt.legend()

#     os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
#     plt.savefig(save_path, bbox_inches='tight')
#     plt.close()
#     print(f"Experiment comparison curve saved to: {save_path}")


# def plot_peak_accuracy_bar(peak_means, peak_stds, save_path='peak_accuracy_bar.png'):
#     """Creates a side-by-side bar chart of peak validation accuracies with standard deviation error bars."""
#     plt.figure(figsize=(8, 6))

#     experiments = list(peak_means.keys())
#     means = list(peak_means.values())
#     stds = [peak_stds[exp] for exp in experiments]

#     colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']
#     bars = plt.bar(experiments, means, yerr=stds, capsize=5, color=colors[:len(experiments)], width=0.6)

#     for bar, std in zip(bars, stds):
#         yval = bar.get_height()
#         plt.text(bar.get_x() + bar.get_width()/2.0, yval + std + 1, f'{yval:.2f}%', ha='center', va='bottom', fontweight='bold')

#     plt.title('Peak Validation Accuracy Comparison (with Std Dev)')
#     plt.ylabel('Accuracy (%)')
#     max_height = max([m + s for m, s in zip(means, stds)]) if means else 100
#     plt.ylim(0, max_height * 1.15)
#     plt.grid(axis='y', linestyle='--', alpha=0.7)

#     os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
#     plt.savefig(save_path, bbox_inches='tight')
#     plt.close()
#     print(f"Peak accuracy bar chart saved to: {save_path}")


# # =====================================================================
# # NEW: TEST ACCURACY BAR PLOT & CONVERGENCE SPEED TRAJECTORY
# # =====================================================================

# def plot_test_accuracy_bar(test_means, test_stds, save_path='test_accuracy_bar.png'):
#     """
#     Creates a side-by-side bar chart of final held-out Test Accuracies across experiments
#     with standard deviation error bars based on seed variations.
#     """
#     plt.figure(figsize=(8, 6))

#     experiments = list(test_means.keys())
#     means = list(test_means.values())
#     stds = [test_stds[exp] for exp in experiments]

#     colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
#     bars = plt.bar(experiments, means, yerr=stds, capsize=5, color=colors[:len(experiments)], width=0.6, alpha=0.88)

#     for bar, std in zip(bars, stds):
#         yval = bar.get_height()
#         plt.text(bar.get_x() + bar.get_width()/2.0, yval + std + 1.2, f'{yval:.2f}%\n(±{std:.2f})', ha='center', va='bottom', fontsize=9, fontweight='bold')

#     plt.title('Final Test Accuracy Comparison (Mean ± Std Dev Over Seeds)')
#     plt.ylabel('Test Accuracy (%)')
#     max_height = max([m + s for m, s in zip(means, stds)]) if means else 100
#     plt.ylim(0, max_height * 1.20)
#     plt.grid(axis='y', linestyle='--', alpha=0.7)

#     os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
#     plt.savefig(save_path, bbox_inches='tight')
#     plt.close()
#     print(f"Test accuracy bar chart saved to: {save_path}")


# def plot_convergence_speed_curves(mean_dict, std_dict, target_accuracy=None, save_path='convergence_speed.png'):
#     """
#     Plots validation accuracy convergence trajectory over epochs comparing experiments.
#     Uses grey shaded areas for standard deviation uncertainty across seeds and overlays
#     a horizontal convergence benchmark target line.
#     """
#     plt.figure(figsize=(10, 6))
#     colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

#     for i, (exp_name, mean_list) in enumerate(mean_dict.items()):
#         epochs = range(1, len(mean_list) + 1)
#         std_list = std_dict[exp_name]

#         # Plot solid mean trajectory
#         plt.plot(epochs, mean_list, label=f"{exp_name} (Mean)", linewidth=2.2, color=colors[i % len(colors)])

#         # Shaded grey area representing standard deviation uncertainty across seeds
#         lower_bound = np.array(mean_list) - np.array(std_list)
#         upper_bound = np.array(mean_list) + np.array(std_list)
#         plt.fill_between(
#             epochs, lower_bound, upper_bound, color='grey', alpha=0.18, 
#             label="±1 Std Dev Uncertainty" if i == 0 else None
#         )

#     if target_accuracy is not None:
#         plt.axhline(y=target_accuracy, color='black', linestyle='-.', linewidth=1.8, label=f'Target Benchmark ({target_accuracy}%)')

#     plt.title('Convergence Speed Trajectory Over Epochs (with Grey Seed Uncertainty)')
#     plt.xlabel('Epoch')
#     plt.ylabel('Validation Accuracy (%)')
#     plt.grid(True, linestyle='--', alpha=0.6)
#     plt.legend(loc='lower right')

#     os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
#     plt.savefig(save_path, bbox_inches='tight')
#     plt.close()
#     print(f"Convergence speed plot saved to: {save_path}")


# def plot_im_penalty_curve(im_loss_list, save_path='im_penalty_curve.png'):
#     """Plots the IM loss penalty over epochs."""
#     epochs = range(1, len(im_loss_list) + 1)

#     plt.figure(figsize=(10, 6))
#     plt.plot(epochs, im_loss_list, label='IM Penalty (λ·L_IM)', marker='x', color='red')

#     plt.title('Information Maximization Penalty Over Epochs')
#     plt.xlabel('Epoch')
#     plt.ylabel('Penalty Loss')
#     plt.grid(True, linestyle='--', alpha=0.7)
#     plt.legend()

#     os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
#     plt.savefig(save_path, bbox_inches='tight')
#     plt.close()
#     print(f"IM penalty curve saved to: {save_path}")


# # ---------------------------------------------------------
# # SNN-SPECIFIC VISUALIZATIONS (snnTorch)
# # ---------------------------------------------------------

# def plot_spike_raster(spikes, title="Hidden Layer Spike Raster", save_path="spike_raster.png"):
#     spikes_sample = spikes[:, 0, :].detach().cpu()
#     fig, ax = plt.subplots(figsize=(10, 6))
#     splt.raster(spikes_sample, ax, s=1.5, c="black")
#     plt.title(title)
#     plt.xlabel("Time Step")
#     plt.ylabel("Neuron ID")
#     plt.grid(True, linestyle='--', alpha=0.4)
#     os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
#     plt.savefig(save_path, bbox_inches='tight')
#     plt.close(fig)


# def plot_membrane_traces(mems, spikes, num_neurons=3, title="Membrane Potentials", save_path="membrane_traces.png"):
#     mem_sample = mems[:, 0, :num_neurons].detach().cpu()
#     spk_sample = spikes[:, 0, :num_neurons].detach().cpu()
#     fig, axes = plt.subplots(num_neurons, 1, figsize=(10, 2.5 * num_neurons), sharex=True)
#     if num_neurons == 1:
#         axes = [axes]
#     splt.traces(mem_sample, spk=spk_sample, dim=(num_neurons, 1), spk_height=1.2, axes=axes)
#     plt.suptitle(title, fontsize=14)
#     plt.xlabel("Time Step")
#     plt.tight_layout()
#     os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
#     plt.savefig(save_path, bbox_inches='tight')
#     plt.close(fig)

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
import json
import glob
import re


# =====================================================================
# HELPER: DYNAMIC COLOR PALETTE
# =====================================================================
def pad_to_max_length(histories):
    """Pads shorter histories (from early stopping) with their last value."""
    if not histories or len(histories) == 0 or len(histories[0]) == 0: 
        return np.array([])
    max_len = max(len(h) for h in histories)
    padded = []
    for h in histories:
        padded.append(h + [h[-1]] * (max_len - len(h)))
    return np.array(padded)

def _get_colors(experiments):
    """Dynamically maps colors based on the experiment name."""
    colors = []
    
    for exp in experiments:
        if 'Non-Spiking' in exp:
            colors.append('#7f8c8d')  # Gray
        elif 'Spiking' in exp and 'IM' not in exp:
            colors.append('#ff5100')  # Orange/Red
        elif 'IM' in exp:
            # Assign explicit colors based on the lambda value in the name
            if '0.1' in exp:
                colors.append('#58b0f8')  # Light Blue
            elif '2.0' in exp:
                colors.append('#0046A2')  # Dark Blue
            else:
                colors.append('#27ae60')  # Fallback Green for any other lambda
        else:
            colors.append('#9b59b6')  # Fallback purple
            
    return colors

# =====================================================================
# LINE CURVES (CONVERGENCE & DIAGNOSTICS)
# =====================================================================
def plot_convergence_curves(data, save_dir='results_recurrent/'):
    """Plots validation accuracy convergence trajectory over epochs with shaded variance."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    experiments = list(data.keys())
    colors = _get_colors(experiments)
    
    for i, exp_name in enumerate(experiments):
        if not data[exp_name].get("val_acc"): continue
            
        padded_history = pad_to_max_length(data[exp_name]["val_acc"])
        epochs = np.arange(1, padded_history.shape[1] + 1)
        
        mean_acc = np.mean(padded_history, axis=0)
        std_acc = np.std(padded_history, axis=0)
        
        linestyle = '--' if 'Non-Spiking' in exp_name else '-'

        display_label = exp_name.replace("L=", "λ=")
        
        ax.plot(epochs, mean_acc, label=display_label, color=colors[i], linestyle=linestyle, linewidth=2.5)
        ax.fill_between(epochs, mean_acc - std_acc, mean_acc + std_acc, color=colors[i], alpha=0.15)

    ax.set_title('SHD RSNN \n Validation Accuracy Convergence (Mean ± Std Dev)', fontsize=22, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=14, fontweight='bold')
    ax.set_ylabel('Validation Accuracy (%)', fontsize=20, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(fontsize=11, loc='lower right')
    ax.axhline(y=70.0, color='red', linestyle=':', linewidth=2, label='Convergence Target (70%)')

    
    plt.tight_layout()
    save_path = os.path.join(save_dir, "plot_2_convergence.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[PLOT] Saved: {save_path}")

# =====================================================================
# DIAGNOSTICS (2x2 GRID)
# =====================================================================

# def plot_diagnostics_over_epochs(data, save_dir='results_recurrent/'):
#     """3-Panel Graph: Plots Firing Rate, Train Loss, and IM-Penalty (or Entropy/Dead Neurons if tracked)."""
#     fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    
#     experiments = list(data.keys())
#     colors = _get_colors(experiments)
    
#     for i, exp_name in enumerate(experiments):
#         if not data[exp_name].get("spike_rate"): continue
            
#         # 1. Firing Rate (Convert 0-1 spike rate to percentage)
#         padded_sr = pad_to_max_length(data[exp_name]["spike_rate"])
#         firing_rate = padded_sr * 100.0  
#         epochs = np.arange(1, firing_rate.shape[1] + 1)
        
#         mean_fr = np.mean(firing_rate, axis=0)
#         std_fr = np.std(firing_rate, axis=0)
        
#         linestyle = '--' if 'Non-Spiking' in exp_name else '-'
#         ax1.plot(epochs, mean_fr, label=exp_name, color=colors[i], linestyle=linestyle, linewidth=2)
#         ax1.fill_between(epochs, mean_fr - std_fr, mean_fr + std_fr, color=colors[i], alpha=0.15)
        
#         # 2. Panel 2: Try Entropy first, fallback to Train Loss
#         if data[exp_name].get("entropy"):
#             padded_ent = pad_to_max_length(data[exp_name]["entropy"])
#             mean_p2, std_p2 = np.mean(padded_ent, axis=0), np.std(padded_ent, axis=0)
#             y2_label = 'Shannon Entropy'
#         else:
#             padded_loss = pad_to_max_length(data[exp_name]["train_loss"])
#             mean_p2, std_p2 = np.mean(padded_loss, axis=0), np.std(padded_loss, axis=0)
#             y2_label = 'Train Loss'
            
#         ax2.plot(epochs, mean_p2, color=colors[i], linestyle=linestyle, linewidth=2)
#         ax2.fill_between(epochs, mean_p2 - std_p2, mean_p2 + std_p2, color=colors[i], alpha=0.15)

#         # 3. Panel 3: Try Dead Neurons first, fallback to IM Penalty
#         if data[exp_name].get("dead_neurons"):
#             padded_dead = pad_to_max_length(data[exp_name]["dead_neurons"])
#             mean_p3, std_p3 = np.mean(padded_dead, axis=0), np.std(padded_dead, axis=0)
#             y3_label = 'Dead Neurons (%)'
#         else:
#             padded_reg = pad_to_max_length(data[exp_name].get("reg_loss", []))
#             if padded_reg.size > 0:
#                 mean_p3, std_p3 = np.mean(padded_reg, axis=0), np.std(padded_reg, axis=0)
#             else:
#                 mean_p3, std_p3 = np.zeros_like(epochs), np.zeros_like(epochs)
#             y3_label = 'IM Penalty (λ·L_IM)'

#         ax3.plot(epochs, mean_p3, color=colors[i], linestyle=linestyle, linewidth=2)
#         ax3.fill_between(epochs, mean_p3 - std_p3, mean_p3 + std_p3, color=colors[i], alpha=0.15)

#     ax1.set_ylabel('Avg Firing Rate (%)', fontweight='bold')
#     ax1.set_title('Network Diagnostics (Mean ± Std Dev)', fontsize=14, fontweight='bold')
#     ax1.grid(True, linestyle='--', alpha=0.4)
#     ax1.legend(loc='upper right', fontsize=10)
    
#     ax2.set_ylabel(y2_label, fontweight='bold')
#     ax2.grid(True, linestyle='--', alpha=0.4)
    
#     ax3.set_ylabel(y3_label, fontweight='bold')
#     ax3.set_xlabel('Epoch', fontsize=12)
#     ax3.grid(True, linestyle='--', alpha=0.4)
    
#     plt.tight_layout()
#     save_path = os.path.join(save_dir, "plot_3_diagnostics.png")
#     os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
#     plt.savefig(save_path, dpi=300)
#     plt.close()
#     print(f"[PLOT] Saved: {save_path}")

def plot_diagnostics_over_epochs(data, save_dir='results_recurrent/'):
    """2x2 Grid: Plots Firing Rate, Shannon Entropy, Dead Neurons, and Train Loss."""
    fig, axs = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    # ax1, ax2, ax3, ax4 = axs.flatten()
    ax1, ax2 = axs.flatten()
    
    experiments = list(data.keys())
    colors = _get_colors(experiments)
    
    for i, exp_name in enumerate(experiments):
        linestyle = '--' if 'Non-Spiking' in exp_name else '-'
        
        # 1. Firing Rate (Convert 0-1 spike rate to percentage)
        if data[exp_name].get("spike_rate"):
            padded_sr = pad_to_max_length(data[exp_name]["spike_rate"])
            # If sparsity is logged instead, change to: firing_rate = 100.0 - padded_sr
            firing_rate = padded_sr * 100.0 if np.max(padded_sr) <= 1.0 else 100.0 - padded_sr
            epochs = np.arange(1, firing_rate.shape[1] + 1)
            mean_fr, std_fr = np.mean(firing_rate, axis=0), np.std(firing_rate, axis=0)
            ax1.plot(epochs, mean_fr, label=exp_name, color=colors[i], linestyle=linestyle, linewidth=2)
            ax1.fill_between(epochs, mean_fr - std_fr, mean_fr + std_fr, color=colors[i], alpha=0.15)
        
        # # 2. Shannon Entropy
        # if data[exp_name].get("entropy") and len(data[exp_name]["entropy"]) > 0:
        #     padded_ent = pad_to_max_length(data[exp_name]["entropy"])
        #     mean_ent, std_ent = np.mean(padded_ent, axis=0), np.std(padded_ent, axis=0)
        #     ax2.plot(epochs, mean_ent, color=colors[i], linestyle=linestyle, linewidth=2)
        #     ax2.fill_between(epochs, mean_ent - std_ent, mean_ent + std_ent, color=colors[i], alpha=0.15)

        # # 3. Dead Neurons
        # if data[exp_name].get("dead_neurons") and len(data[exp_name]["dead_neurons"]) > 0:
        #     padded_dead = pad_to_max_length(data[exp_name]["dead_neurons"])
        #     mean_dead, std_dead = np.mean(padded_dead, axis=0), np.std(padded_dead, axis=0)
        #     ax3.plot(epochs, mean_dead, color=colors[i], linestyle=linestyle, linewidth=2)
        #     ax3.fill_between(epochs, mean_dead - std_dead, mean_dead + std_dead, color=colors[i], alpha=0.15)

        # 4. Train Loss
        if data[exp_name].get("train_loss"):
            padded_loss = pad_to_max_length(data[exp_name]["train_loss"])
            mean_loss, std_loss = np.mean(padded_loss, axis=0), np.std(padded_loss, axis=0)
            ax2.plot(epochs, mean_loss, color=colors[i], linestyle=linestyle, linewidth=2)
            ax2.fill_between(epochs, mean_loss - std_loss, mean_loss + std_loss, color=colors[i], alpha=0.15)

    # Styling ax1 (Firing Rate)
    ax1.set_ylabel('Avg Firing Rate (%)', fontweight='bold', fontsize=20)
    ax1.set_title('SHD RSNN Network Diagnostics (Mean ± Std Dev)', fontsize=22, fontweight='bold', loc='left')
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.legend(loc='lower right', fontsize=14)
    
    # # Styling ax2 (Entropy)
    # ax2.set_ylabel('Shannon Entropy', fontweight='bold', fontsize=16)
    # ax2.grid(True, linestyle='--', alpha=0.4)
    # if not any(data[exp].get("entropy") for exp in experiments):
    #     ax2.text(0.5, 0.5, "No Entropy Data Logged", ha='center', va='center', fontsize=16, transform=ax2.transAxes)
    
    # # Styling ax3 (Dead Neurons)
    # ax3.set_ylabel('Dead Neurons (%)', fontweight='bold', fontsize=16)
    # ax3.set_xlabel('Epoch', fontsize=14, fontweight='bold')
    # ax3.grid(True, linestyle='--', alpha=0.4)
    # if not any(data[exp].get("dead_neurons") for exp in experiments):
    #     ax3.text(0.5, 0.5, "No Dead Neuron Data Logged", ha='center', va='center', fontsize=16, transform=ax3.transAxes)

    # Styling ax4 (Train Loss)
    ax2.set_ylabel('Train Loss', fontweight='bold', fontsize=20)
    ax2.set_xlabel('Epoch', fontsize=14, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.4)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, "plot_diagnostics.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[PLOT] Saved: {save_path}")

# =====================================================================
# BAR CHARTS
# =====================================================================
# def plot_test_accuracy_bar(test_means, test_stds, save_path='test_accuracy_bar.png'):
#     plt.figure(figsize=(10, 6))

#     experiments = list(test_means.keys())
#     means = list(test_means.values())
#     stds = [test_stds[exp] for exp in experiments]
#     colors = _get_colors(experiments)

#     bars = plt.bar(experiments, means, yerr=stds, capsize=6, color=colors, alpha=0.85, edgecolor='black', width=0.6)

#     for bar, std in zip(bars, stds):
#         yval = bar.get_height()
#         plt.text(bar.get_x() + bar.get_width()/2.0, yval + std + 1.2, f'{yval:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

#     plt.title('Final Test Accuracy Comparison (Mean ± Std Dev)', fontsize=14, fontweight='bold')
#     plt.ylabel('Test Accuracy (%)', fontsize=12, fontweight='bold')
    
#     max_height = max([m + s for m, s in zip(means, stds)]) if means else 100
#     plt.ylim(0, max_height * 1.15)
#     plt.xticks(rotation=15, ha='center', fontsize=11)
#     plt.grid(axis='y', linestyle='--', alpha=0.5)

#     os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
#     plt.tight_layout()
#     plt.savefig(save_path, dpi=300, bbox_inches='tight')
#     plt.close()
#     print(f"[PLOT] Saved: {save_path}")
def plot_grouped_accuracy_bar(data, save_dir='results_recurrent/'):
    """Plot 3 Grouped Bars comparing Train, Val, and Test accuracies."""
    labels = []
    train_means, train_stds = [], []
    val_means, val_stds = [], []
    test_means, test_stds = [], []
    
    experiments = list(data.keys())

    def custom_sort(exp_name):
        if 'Non-Spiking' in exp_name:
            return (0, 0.0)  # Group 0: Non-Spiking
        elif 'IM' not in exp_name:
            return (1, 0.0)  # Group 1: Spiking Baseline
        else:
            # Group 2: IM-Loss (Extract the lambda number so they sort correctly)
            match = re.search(r'L=([0-9\.]+)', exp_name)
            lam_val = float(match.group(1)) if match else 999.0
            return (2, lam_val)
            
    experiments.sort(key=custom_sort)
    # ---------------------------------
    
    for exp_name in experiments:
        display_name = exp_name.replace("L=", "λ=")
        labels.append(display_name)
        
        # Train accuracy: extract the final logged training epoch for each seed
        if data[exp_name].get("train_acc"):
            t_accs = [h[-1] for h in data[exp_name]["train_acc"]]
            train_means.append(np.mean(t_accs))
            train_stds.append(np.std(t_accs))
        else:
            train_means.append(0); train_stds.append(0)
            
        # Val accuracy: extract peak validation for each seed
        if data[exp_name].get("val_acc"):
            v_accs = [max(h) for h in data[exp_name]["val_acc"]]
            val_means.append(np.mean(v_accs))
            val_stds.append(np.std(v_accs))
        else:
            val_means.append(0); val_stds.append(0)
            
        # Test accuracy
        if data[exp_name].get("test_acc"):
            test_means.append(np.mean(data[exp_name]["test_acc"]))
            test_stds.append(np.std(data[exp_name]["test_acc"]))
        else:
            test_means.append(0); test_stds.append(0)

    # Plotting Mechanics
    x = np.arange(len(labels))
    width = 0.25  
    fig, ax = plt.subplots(figsize=(14, 8))

    bars_train = ax.bar(x - width, train_means, width, yerr=train_stds, capsize=4, label='Train Acc', color='#003366', alpha=0.9, edgecolor='black')
    bars_val = ax.bar(x, val_means, width, yerr=val_stds, capsize=4, label='Val Acc', color='#4A90E2', alpha=0.9, edgecolor='black')
    bars_test = ax.bar(x + width, test_means, width, yerr=test_stds, capsize=4, label='Test Acc', color='#ADD8E6', alpha=0.9, edgecolor='black')
    
    ax.set_ylabel('Accuracy (%)', fontsize=20, fontweight='bold')
    ax.set_title('SHD RSNN Accuracy (Mean ± Std Dev)', fontsize=22, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='center', fontsize=14, fontweight='bold')
    ax.legend(fontsize=15, loc='upper right')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    
    for bars, stds in zip([bars_train, bars_val, bars_test], [train_stds, val_stds, test_stds]):
        for bar, std in zip(bars, stds):
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2.0, height + std + 1.5, 
                        f"{height:.1f}%", ha='center', va='bottom', fontweight='bold', fontsize=10, rotation=0)

    max_val = max(max(train_means) + max(train_stds), max(val_means) + max(val_stds), max(test_means) + max(test_stds)) if train_means else 100
    ax.set_ylim(0, max_val + 20)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, "plot_grouped_accuracies.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[PLOT] Saved: {save_path}")


# def plot_test_accuracy_bar(test_means, test_stds, save_path='test_accuracy_bar.png'):
#     fig, ax = plt.subplots(figsize=(14, 8))

#     experiments = list(test_means.keys())
#     means = list(test_means.values())
#     stds = [test_stds[exp] for exp in experiments]
#     colors = _get_colors(experiments)

#     bars = ax.bar(experiments, means, yerr=stds, capsize=6, color=colors, alpha=0.85, edgecolor='black', width=0.6)

#     for bar, std in zip(bars, stds):
#         yval = bar.get_height()
#         ax.text(bar.get_x() + bar.get_width()/2.0, yval + std + 1.2, f'{yval:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

#     ax.set_ylabel('Test Accuracy (%)', fontsize=20, fontweight='bold')
#     ax.set_title('Test Accuracy Comparison Over Random Seeds (Mean ± Std Dev)', fontsize=22, fontweight='bold')
#     ax.grid(axis='y', linestyle='--', alpha=0.5)
    
#     max_height = max([m + s for m, s in zip(means, stds)]) if means else 100
#     ax.set_ylim(0, max_height + 15)
#     plt.xticks(rotation=15, ha='center', fontsize=14, fontweight='bold')

#     os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
#     plt.tight_layout()
#     plt.savefig(save_path, dpi=300, bbox_inches='tight')
#     plt.close()
#     print(f"[PLOT] Saved: {save_path}")

# =====================================================================
# STANDALONE EXECUTION BLOCK
# =====================================================================
# if __name__ == "__main__":
#     """
#     Runs independently from main.py. 
#     It searches for the Master JSON for bar charts, AND parses all individual seed 
#     JSON files to reconstruct the history arrays for the Convergence & Diagnostic curves.
#     """
#     try:
#         results_dir = 'results_recurrent'
#         print("\n[INFO] Starting Standalone Plotting Generation...")

#         # 1. GENERATE BAR CHARTS (From Master JSON)
#         list_of_master_files = glob.glob(os.path.join(results_dir, '*master_experiment_results*.json'))
#         if list_of_master_files:
#             latest_master = max(list_of_master_files, key=os.path.getctime)
#             print(f"[INFO] Loading master data from: {latest_master}")
            
#             with open(latest_master, 'r') as f:
#                 master_data = json.load(f)

#             experiments = []
#             test_means, test_stds = [], []

#             for config_key, stats in master_data.items():
#                 exp_name = config_key.split("_", 1)[1] if "_" in config_key else config_key
#                 experiments.append(exp_name)
#                 test_means.append(stats['mean_test_acc'])
#                 test_stds.append(stats['std_test_acc'])

#             test_mean_dict = dict(zip(experiments, test_means))
#             test_std_dict = dict(zip(experiments, test_stds))

#             plot_test_accuracy_bar(test_mean_dict, test_std_dict, save_path=os.path.join(results_dir, 'plot_1_test_accuracy.png'))
#         else:
#             print("[WARNING] No master JSON found for bar charts.")

#         # 2. GENERATE TIME-SERIES CURVES (From Individual Seed JSONs)
#         seed_files = glob.glob(os.path.join(results_dir, 'best_model_*.json'))
#         if seed_files:
#             grouped_history_data = {}
            
#             for file in seed_files:
#                 # Extract the experiment name from the filename
#                 # Example: best_model_L1_Spiking+IM(L=2.0)_seed3129.json -> Spiking+IM(L=2.0)
#                 match = re.search(r'best_model_L\d+_(.*?)_seed', os.path.basename(file))
#                 if not match: continue
                
#                 exp_name = match.group(1)
                
#                 # Add spaces back to make it look nice on the graph legend
#                 if "Spiking+IM" in exp_name: exp_name = exp_name.replace("Spiking+IM", "Spiking + IM ")
                
#                 if exp_name not in grouped_history_data:
#                     grouped_history_data[exp_name] = {
#                         "val_acc": [], "spike_rate": [], "train_loss": [], "reg_loss": []
#                     }
                    
#                 with open(file, 'r') as f:
#                     seed_data = json.load(f)
#                     hist = seed_data.get("history", {})
                    
#                     if "val_acc" in hist: grouped_history_data[exp_name]["val_acc"].append(hist["val_acc"])
#                     if "spike_rate" in hist: grouped_history_data[exp_name]["spike_rate"].append(hist["spike_rate"])
#                     if "train_loss" in hist: grouped_history_data[exp_name]["train_loss"].append(hist["train_loss"])
#                     if "reg_loss" in hist: grouped_history_data[exp_name]["reg_loss"].append(hist["reg_loss"])

#             print(f"[INFO] Processed {len(seed_files)} seed files for time-series history.")
            
#             plot_convergence_curves(grouped_history_data, save_dir=results_dir)
#             plot_diagnostics_over_epochs(grouped_history_data, save_dir=results_dir)
            
#         else:
#             print("[WARNING] No individual seed JSON files found for time-series curves.")

#         print("\n[SUCCESS] Standalone aesthetic plotting complete!")

#     except Exception as e:
#         print(f"\n[ERROR] Standalone plotting failed: {e}")

if __name__ == "__main__":
    """
    Runs independently. Parses all individual seed JSON files to reconstruct 
    the history arrays and generate 100% of the required metrics (Train/Val/Test/Diags).
    """
    try:
        results_dir = 'results_recurrent'
        print("\n[INFO] Starting Standalone Plotting Generation...")

        seed_files = glob.glob(os.path.join(results_dir, 'best_model_*.json'))
        if seed_files:
            grouped_history_data = {}
            
            for file in seed_files:
                match = re.search(r'best_model_L\d+_(.*?)_seed', os.path.basename(file))
                if not match: continue
                
                exp_name = match.group(1)
                if "Spiking+IM" in exp_name: exp_name = exp_name.replace("Spiking+IM", "Spiking + IM ")
                
                if exp_name not in grouped_history_data:
                    grouped_history_data[exp_name] = {
                        "val_acc": [], "spike_rate": [], "train_loss": [], "reg_loss": [],
                        "train_acc": [], "entropy": [], "dead_neurons": [], "test_acc": []
                    }
                    
                with open(file, 'r') as f:
                    seed_data = json.load(f)
                    hist = seed_data.get("history", {})
                    report = seed_data.get("report", {})
                    
                    # Track core diagnostics
                    for k in ["val_acc", "spike_rate", "train_loss", "reg_loss", "train_acc", "entropy", "dead_neurons"]:
                        if k in hist:
                            grouped_history_data[exp_name][k].append(hist[k])
                            
                    # Track Final Test Acc from report block
                    if "Final Test Accuracy" in report:
                        grouped_history_data[exp_name]["test_acc"].append(report["Final Test Accuracy"])

            print(f"[INFO] Processed {len(seed_files)} seed files.")
            
            # 1. Convergence & Diagnostics
            plot_convergence_curves(grouped_history_data, save_dir=results_dir)
            plot_diagnostics_over_epochs(grouped_history_data, save_dir=results_dir)
            
            # 2. Grouped 3-Bar Plot
            plot_grouped_accuracy_bar(grouped_history_data, save_dir=results_dir)
            
            # # 3. Simple Test Accuracy Bar Plot
            # # Reconstruct the simple mean/std dict from the unified grouped data
            # test_means, test_stds = {}, {}
            # for exp in grouped_history_data:
            #     if grouped_history_data[exp].get("test_acc"):
            #         test_means[exp] = np.mean(grouped_history_data[exp]["test_acc"])
            #         test_stds[exp] = np.std(grouped_history_data[exp]["test_acc"])
            # if test_means:
            #     plot_test_accuracy_bar(test_means, test_stds, save_path=os.path.join(results_dir, 'plot_test_accuracy.png'))

        else:
            print("[WARNING] No individual seed JSON files found for plotting.")

        print("\n[SUCCESS] Standalone aesthetic plotting complete!")

    except Exception as e:
        print(f"\n[ERROR] Standalone plotting failed: {e}")