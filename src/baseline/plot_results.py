# import json
# import os
# import glob
# import numpy as np
# import matplotlib.pyplot as plt
# import torch
# from src.baseline.two_layer_MLP import TwoLayerSNN
# from src.baseline.randman_dataset import get_randman_loaders

# def load_latest_results():
#     list_of_files = glob.glob('results/*.json')
#     if not list_of_files:
#         raise FileNotFoundError("No JSON result files found in the 'results' directory.")
#     latest_file = max(list_of_files, key=os.path.getctime)
#     print(f"Plotting data from: {latest_file}")
#     with open(latest_file, 'r') as f:
#         return json.load(f)

# def plot_learning_curves(data):
#     """Plot Accuracy and Loss over epochs for 3 key configurations."""
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
#     # We choose our 3 main comparison points
#     keys_to_plot = {
#         "non_spiking_mean": ("Non-Spiking (ANN)", "gray", "--"),
#         "spiking_rate": ("Spiking Baseline", "blue", "-"),
#         "spiking_im_lam_0.1": ("Spiking + IM-Loss (λ=0.1)", "green", "-")
#     }

#     epochs = np.arange(1, len(data["spiking_rate"]["acc_history"][0]) + 1)

#     for key, (label, color, style) in keys_to_plot.items():
#         if key not in data: continue
        
#         # Calculate mean across the 5 seeds for each epoch
#         acc_mean = np.mean(data[key]["acc_history"], axis=0)
#         loss_mean = np.mean(data[key]["loss_history"], axis=0)

#         ax1.plot(epochs, acc_mean, label=label, color=color, linestyle=style, linewidth=2)
#         ax2.plot(epochs, loss_mean, label=label, color=color, linestyle=style, linewidth=2)

#     ax1.set_title("Validation Accuracy vs. Epochs", fontsize=14)
#     ax1.set_xlabel("Epoch", fontsize=12)
#     ax1.set_ylabel("Accuracy (%)", fontsize=12)
#     ax1.grid(True, alpha=0.3)
#     ax1.legend()

#     ax2.set_title("Training Loss vs. Epochs", fontsize=14)
#     ax2.set_xlabel("Epoch", fontsize=12)
#     ax2.set_ylabel("Loss", fontsize=12)
#     ax2.grid(True, alpha=0.3)
#     ax2.legend()

#     plt.tight_layout()
#     plt.savefig("results/plot_1_learning_curves.png", dpi=300)
#     plt.show()

# def plot_lambda_sweep(data):
#     """Dual-axis plot: Accuracy & Firing Rate vs. Lambda penalty."""
#     lams = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]
#     accs = []
#     rates = []

#     for lam in lams:
#         key = f"spiking_im_lam_{lam}"
#         accs.append(np.mean(data[key]["test_accs"]))
#         rates.append(np.mean(data[key]["hidden_sr"]))

#     fig, ax1 = plt.subplots(figsize=(10, 6))

#     # Axis 1: Accuracy (Blue)
#     color = 'tab:blue'
#     ax1.set_xlabel('Lambda (IM-Loss Penalty Strength)', fontsize=12)
#     ax1.set_ylabel('Test Accuracy (%)', color=color, fontsize=12)
#     ax1.plot(lams, accs, marker='o', color=color, linewidth=2, markersize=8, label="Accuracy")
#     ax1.tick_params(axis='y', labelcolor=color)
#     ax1.set_xscale('log') # Log scale because lambda jumps from 0.01 to 2.0
#     ax1.set_xticks(lams)
#     ax1.set_xticklabels(lams)

#     # Axis 2: Firing Rate (Red)
#     ax2 = ax1.twinx()  
#     color = 'tab:red'
#     ax2.set_ylabel('Hidden Firing Rate (%)', color=color, fontsize=12)  
#     ax2.plot(lams, rates, marker='s', color=color, linewidth=2, markersize=8, linestyle='--', label="Firing Rate")
#     ax2.tick_params(axis='y', labelcolor=color)

#     plt.title("The Lambda Sweep: Accuracy vs. Network Firing Rate", fontsize=14)
#     fig.tight_layout()
#     plt.savefig("results/plot_2_lambda_sweep.png", dpi=300)
#     plt.show()

# def plot_information_sweet_spot(data):
#     """Scatter plot demonstrating the trade-off curve."""
#     lams = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]
    
#     # Grab the baseline first
#     base_acc = np.mean(data["spiking_rate"]["test_accs"])
#     base_rate = np.mean(data["spiking_rate"]["hidden_sr"])

#     plt.figure(figsize=(9, 6))
    
#     # Plot baseline
#     plt.scatter(base_rate, base_acc, color='gray', s=150, zorder=5, label='Baseline (No IM-Loss)')
#     plt.text(base_rate + 0.5, base_acc, 'Baseline', fontsize=10, weight='bold')

#     # Plot IM-Loss sweep
#     colors = plt.cm.viridis(np.linspace(0, 1, len(lams)))
    
#     for i, lam in enumerate(lams):
#         key = f"spiking_im_lam_{lam}"
#         acc = np.mean(data[key]["test_accs"])
#         rate = np.mean(data[key]["hidden_sr"])
        
#         plt.scatter(rate, acc, color=colors[i], s=100, zorder=5)
#         plt.text(rate + 0.5, acc + 0.5, f"λ={lam}", fontsize=10)

#     plt.axhline(y=base_acc, color='gray', linestyle='--', alpha=0.5)
#     plt.axvline(x=base_rate, color='gray', linestyle='--', alpha=0.5)

#     plt.title("The Information Sweet Spot", fontsize=14)
#     plt.xlabel("Average Hidden Layer Firing Rate (%)", fontsize=12)
#     plt.ylabel("Test Accuracy (%)", fontsize=12)
#     plt.grid(True, alpha=0.3)
#     plt.legend()

#     plt.tight_layout()
#     plt.savefig("results/plot_3_sweet_spot.png", dpi=300)
#     plt.show()

# if __name__ == "__main__":
#     results_data = load_latest_results()
#     print("Generating Learning Curves...")
#     plot_learning_curves(results_data)
#     print("Generating Lambda Sweep Plot...")
#     plot_lambda_sweep(results_data)
#     print("Generating Sweet Spot Scatter Plot...")
#     plot_information_sweet_spot(results_data)


import json
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import torch
from src.baseline.two_layer_MLP import TwoLayerSNN
from src.baseline.randman_dataset import get_randman_loaders

def load_latest_results():
    list_of_files = glob.glob('results/*.json')
    if not list_of_files:
        raise FileNotFoundError("No JSON result files found in the 'results' directory.")
    latest_file = max(list_of_files, key=os.path.getctime)
    print(f"[INFO] Plotting data from: {latest_file}")
    with open(latest_file, 'r') as f:
        return json.load(f)


# def plot_test_accuracy_bars(data):
#     """Plot 1: Bar plot of Test Accuracy (Mean ± Standard Deviation across seeds)."""
#     configs = {
#         "non_spiking_mean": "Non-Spiking\n(Mean Readout)",
#         "spiking_rate": "Spiking\nBaseline",
#         "spiking_im_lam_0.1": "Spiking +\nIM-Loss (λ=0.1)"
#     }
    
#     labels = []
#     means = []
#     stds = []
    
#     for key, label in configs.items():
#         if key in data and data[key]["test_accs"]:
#             labels.append(label)
#             means.append(np.mean(data[key]["test_accs"]))
#             stds.append(np.std(data[key]["test_accs"]))
            
#     fig, ax = plt.subplots(figsize=(8, 6))
#     bars = ax.bar(labels, means, yerr=stds, capsize=8, color=['#7f8c8d', '#2980b9', '#27ae60'], alpha=0.85, edgecolor='black', width=0.55)
    
#     ax.set_ylabel('Test Accuracy (%)', fontsize=13, fontweight='bold')
#     ax.set_title('Test Accuracy Comparison Over Seeds (Mean ± SD)', fontsize=14, fontweight='bold')
#     ax.grid(axis='y', linestyle='--', alpha=0.5)
#     ax.set_ylim(0, max(means) + 15)
    
#     for bar, mean, std in zip(bars, means, stds):
#         ax.text(bar.get_x() + bar.get_width()/2.0, bar.get_height() + std + 1.5, f"{mean:.1f}% ± {std:.1f}%", ha='center', va='bottom', fontweight='bold', fontsize=11)
        
#     plt.tight_layout()
#     plt.savefig("results/plot_1_test_accuracy_bar.png", dpi=300)
#     plt.show()


# def plot_convergence_with_uncertainty(data):
#     """Plot 2: Convergence speed over epochs with shaded uncertainty area (± SD)."""
#     fig, ax = plt.subplots(figsize=(10, 6))
    
#     configs = {
#         "non_spiking_mean": ("Non-Spiking (ANN)", "#7f8c8d", "--"),
#         "spiking_rate": ("Spiking Baseline", "#2980b9", "-"),
#         "spiking_im_lam_0.1": ("Spiking + IM-Loss (λ=0.1)", "#27ae60", "-")
#     }
    
#     for key, (label, color, style) in configs.items():
#         if key not in data or not data[key]["acc_history"]:
#             continue
            
#         histories = data[key]["acc_history"]
#         min_len = min(len(h) for h in histories)  # Handle variable length due to early stopping
#         truncated = np.array([h[:min_len] for h in histories])
        
#         epochs = np.arange(1, min_len + 1)
#         mean_acc = np.mean(truncated, axis=0)
#         std_acc = np.std(truncated, axis=0)
        
#         ax.plot(epochs, mean_acc, label=label, color=color, linestyle=style, linewidth=2.5)
#         ax.fill_between(epochs, mean_acc - std_acc, mean_acc + std_acc, color=color, alpha=0.18)
        
#     ax.set_title('Convergence Speed Over Epochs (Shaded ±1 SD)', fontsize=14, fontweight='bold')
#     ax.set_xlabel('Training Epoch', fontsize=13)
#     ax.set_ylabel('Validation Accuracy (%)', fontsize=13)
#     ax.grid(True, linestyle='--', alpha=0.4)
#     ax.legend(fontsize=11)
    
#     plt.tight_layout()
#     plt.savefig("results/plot_2_convergence_speed.png", dpi=300)
#     plt.show()


def plot_learning_curves(data):
    """Plot Accuracy and Loss over epochs for 3 key configurations."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    keys_to_plot = {
        "non_spiking_mean": ("Non-Spiking (ANN)", "gray"),
        "spiking_rate": ("Spiking Baseline", "blue"),
        "spiking_im_lam_0.1": ("Spiking + IM-Loss (λ=0.1)", "green")
    }

    for key, (label, color) in keys_to_plot.items():
        if key not in data or not data[key]["val_acc_history"]: continue
        
        # We find the min length because early stopping causes different length arrays
        min_len = min(len(h) for h in data[key]["val_acc_history"])
        epochs = np.arange(1, min_len + 1)

        val_acc_mean = np.mean([h[:min_len] for h in data[key]["val_acc_history"]], axis=0)
        train_acc_mean = np.mean([h[:min_len] for h in data[key]["train_acc_history"]], axis=0)
        loss_mean = np.mean([h[:min_len] for h in data[key]["loss_history"]], axis=0)

        # Plot Train Acc (Dotted) and Val Acc (Solid)
        ax1.plot(epochs, val_acc_mean, label=f"{label} (Val)", color=color, linestyle="-", linewidth=2.5)
        ax1.plot(epochs, train_acc_mean, label=f"{label} (Train)", color=color, linestyle=":", linewidth=1.5, alpha=0.7)
        ax2.plot(epochs, loss_mean, label=label, color=color, linestyle="-", linewidth=2)

    ax1.set_title("Training vs Validation Accuracy", fontsize=14)
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Accuracy (%)", fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)

    ax2.set_title("Training Loss vs. Epochs", fontsize=14)
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Loss", fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig("results/plot_1_learning_curves.png", dpi=300)
    plt.show()

def plot_diagnostics_over_epochs(data):
    """Plot 3: Firing Rate/Sparsity, Shannon Entropy, and Zero-Output Fraction across epochs."""
    key = "spiking_im_lam_0.1" if "spiking_im_lam_0.1" in data else "spiking_rate"
    
    # Safe check in case you load an old JSON
    if key not in data or not data[key].get("sparsity_history"):
        print("[WARN] Diagnostic histories not found in data. Skipping Plot 3.")
        return
        
    min_len = min(len(h) for h in data[key]["sparsity_history"])
    epochs = np.arange(1, min_len + 1)
    
    sparsity_mean = np.mean([h[:min_len] for h in data[key]["sparsity_history"]], axis=0)
    entropy_mean = np.mean([h[:min_len] for h in data[key]["entropy_history"]], axis=0)
    dead_mean = np.mean([h[:min_len] for h in data[key]["dead_neurons_history"]], axis=0)
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    
    # 1. Firing Rate (Inverted Sparsity)
    firing_rate_mean = 100.0 - sparsity_mean
    ax1.plot(epochs, firing_rate_mean, color='#8e44ad', linewidth=2)
    ax1.set_ylabel('Avg Firing Rate (%)', fontsize=11, fontweight='bold')
    ax1.set_title(f'Network Diagnostic Evolution Across Epochs ({key.upper()})', fontsize=14, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.4)
    
    # 2. Shannon Entropy
    ax2.plot(epochs, entropy_mean, color='#d35400', linewidth=2)
    ax2.set_ylabel('Normalized Shannon Entropy', fontsize=11, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.4)
    
    # 3. Dead Neurons
    ax3.plot(epochs, dead_mean, color='#c0392b', linewidth=2)
    ax3.set_ylabel('Dead Neurons (%)', fontsize=11, fontweight='bold')
    ax3.set_xlabel('Training Epoch', fontsize=12)
    ax3.grid(True, linestyle='--', alpha=0.4)
    
    plt.tight_layout()
    plt.savefig("results/plot_3_diagnostics_evolution.png", dpi=300)
    plt.show()


def plot_raster_and_traces():
    """Plot 4: Spike Raster and Membrane Voltage Traces over Time."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_loader, _, features = get_randman_loaders(batch_size=1, time_steps=50)
    
    model = TwoLayerSNN(input_size=features, hidden_size=128, output_size=10).to(device)
    model.eval()
    
    sample_x, _ = next(iter(val_loader))
    sample_x = sample_x.to(device).transpose(0, 1)  # [Time, 1, Features]
    
    with torch.no_grad():
        _, _, hid_spikes, hid_mem = model(sample_x, spiking_output=True)
        
    spikes = hid_spikes[:, 0, :30].cpu().numpy()  # Take first 30 hidden neurons
    mems = hid_mem[:, 0, :5].cpu().numpy()        # Take first 5 hidden neurons
    time_steps = np.arange(spikes.shape[0])
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    
    # Membrane Traces
    for n in range(mems.shape[1]):
        ax1.plot(time_steps, mems[:, n], label=f'Neuron #{n+1}', alpha=0.85)
    ax1.axhline(1.0, color='red', linestyle='--', label='Firing Threshold ($V_{th}$)')
    ax1.set_ylabel('Membrane Potential ($u$)', fontsize=12, fontweight='bold')
    ax1.set_title('Hidden Layer Membrane Traces & Spike Raster', fontsize=14, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.legend(loc='upper right', ncol=3, fontsize=9)
    
    # Raster Plot
    spike_times, neuron_indices = np.where(spikes == 1.0)
    ax2.scatter(spike_times, neuron_indices, marker='|', color='black', s=80)
    ax2.set_ylabel('Neuron Index (Top 30)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Time Steps ($t$)', fontsize=12)
    ax2.set_ylim(-1, 30)
    ax2.grid(True, linestyle='--', alpha=0.4)
    
    plt.tight_layout()
    plt.savefig("results/plot_4_raster_and_traces.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    data = load_latest_results()
    print("Generating Plot 1: Test Accuracy Bar Plot...")
    # plot_test_accuracy_bars(data)
    plot_learning_curves(data)
    # print("Generating Plot 2: Convergence Speed with Uncertainty...")
    # plot_convergence_with_uncertainty(data)
    print("Generating Plot 3: Diagnostics Evolution Across Epochs...")
    plot_diagnostics_over_epochs(data)
    print("Generating Plot 4: Raster and Membrane Traces...")
    plot_raster_and_traces()