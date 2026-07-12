import matplotlib.pyplot as plt
import os
import numpy as np
import snntorch.spikeplot as splt
import torch
import json
import glob

# --- Helper to handle Early Stopping arrays of different lengths ---
def pad_to_max_length(histories):
    """Pads shorter histories with their last value so we can calculate mean/std dev across seeds."""
    if not histories or len(histories) == 0 or len(histories[0]) == 0: 
        return np.array([])
    max_len = max(len(h) for h in histories)
    padded = []
    for h in histories:
        padded.append(h + [h[-1]] * (max_len - len(h)))
    return np.array(padded)

def load_latest_results():
    """Finds and loads the most recent JSON file in the results_chi folder."""
    list_of_files = glob.glob('results_chi/*.json')
    if not list_of_files:
        raise FileNotFoundError("No JSON result files found in the 'results_chi' directory.")
    latest_file = max(list_of_files, key=os.path.getctime)
    print(f"[INFO] Loading data from: {latest_file}")
    with open(latest_file, 'r') as f:
        return json.load(f)

# ---------------------------------------------------------
# PLOT 1: test acc bars + std
# ---------------------------------------------------------

def plot_test_accuracy_bar(data, save_dir='results_chi/'):
    labels, means, stds, colors = [], [], [], []
    
    # # 1. Non-Spiking Baseline
    # if "non_spiking_mean" in data and data["non_spiking_mean"]["test_accs"]:
    #     labels.append("Non-Spiking Output\n(Mean)")
    #     means.append(np.mean(data["non_spiking_mean"]["test_accs"]))
    #     stds.append(np.std(data["non_spiking_mean"]["test_accs"]))
    #     colors.append('#7f8c8d') # Gray

    # 1. Non-Spiking Baseline
    if "non_spiking_max" in data and data["non_spiking_max"]["test_accs"]:
        labels.append("Non-Spiking Output")
        means.append(np.mean(data["non_spiking_max"]["test_accs"]))
        stds.append(np.std(data["non_spiking_max"]["test_accs"]))
        colors.append('#7f8c8d') # Gray    
        
    # 2. Spiking Baseline
    if "spiking_rate" in data and data["spiking_rate"]["test_accs"]:
        labels.append("Spiking Output\nBaseline")
        means.append(np.mean(data["spiking_rate"]["test_accs"]))
        stds.append(np.std(data["spiking_rate"]["test_accs"]))
        colors.append('#2980b9') # Blue
        
    # 3. Dynamic Lambda Sweep (Sorted numerically)
    lam_keys = sorted([k for k in data.keys() if k.startswith("spiking_im_lam_")], 
                      key=lambda x: float(x.split('_')[-1]))
    
    # Create a nice gradient of greens for the lambda bars
    green_palette = plt.cm.Greens(np.linspace(0.4, 0.9, max(1, len(lam_keys))))
    
    for i, key in enumerate(lam_keys):
        if data[key]["test_accs"]:
            lam_val = key.split("_")[-1]
            labels.append(f"IM-Loss\nλ={lam_val}")
            means.append(np.mean(data[key]["test_accs"]))
            stds.append(np.std(data[key]["test_accs"]))
            colors.append(green_palette[i])
            
    # Make the figure slightly wider to accommodate 9 bars
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars = ax.bar(labels, means, yerr=stds, capsize=6, color=colors, alpha=0.85, edgecolor='black', width=0.6)
    
    ax.set_ylabel('Test Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Test Accuracy Comparison (Mean ± Std Dev) Over 5 Random Seeds', fontsize=14, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    
    # Set y-limit to fit the highest bar + its error margin + text
    ax.set_ylim(0, max(means) + max(stds) + 12 if means else 100)
    
    # Tilt the text slightly if things get crowded
    plt.xticks(rotation=15, ha='center')
    
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2.0, bar.get_height() + std + 1, 
                f"{mean:.1f}%", ha='center', va='bottom', fontweight='bold', fontsize=10)
        
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "plot_1_test_accuracy.png"), dpi=300)
    plt.close()
    print(f"[PLOT] Saved: plot_1_test_accuracy.png")

# ---------------------------------------------------------
# PLOT 5: test acc 3 bars + std
# ---------------------------------------------------------

def plot_grouped_accuracy_bar(data, save_dir='results_chi/'):
    """Plot 5: Grouped bar chart comparing Train, Val, and Test accuracies."""
    labels = []
    train_means, train_stds = [], []
    val_means, val_stds = [], []
    test_means, test_stds = [], []
    
    # Define a helper to extract metrics safely
    def extract_metrics(key, label_name):
        labels.append(label_name)
        
        # Train accuracy: extract the final logged training epoch for each seed
        t_accs = [h[-1] for h in data[key]["train_acc_history"]]
        train_means.append(np.mean(t_accs))
        train_stds.append(np.std(t_accs))
        
        # Val and Test accuracies
        val_means.append(np.mean(data[key]["val_accs"]))
        val_stds.append(np.std(data[key]["val_accs"]))
        test_means.append(np.mean(data[key]["test_accs"]))
        test_stds.append(np.std(data[key]["test_accs"]))

    # 1. Non-Spiking Baseline
    if "non_spiking_max" in data and data["non_spiking_max"]["test_accs"]:
        extract_metrics("non_spiking_max", "Non-Spiking")
        
    # 2. Spiking Baseline
    if "spiking_rate" in data and data["spiking_rate"]["test_accs"]:
        extract_metrics("spiking_rate", "Spiking\nBaseline")
        
    # 3. Dynamic Lambda Sweep (Sorted numerically)
    lam_keys = sorted([k for k in data.keys() if k.startswith("spiking_im_lam_")], 
                      key=lambda x: float(x.split('_')[-1]))
    
    for key in lam_keys:
        if data[key]["test_accs"]:
            lam_val = key.split("_")[-1]
            extract_metrics(key, f"IM-Loss\nλ={lam_val}")

    # --- Plotting Mechanics ---
    x = np.arange(len(labels))
    width = 0.25  # Width of the individual bars
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Plot the 3 grouped bars side-by-side
    ax.bar(x - width, train_means, width, yerr=train_stds, capsize=4, label='Train Acc', color='#003366', alpha=0.9, edgecolor='black')
    ax.bar(x, val_means, width, yerr=val_stds, capsize=4, label='Val Acc', color='#4A90E2', alpha=0.9, edgecolor='black')
    ax.bar(x + width, test_means, width, yerr=test_stds, capsize=4, label='Test Acc', color='#ADD8E6', alpha=0.9, edgecolor='black')
    
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Train vs. Validation vs. Test Accuracy (Mean ± Std Dev)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='center')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    
    # Dynamically adjust y-limit to prevent legend/text overlapping with bars
    max_val = max(max(train_means) + max(train_stds), 
                  max(val_means) + max(val_stds), 
                  max(test_means) + max(test_stds)) if train_means else 100
    ax.set_ylim(0, max_val + 15)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "plot_5_grouped_accuracies.png"), dpi=300)
    plt.close()
    print(f"[PLOT] Saved: plot_5_grouped_accuracies.png")

# ---------------------------------------------------------
# PLOT 2: Convergence Curves with Shaded Variance
# ---------------------------------------------------------
def plot_convergence_curves(data, save_dir='results_chi/'):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    configs = {
        # "non_spiking_mean": ("Non-Spiking", "#7f8c8d", "--"),
        "non_spiking_max": ("Non-Spiking", "#7f8c8d", "--"),
        "spiking_rate": ("Spiking Baseline", "#2980b9", "-"),
        "spiking_im_lam_0.1": ("IM-Loss (λ=0.1)", "#27ae60", "-"),
        "spiking_im_lam_2.0": ("IM-Loss (λ=2.0)", "#196F3D", "-")
    }
    
    for key, (label, color, style) in configs.items():
        if key not in data or not data[key]["val_acc_history"]: continue
            
        padded_history = pad_to_max_length(data[key]["val_acc_history"])
        epochs = np.arange(1, padded_history.shape[1] + 1)
        
        mean_acc = np.mean(padded_history, axis=0)
        std_acc = np.std(padded_history, axis=0)
        
        ax.plot(epochs, mean_acc, label=label, color=color, linestyle=style, linewidth=2.5)
        ax.fill_between(epochs, mean_acc - std_acc, mean_acc + std_acc, color=color, alpha=0.15)

        # # NEW: Plot the final Test Accuracy as a horizontal line
        # if test_acc is not None:
        # plt.axhline(y=test_acc, color='red', linestyle='--', linewidth=2, label=f'Final Test Acc ({test_acc:.2f}%)')
        
    ax.set_title('Validation Accuracy Convergence (Mean ± Std Dev)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Validation Accuracy (%)', fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "plot_2_convergence.png"), dpi=300)
    plt.close()
    print(f"[PLOT] Saved: plot_2_convergence.png")

# ---------------------------------------------------------
# PLOT 3: Diagnostics (Firing Rate, Entropy, Dead Neurons)
# ---------------------------------------------------------
def plot_diagnostics_over_epochs(data, save_dir='results_chi/'):
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    
    configs = {
        "spiking_rate": ("Baseline", "#2980b9"),
        "spiking_im_lam_0.1": ("IM-Loss (λ=0.1)", "#27ae60"),
        "spiking_im_lam_2.0": ("IM-Loss (λ=2.0)", "#196F3D")

    }
    
    for key, (label, color) in configs.items():
        if key not in data or not data[key]["sparsity_history"]: continue
            
        # Extract and pad arrays
        sparsity = pad_to_max_length(data[key]["sparsity_history"])
        entropy = pad_to_max_length(data[key]["entropy_history"])
        dead = pad_to_max_length(data[key]["dead_neurons_history"])
        epochs = np.arange(1, sparsity.shape[1] + 1)
        
        # 1. Firing Rate (100 - Sparsity)
        firing_rate = 100.0 - sparsity
        mean_fr, std_fr = np.mean(firing_rate, axis=0), np.std(firing_rate, axis=0)
        ax1.plot(epochs, mean_fr, label=label, color=color, linewidth=2)
        ax1.fill_between(epochs, mean_fr - std_fr, mean_fr + std_fr, color=color, alpha=0.15)
        
        # 2. Shannon Entropy
        mean_ent, std_ent = np.mean(entropy, axis=0), np.std(entropy, axis=0)
        ax2.plot(epochs, mean_ent, label=label, color=color, linewidth=2)
        ax2.fill_between(epochs, mean_ent - std_ent, mean_ent + std_ent, color=color, alpha=0.15)
        
        # 3. Dead Neurons
        mean_dead, std_dead = np.mean(dead, axis=0), np.std(dead, axis=0)
        ax3.plot(epochs, mean_dead, label=label, color=color, linewidth=2)
        ax3.fill_between(epochs, mean_dead - std_dead, mean_dead + std_dead, color=color, alpha=0.15)

    ax1.set_ylabel('Avg Firing Rate (%)', fontweight='bold')
    ax1.set_title('Network Diagnostics (Mean ± Std Dev)', fontsize=14, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.legend()
    
    ax2.set_ylabel('Shannon Entropy', fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.4)
    
    ax3.set_ylabel('Dead Neurons (%)', fontweight='bold')
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.grid(True, linestyle='--', alpha=0.4)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "plot_3_diagnostics.png"), dpi=300)
    plt.close()
    print(f"[PLOT] Saved: plot_3_diagnostics.png")

# ---------------------------------------------------------
# PLOT 4: Spike Raster & Membrane Traces
# ---------------------------------------------------------
def generate_raster_and_traces(model, val_loader, device, save_dir='results_chi/'):
    """Takes a live trained model and uses snnTorch to plot its physical dynamics."""
    model.eval()
    
    # Grab one batch
    sample_x, _ = next(iter(val_loader))
    sample_x = sample_x.to(device).transpose(0, 1)  # [Time, Batch, Features]
    
    with torch.no_grad():
        _, _, hid_spikes, hid_mem = model(sample_x, spiking_output=True)
        
    spikes_sample = hid_spikes[:, 0, :30].cpu().numpy()  # Top 30 neurons
    mem_sample = hid_mem[:, 0, :3].cpu().numpy()         # Top 3 neurons
    time_steps = np.arange(spikes_sample.shape[0])
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    
    # Membrane Traces (Top 3 Neurons)
    for n in range(mem_sample.shape[1]):
        ax1.plot(time_steps, mem_sample[:, n], label=f'Neuron #{n+1}', alpha=0.85)
    ax1.axhline(1.0, color='red', linestyle='--', label='Threshold (V_th)')
    ax1.set_ylabel('Membrane Potential (u)', fontweight='bold')
    ax1.set_title('Hidden Layer Dynamics (Trained Model)', fontsize=14, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.legend(loc='upper right', ncol=2, fontsize=9)
    
    # Raster Plot (Top 30 Neurons)
    spike_times, neuron_indices = np.where(spikes_sample == 1.0)
    ax2.scatter(spike_times, neuron_indices, marker='|', color='black', s=80)
    ax2.set_ylabel('Neuron Index', fontweight='bold')
    ax2.set_xlabel('Time Step (t)', fontsize=12)
    ax2.set_ylim(-1, 30)
    ax2.grid(True, linestyle='--', alpha=0.4)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "plot_4_raster_traces.png"), dpi=300)
    plt.close()
    print(f"[PLOT] Saved: plot_4_raster_traces.png")

# ---------------------------------------------------------
# EXECUTION BLOCK (Runs when you call the script directly)
# ---------------------------------------------------------
if __name__ == "__main__":
    try:
        # 1. Automatically grab the most recent data
        data = load_latest_results()
        
        # 2. Generate the plots
        print("\n[INFO] Generating standalone plots...")
        plot_test_accuracy_bar(data)
        plot_grouped_accuracy_bar(data) # <--- Added grouped bar plot here
        plot_convergence_curves(data)
        plot_diagnostics_over_epochs(data)
        
        print("\n[SUCCESS] Standalone plotting complete!")
    except Exception as e:
        print(f"\n[ERROR] Plotting failed: {e}")