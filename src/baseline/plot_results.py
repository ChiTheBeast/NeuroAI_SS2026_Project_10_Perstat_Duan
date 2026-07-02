import json
import os
import glob
import numpy as np
import matplotlib.pyplot as plt

def load_latest_results():
    list_of_files = glob.glob('results/*.json')
    if not list_of_files:
        raise FileNotFoundError("No JSON result files found in the 'results' directory.")
    latest_file = max(list_of_files, key=os.path.getctime)
    print(f"Plotting data from: {latest_file}")
    with open(latest_file, 'r') as f:
        return json.load(f)

def plot_learning_curves(data):
    """Plot Accuracy and Loss over epochs for 3 key configurations."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # We choose our 3 main comparison points
    keys_to_plot = {
        "non_spiking_mean": ("Non-Spiking (ANN)", "gray", "--"),
        "spiking_rate": ("Spiking Baseline", "blue", "-"),
        "spiking_im_lam_0.1": ("Spiking + IM-Loss (λ=0.1)", "green", "-")
    }

    epochs = np.arange(1, len(data["spiking_rate"]["acc_history"][0]) + 1)

    for key, (label, color, style) in keys_to_plot.items():
        if key not in data: continue
        
        # Calculate mean across the 5 seeds for each epoch
        acc_mean = np.mean(data[key]["acc_history"], axis=0)
        loss_mean = np.mean(data[key]["loss_history"], axis=0)

        ax1.plot(epochs, acc_mean, label=label, color=color, linestyle=style, linewidth=2)
        ax2.plot(epochs, loss_mean, label=label, color=color, linestyle=style, linewidth=2)

    ax1.set_title("Validation Accuracy vs. Epochs", fontsize=14)
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Accuracy (%)", fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.set_title("Training Loss vs. Epochs", fontsize=14)
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Loss", fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig("results/plot_1_learning_curves.png", dpi=300)
    plt.show()

def plot_lambda_sweep(data):
    """Dual-axis plot: Accuracy & Firing Rate vs. Lambda penalty."""
    lams = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]
    accs = []
    rates = []

    for lam in lams:
        key = f"spiking_im_lam_{lam}"
        accs.append(np.mean(data[key]["test_accs"]))
        rates.append(np.mean(data[key]["hidden_sr"]))

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Axis 1: Accuracy (Blue)
    color = 'tab:blue'
    ax1.set_xlabel('Lambda (IM-Loss Penalty Strength)', fontsize=12)
    ax1.set_ylabel('Test Accuracy (%)', color=color, fontsize=12)
    ax1.plot(lams, accs, marker='o', color=color, linewidth=2, markersize=8, label="Accuracy")
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_xscale('log') # Log scale because lambda jumps from 0.01 to 2.0
    ax1.set_xticks(lams)
    ax1.set_xticklabels(lams)

    # Axis 2: Firing Rate (Red)
    ax2 = ax1.twinx()  
    color = 'tab:red'
    ax2.set_ylabel('Hidden Firing Rate (%)', color=color, fontsize=12)  
    ax2.plot(lams, rates, marker='s', color=color, linewidth=2, markersize=8, linestyle='--', label="Firing Rate")
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title("The Lambda Sweep: Accuracy vs. Network Firing Rate", fontsize=14)
    fig.tight_layout()
    plt.savefig("results/plot_2_lambda_sweep.png", dpi=300)
    plt.show()

def plot_information_sweet_spot(data):
    """Scatter plot demonstrating the trade-off curve."""
    lams = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]
    
    # Grab the baseline first
    base_acc = np.mean(data["spiking_rate"]["test_accs"])
    base_rate = np.mean(data["spiking_rate"]["hidden_sr"])

    plt.figure(figsize=(9, 6))
    
    # Plot baseline
    plt.scatter(base_rate, base_acc, color='gray', s=150, zorder=5, label='Baseline (No IM-Loss)')
    plt.text(base_rate + 0.5, base_acc, 'Baseline', fontsize=10, weight='bold')

    # Plot IM-Loss sweep
    colors = plt.cm.viridis(np.linspace(0, 1, len(lams)))
    
    for i, lam in enumerate(lams):
        key = f"spiking_im_lam_{lam}"
        acc = np.mean(data[key]["test_accs"])
        rate = np.mean(data[key]["hidden_sr"])
        
        plt.scatter(rate, acc, color=colors[i], s=100, zorder=5)
        plt.text(rate + 0.5, acc + 0.5, f"λ={lam}", fontsize=10)

    plt.axhline(y=base_acc, color='gray', linestyle='--', alpha=0.5)
    plt.axvline(x=base_rate, color='gray', linestyle='--', alpha=0.5)

    plt.title("The Information Sweet Spot", fontsize=14)
    plt.xlabel("Average Hidden Layer Firing Rate (%)", fontsize=12)
    plt.ylabel("Test Accuracy (%)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig("results/plot_3_sweet_spot.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    results_data = load_latest_results()
    print("Generating Learning Curves...")
    plot_learning_curves(results_data)
    print("Generating Lambda Sweep Plot...")
    plot_lambda_sweep(results_data)
    print("Generating Sweet Spot Scatter Plot...")
    plot_information_sweet_spot(results_data)