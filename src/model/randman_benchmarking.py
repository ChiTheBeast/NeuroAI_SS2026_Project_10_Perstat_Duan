# benchmark.py
import json
import os
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Import the code we wrote together in previous steps
from diagnostics import NetworkDiagnostics
from models import TwoLayerSNN


def benchmark_all_configurations(test_dataset, config_registry, input_size, hidden_size, output_size):
    """
    Runs a rigorous benchmark across all project configurations on pristine test data.

    Args:
        test_dataset: The Randman test dataset object.
        config_registry: A dict containing paths to weights and logs for each config.
    """
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    master_results = []

    print("=" * 60)
    print("🚀 STARTING GLOBAL SNN BENCHMARK SUITE")
    print("=" * 60)

    for config_id, config_info in config_registry.items():
        print(f"\nEvaluating Config {config_id}: {config_info['name']}...")

        # 1. Initialize the correct model variant architecture
        model = TwoLayerSNN(
            input_size=input_size,
            hidden_size=hidden_size,
            output_size=output_size,
            spiking_output=config_info["spiking_output"],
        )

        # 2. Load the trained weights safely
        if os.path.exists(config_info["weights_path"]):
            model.load_state_dict(torch.load(config_info["weights_path"]))
        else:
            print(f"⚠️ Weights file not found at {config_info['weights_path']}. Skipping.")
            continue

        model.eval()

        # 3. Setup the Diagnostics engine and tracking variables
        diag = NetworkDiagnostics(num_neurons=hidden_size)
        total_input_spikes = 0
        correct_predictions = 0
        total_samples = 0

        # 4. Core Inference Loop
        with torch.no_grad():
            for data, targets in test_loader:
                # Randman batch shape conversion: [Batch, Time, Inputs] -> [Time, Batch, Inputs]
                spiking_input = data.permute(1, 0, 2)
                total_input_spikes += spiking_input.sum().item()

                # Forward pass through your wrapper class
                output_data, hidden_spikes, hidden_mem, _ = model(spiking_input)

                # Process raw metrics
                diag.update(hidden_spikes, hidden_mem)

                # Accuracy calculation variant logic
                if model.spiking_output:
                    # Sum spikes over time to determine winner
                    predictions = torch.sum(output_data, dim=0)
                else:
                    # Use continuous logits directly
                    predictions = output_data

                _, predicted_classes = torch.max(predictions, dim=1)
                correct_predictions += (predicted_classes == targets).sum().item()
                total_samples += targets.size(0)

        # 5. Extract compiled hardware/neuromorphic metrics
        metrics = diag.get_metrics(input_spikes_count=total_input_spikes, output_dim=output_size)

        # 6. Calculate static test Accuracy
        final_accuracy = (correct_predictions / total_samples) * 100

        # 7. Extract Convergence Speed from your training records
        # (Assuming you saved training logs as JSON; defaults to 'N/A' if missing)
        convergence_speed = "N/A"
        if os.path.exists(config_info["training_log_path"]):
            with open(config_info["training_log_path"], "r") as f:
                log_data = json.load(f)
                # Proxy logic: Read recorded metadata epoch count
                convergence_speed = log_data.get("epochs_to_converge", "N/A")

        # 8. Package everything nicely for this specific configuration row
        config_results = {
            "Config ID": config_id,
            "Configuration Name": config_info["name"],
            "Test Accuracy (%)": round(final_accuracy, 2),
            "Raw Spike Count": metrics["raw_spike_count"],
            "Firing Rate": round(metrics["firing_rate"], 4),
            "Sparsity": round(metrics["sparsity"], 4),
            "Total SynOps": metrics["total_syn_ops"],
            "Avg Latency (Timesteps)": round(metrics["latency"], 2),
            "Zero-Output Fraction": round(metrics["zero_output_fraction"], 4),
            "Convergence Speed (Epochs)": convergence_speed,
        }

        master_results.append(config_results)
        print(f"✅ Evaluation Complete. Accuracy: {final_accuracy:.2f}%")

    # 9. Convert compiled data into a Pandas DataFrame and export to CSV
    df = pd.DataFrame(master_results)
    df.to_csv("benchmark_results.csv", index=False)

    print("\n" + "=" * 60)
    print("🎉 ALL CONFIGURATIONS EVALUATED! Results saved to 'benchmark_results.csv'")
    print("=" * 60)
    print(df.to_string(index=False))


# --- HOW TO INITIALIZE AND RUN THIS SCRIPT ---
if __name__ == "__main__":
    # Create a registry pointing to all 5 of your experimental pipelines
    my_experiment_configs = {
        1: {
            "name": "Spiking Output Baseline",
            "spiking_output": True,
            "weights_path": "models/config1_best.pt",
            "training_log_path": "logs/config1_history.json",
        },
        2: {
            "name": "Spiking Output + Hidden IM-Loss",
            "spiking_output": True,
            "weights_path": "models/config2_best.pt",
            "training_log_path": "logs/config2_history.json",
        },
        3: {
            "name": "Non-Spiking Output Baseline",
            "spiking_output": False,
            "weights_path": "models/config3_best.pt",
            "training_log_path": "logs/config3_history.json",
        },
        4: {
            "name": "Non-Spiking Output + Hidden IM-Loss",
            "spiking_output": False,
            "weights_path": "models/config4_best.pt",
            "training_log_path": "logs/config4_history.json",
        },
        5: {
            "name": "Fully Spiking + Full Network IM-Loss",
            "spiking_output": True,
            "weights_path": "models/config5_best.pt",
            "training_log_path": "logs/config5_history.json",
        },
    }

    # Dummy Execution Call (Replace with your actual loaded test data object)
    # benchmark_all_configurations(randman_test_set, my_experiment_configs, 100, 128, 10)