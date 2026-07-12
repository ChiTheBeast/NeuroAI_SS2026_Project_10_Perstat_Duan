import numpy as np
import json
import os
import torch
from datetime import datetime
from src.MLP.train_baseline import train_baseline
from src.MLP.eval_acc_and_speed import set_seed
from src.MLP.randman_dataset import get_randman_loaders # <--- Moved here!

# Import your brand new plot features!
from src.MLP.plot_results import (
    plot_test_accuracy_bar, 
    plot_grouped_accuracy_bar,
    plot_convergence_curves, 
    plot_diagnostics_over_epochs, 
    generate_raster_and_traces
)

# --- EXPERIMENT CONFIGURATION ---
CONFIG = {
    "epochs": 200,
    "batch_size": 64,
    "time_steps": 50,
    "n_samples": 5000,       # <--- ADDED!
    "tau_hidden": 0.85,      # <--- ADDED!
    "tau_output": 0.95,      # <--- ADDED!
    "seeds": [9282, 3323, 965, 31, 3],
    # 'seeds': [965, 31, 3],
    # "lambda": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0],
    "lambda": [0.1, 2.0]
}


def run_experiments():
    # 5 Hardcoded seeds for scientific robustness
    seeds = CONFIG["seeds"]
    epochs = CONFIG["epochs"]
    lams = CONFIG["lambda"]

    # # Dictionary to aggregate results across all seeds
    # results = {
    #     "non_spiking_mean": {"test_accs": [], "times": [], "hidden_sr": [], "acc_history": [], "loss_history": []},
    #     # "non_spiking_final": {"test_accs": [], "times": [], "hidden_sr": []},
    #     "spiking_rate":     {"test_accs": [], "times": [], "hidden_sr": [], "output_sr": [], "acc_history": [], "loss_history": []},
    #     # "spiking_im":       {"test_accs": [], "times": [], "hidden_sr": [], "output_sr": []}
    # }

    template_dict = lambda: {
        "val_accs": [], "test_accs": [], "times": [], "hidden_sr": [], "output_sr": [], 
        "train_acc_history": [], "val_acc_history": [], "loss_history": [], 
        "sparsity_history": [], "entropy_history": [], "dead_neurons_history": []
    }

    results = {
        # "non_spiking_mean": template_dict(),
        "non_spiking_max": template_dict(),
        "spiking_rate": template_dict(),
    }

    # Add a tracker for every lambda value in our sweep
    # for lam in lams:
    #     results[f"spiking_im_lam_{lam}"] = {"test_accs": [], "times": [], "hidden_sr": [], "output_sr": [], "acc_history": [], "loss_history": []}
    for lam in lams:
        results[f"spiking_im_lam_{lam}"] = template_dict()

    # Track a trained model and loader for the Spike Raster plot
    trained_raster_model = None
    raster_val_loader = None

    for seed in seeds:
        print(f"\n{'='*50}")
        print(f"============== RUNNING SEED: {seed} ==============")
        print(f"{'='*50}")

        # 1. GENERATE DATA ONCE PER SEED
        set_seed(seed) 
        train_loader, val_loader, test_loader, features = get_randman_loaders(
            n_samples=CONFIG["n_samples"],   # <--- PASS n_samples
            batch_size=CONFIG["batch_size"],
            time_steps=CONFIG["time_steps"]
        )

        # Build the exact sequence of experiments to run for this seed
        # experiments = [("non_spiking_mean", None), ("spiking_rate", None)]
        experiments = [("non_spiking_max", None), ("spiking_rate", None)]
        for lam in CONFIG["lambda"]:
            experiments.append(("spiking_im", lam))

        # for mode in ["non_spiking_mean", "spiking_rate", "spiking_im"]:
        # for mode in ["non_spiking_sum", "spiking_rate", "spiking_im"]:
        #     print(f"\n--- Training Model: {mode.upper()} ---")
        for mode, lam in experiments:
            # Determine beautiful display names and exact dictionary keys
            display_mode = mode.upper() if lam is None else f"SPIKING_IM (lambda={lam})"
            dict_key = mode if lam is None else f"spiking_im_lam_{lam}"
            
            print(f"\n--- Training Model: {display_mode} ---")
            
            # CRITICAL: We reset the seed right before training!
            # This guarantees that the NON_SPIKING and SPIKING networks 
            # get the EXACT same dataset manifold and the EXACT same starting weights.
            set_seed(seed) 
            
            # metrics = train_baseline(experiment_mode=mode, epochs=epochs)

            # Pass the shared loaders into the training function
            metrics, trained_model = train_baseline(
                experiment_mode=mode, 
                epochs=epochs, 
                train_loader=train_loader, 
                val_loader=val_loader, 
                test_loader=test_loader, 
                features=features,
                lambda_im=lam if lam is not None else 0.0,  # Pass the specific lambda
                tau_hidden=CONFIG["tau_hidden"], # <--- PASS TAU
                tau_output=CONFIG["tau_output"]  # <--- PASS TAU
            )

            # Save the final unbiased metrics for this seed
            # results[mode]["test_accs"].append(metrics["final_test_accuracy"])
            # results[mode]["times"].append(metrics["training_time"])
            # results[mode]["hidden_sr"].append(np.mean(metrics["hidden_spike_rate"])) # Average the spike rate across the whole training run

            results[dict_key]["val_accs"].append(metrics["final_val_accuracy"]) # <--- Added this line
            results[dict_key]["test_accs"].append(metrics["final_test_accuracy"])
            results[dict_key]["times"].append(metrics["training_time"])
            results[dict_key]["hidden_sr"].append(np.mean(metrics["hidden_spike_rate"]))

            # Save Epoch-by-Epoch History
            results[dict_key]["train_acc_history"].append(metrics["train_acc_history"])
            results[dict_key]["val_acc_history"].append(metrics["val_acc_history"])
            results[dict_key]["loss_history"].append(metrics["loss_history"])
            results[dict_key]["sparsity_history"].append(metrics["sparsity_history"])
            results[dict_key]["entropy_history"].append(metrics["entropy_history"])
            results[dict_key]["dead_neurons_history"].append(metrics["dead_neurons_history"])

            # if mode == "spiking_rate":
            #     results[mode]["output_sr"].append(np.mean(metrics["output_spike_rate"]))
            if mode in ["spiking_rate", "spiking_im"]:
                # results[mode]["output_sr"].append(np.mean(metrics["output_spike_rate"]))
                results[dict_key]["output_sr"].append(np.mean(metrics["output_spike_rate"]))

            # Save the IM-Loss model from the final seed to use for the raster plot
            if mode == "spiking_im" and lam == 0.05 and seed == seeds[-1]:
                trained_raster_model = trained_model
                raster_val_loader = val_loader

    # ==========================================
    # PRINT & SAVE FINAL SCIENTIFIC SUMMARY
    # ==========================================
    summary_text = "\n\n" + "="*50 + "\n FINAL BENCHMARK SUMMARY (Averaged over 5 Seeds)\n" + "="*50 + "\n"

    for dict_key, metrics_data in results.items():
        avg_val = np.mean(metrics_data["val_accs"])
        std_val = np.std(metrics_data["val_accs"])
        avg_acc = np.mean(metrics_data["test_accs"])
        std_acc = np.std(metrics_data["test_accs"])
        avg_time = np.mean(metrics_data["times"])
        avg_hidden_sr = np.mean(metrics_data["hidden_sr"])

        summary_text += f"\n[{dict_key.upper()}]\n"
        summary_text += f"  Final Val Accuracy   : {avg_val:.2f}% ± {std_val:.2f}%\n" # <--- Added this line
        summary_text += f"  Final Test Accuracy  : {avg_acc:.2f}% ± {std_acc:.2f}%\n"
        summary_text += f"  Avg Training Time    : {avg_time:.2f} seconds\n"
        summary_text += f"  Avg Hidden Spike Rate: {avg_hidden_sr:.2f}%\n"
        
        if "output_sr" in metrics_data and len(metrics_data["output_sr"]) > 0:
            avg_out_sr = np.mean(metrics_data["output_sr"])
            summary_text += f"  Avg Output Spike Rate: {avg_out_sr:.2f}%\n"

    print(summary_text)

    # --- SAVE TO FILES ---
    save_dir = "results_chi"
    os.makedirs("results_chi", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save the raw data for plotting
    json_path = f"results_chi/experiment_data_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=4)
        
    # Save the readable terminal summary
    txt_path = f"results_chi/summary_{timestamp}.txt"
    with open(txt_path, "w") as f:
        f.write(summary_text)

    # ==========================================
    # AUTOMATIC PLOT GENERATION
    # ==========================================
    print(f"\n[INFO] Generating Publication Plots...")
    plot_test_accuracy_bar(results, save_dir)
    plot_grouped_accuracy_bar(results, save_dir)
    plot_convergence_curves(results, save_dir)
    plot_diagnostics_over_epochs(results, save_dir)
    
    if trained_raster_model is not None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        generate_raster_and_traces(trained_raster_model, raster_val_loader, device, save_dir)

    print(f"\n[INFO] Results successfully saved to /results_chi folder!")

if __name__ == "__main__":
    run_experiments()