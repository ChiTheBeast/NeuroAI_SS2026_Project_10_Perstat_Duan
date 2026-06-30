import numpy as np
from src.baseline.train_baseline import train_baseline
from src.baseline.eval_acc_and_speed import set_seed
from src.baseline.randman_dataset import get_randman_loaders # <--- Moved here!

# --- EXPERIMENT CONFIGURATION ---
CONFIG = {
    "epochs": 50,
    "batch_size": 64,
    "time_steps": 50,
    "seeds": [42, 100, 777, 1024, 2026],
    "lambda": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]
}


def run_experiments():
    # 5 Hardcoded seeds for scientific robustness
    seeds = CONFIG["seeds"]
    epochs = CONFIG["epochs"]
    lams = CONFIG["lambda"]

    # Dictionary to aggregate results across all seeds
    results = {
        "non_spiking_mean": {"test_accs": [], "times": [], "hidden_sr": []},
        # "non_spiking_final": {"test_accs": [], "times": [], "hidden_sr": []},
        "spiking_rate":     {"test_accs": [], "times": [], "hidden_sr": [], "output_sr": []},
        # "spiking_im":       {"test_accs": [], "times": [], "hidden_sr": [], "output_sr": []}
    }

    # Add a tracker for every lambda value in our sweep
    for lam in lams:
        results[f"spiking_im_lam_{lam}"] = {"test_accs": [], "times": [], "hidden_sr": [], "output_sr": []}

    for seed in seeds:
        print(f"\n{'='*50}")
        print(f"============== RUNNING SEED: {seed} ==============")
        print(f"{'='*50}")

        # 1. GENERATE DATA ONCE PER SEED
        set_seed(seed) 
        train_loader, val_loader, test_loader, features = get_randman_loaders(
            batch_size=CONFIG["batch_size"],
            time_steps=CONFIG["time_steps"]
        )

        # Build the exact sequence of experiments to run for this seed
        experiments = [("non_spiking_mean", None), ("spiking_rate", None)]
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
            metrics = train_baseline(
                experiment_mode=mode, 
                epochs=epochs, 
                train_loader=train_loader, 
                val_loader=val_loader, 
                test_loader=test_loader, 
                features=features,
                lambda_im=lam if lam is not None else 0.0  # Pass the specific lambda
            )

            # Save the final unbiased metrics for this seed
            # results[mode]["test_accs"].append(metrics["final_test_accuracy"])
            # results[mode]["times"].append(metrics["training_time"])
            # results[mode]["hidden_sr"].append(np.mean(metrics["hidden_spike_rate"])) # Average the spike rate across the whole training run

            results[dict_key]["test_accs"].append(metrics["final_test_accuracy"])
            results[dict_key]["times"].append(metrics["training_time"])
            results[dict_key]["hidden_sr"].append(np.mean(metrics["hidden_spike_rate"]))

            # if mode == "spiking_rate":
            #     results[mode]["output_sr"].append(np.mean(metrics["output_spike_rate"]))
            if mode in ["spiking_rate", "spiking_im"]:
                # results[mode]["output_sr"].append(np.mean(metrics["output_spike_rate"]))
                results[dict_key]["output_sr"].append(np.mean(metrics["output_spike_rate"]))

    # ==========================================
    # PRINT FINAL SCIENTIFIC SUMMARY
    # ==========================================
    print("\n\n" + "="*50)
    print(" FINAL BENCHMARK SUMMARY (Averaged over 5 Seeds)")
    print("="*50)

    # for mode in ["non_spiking_mean", "spiking_rate", "spiking_im"]:
    for mode in ["non_spiking_sum", "spiking_rate", "spiking_im"]:

        # avg_acc = np.mean(results[mode]["test_accs"])
        # std_acc = np.std(results[mode]["test_accs"])
        # avg_time = np.mean(results[mode]["times"])
        # avg_hidden_sr = np.mean(results[mode]["hidden_sr"])

        # print(f"\n[{mode.upper()}]")
        # print(f"  Final Test Accuracy  : {avg_acc:.2f}% ± {std_acc:.2f}%")
        # print(f"  Avg Training Time    : {avg_time:.2f} seconds")
        # print(f"  Avg Hidden Spike Rate: {avg_hidden_sr:.2f}%")
        # # if mode == "spiking_rate":
        # #     avg_out_sr = np.mean(results[mode]["output_sr"])
        # #     print(f"  Avg Output Spike Rate: {avg_out_sr:.2f}%")

        # # Both spiking models print their output spike rate
        # if mode in ["spiking_rate", "spiking_im"]:
        #     avg_out_sr = np.mean(results[mode]["output_sr"])
        #     print(f"  Avg Output Spike Rate: {avg_out_sr:.2f}%")

        for dict_key, metrics_data in results.items():
            avg_acc = np.mean(metrics_data["test_accs"])
            std_acc = np.std(metrics_data["test_accs"])
            avg_time = np.mean(metrics_data["times"])
            avg_hidden_sr = np.mean(metrics_data["hidden_sr"])

            print(f"\n[{dict_key.upper()}]")
            print(f"  Final Test Accuracy  : {avg_acc:.2f}% ± {std_acc:.2f}%")
            print(f"  Avg Training Time    : {avg_time:.2f} seconds")
            print(f"  Avg Hidden Spike Rate: {avg_hidden_sr:.2f}%")
            
            if "output_sr" in metrics_data:
                avg_out_sr = np.mean(metrics_data["output_sr"])
                print(f"  Avg Output Spike Rate: {avg_out_sr:.2f}%")

if __name__ == "__main__":
    run_experiments()