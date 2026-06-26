import numpy as np
from src.baseline.train_baseline import train_baseline
from src.eval_acc_and_speed import set_seed
from src.baseline.randman_dataset import get_randman_loaders # <--- Moved here!


def run_experiments():
    # 5 Hardcoded seeds for scientific robustness
    seeds = [42, 100, 777, 1024, 2026]
    epochs = 100

    # Dictionary to aggregate results across all seeds
    results = {
        "non_spiking_mean": {"test_accs": [], "times": [], "hidden_sr": []},
        "non_spiking_sum": {"test_accs": [], "times": [], "hidden_sr": []},
        "spiking_rate":     {"test_accs": [], "times": [], "hidden_sr": [], "output_sr": []},
        "spiking_im":       {"test_accs": [], "times": [], "hidden_sr": [], "output_sr": []}
    }

    for seed in seeds:
        print(f"\n{'='*50}")
        print(f"============== RUNNING SEED: {seed} ==============")
        print(f"{'='*50}")

        # 1. GENERATE DATA ONCE PER SEED
        set_seed(seed) 
        train_loader, val_loader, test_loader, features = get_randman_loaders(batch_size=64, time_steps=50)

        # for mode in ["non_spiking_mean", "spiking_rate"]:
        # for mode in ["non_spiking_mean", "spiking_rate", "spiking_im"]:
        for mode in ["non_spiking_sum", "spiking_rate", "spiking_im"]:
            print(f"\n--- Training Model: {mode.upper()} ---")
            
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
                features=features
            )

            # Save the final unbiased metrics for this seed
            results[mode]["test_accs"].append(metrics["final_test_accuracy"])
            results[mode]["times"].append(metrics["training_time"])
            
            # Average the spike rate across the whole training run
            results[mode]["hidden_sr"].append(np.mean(metrics["hidden_spike_rate"]))
            # if mode == "spiking_rate":
            #     results[mode]["output_sr"].append(np.mean(metrics["output_spike_rate"]))
            if mode in ["spiking_rate", "spiking_im"]:
                results[mode]["output_sr"].append(np.mean(metrics["output_spike_rate"]))

    # ==========================================
    # PRINT FINAL SCIENTIFIC SUMMARY
    # ==========================================
    print("\n\n" + "="*50)
    print(" FINAL BENCHMARK SUMMARY (Averaged over 5 Seeds)")
    print("="*50)

    # for mode in ["non_spiking_mean", "spiking_rate", "spiking_im"]:
    for mode in ["non_spiking_sum", "spiking_rate", "spiking_im"]:

        avg_acc = np.mean(results[mode]["test_accs"])
        std_acc = np.std(results[mode]["test_accs"])
        avg_time = np.mean(results[mode]["times"])
        avg_hidden_sr = np.mean(results[mode]["hidden_sr"])

        print(f"\n[{mode.upper()}]")
        print(f"  Final Test Accuracy  : {avg_acc:.2f}% ± {std_acc:.2f}%")
        print(f"  Avg Training Time    : {avg_time:.2f} seconds")
        print(f"  Avg Hidden Spike Rate: {avg_hidden_sr:.2f}%")
        # if mode == "spiking_rate":
        #     avg_out_sr = np.mean(results[mode]["output_sr"])
        #     print(f"  Avg Output Spike Rate: {avg_out_sr:.2f}%")

        # Both spiking models print their output spike rate
        if mode in ["spiking_rate", "spiking_im"]:
            avg_out_sr = np.mean(results[mode]["output_sr"])
            print(f"  Avg Output Spike Rate: {avg_out_sr:.2f}%")

if __name__ == "__main__":
    run_experiments()