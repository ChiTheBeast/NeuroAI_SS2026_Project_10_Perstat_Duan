import numpy as np
from src.baseline.train_baseline import train_baseline
from src.eval_acc_and_speed import set_seed

# def main():
#     # 1. Define our experimental controls
#     seeds = [42, 100, 2026, 777, 999]
#     experiments = ["non_spiking_mean", "spiking_rate"]
#     epochs = 15
    
#     # Dictionary to store the results: { "experiment_name": [acc1, acc2, ...] }
#     results = {exp: [] for exp in experiments}

#     print("==================================================")
#     print(" STARTING ROBUSTNESS BENCHMARK (5 SEEDS)")
#     print("==================================================")

#     # 2. Loop through all experiments and seeds
#     for exp in experiments:
#         print(f"\n>> Running Experiment: {exp.upper()}")
        
#         for seed in seeds:
#             print(f"   -> Testing Seed: {seed}...", end=" ", flush=True)
            
#             # Run the training engine
#             peak_acc = train_baseline(experiment_mode=exp, epochs=epochs, seed=seed)
            
#             results[exp].append(peak_acc)
#             print(f"Peak Accuracy: {peak_acc:.2f}%")

#     # 3. Print the Final Report
#     print("\n\n==================================================")
#     print(" FINAL BENCHMARK RESULTS")
#     print("==================================================")
    
#     for exp in experiments:
#         acc_list = results[exp]
#         mean_acc = np.mean(acc_list)
#         std_acc = np.std(acc_list)
        
#         print(f"[{exp.upper()}]")
#         print(f"  - Individual Seeds: {acc_list}")
#         print(f"  - Average Accuracy: {mean_acc:.2f}% ± {std_acc:.2f}%\n")

# if __name__ == "__main__":
#     main()

# def run_experiment_suite():
#     # 5 Hardcoded Seeds for Robustness
#     SEEDS = [42, 100, 777, 2026, 999]
#     EPOCHS = 15
    
#     # Storage for averaging
#     results_non_spiking = {"peak_acc": [], "hidden_rate": [], "output_rate": []}
#     results_spiking = {"peak_acc": [], "hidden_rate": [], "output_rate": []}

#     print(f"{'='*60}")
#     print(" STARTING NEUROAI PHASE 1: ROBUSTNESS BENCHMARK")
#     print(f" Testing {len(SEEDS)} seeds: {SEEDS}")
#     print(f"{'='*60}\n")

#     for seed in SEEDS:
#         print(f"--- RUNNING SEED: {seed} ---")
        
#         # 1. Non-Spiking Baseline
#         set_global_seed(seed) # Lock the universe
#         print(" Training NON_SPIKING_MEAN...")
#         res_ns = train_baseline(experiment_mode="non_spiking_mean", epochs=EPOCHS)
        
#         # 2. Spiking Baseline
#         set_global_seed(seed) # Lock the universe exactly the same way
#         print(" Training SPIKING_RATE...")
#         res_s = train_baseline(experiment_mode="spiking_rate", epochs=EPOCHS)
        
#         # Extract metrics for averaging (converting string percentages back to floats)
#         results_non_spiking["peak_acc"].append(float(res_ns["report"]["Peak Accuracy Achieved"].strip('%')))
#         results_non_spiking["hidden_rate"].append(res_ns["avg_hidden_spike_rate"])
#         results_non_spiking["output_rate"].append(res_ns["avg_output_spike_rate"])
        
#         results_spiking["peak_acc"].append(float(res_s["report"]["Peak Accuracy Achieved"].strip('%')))
#         results_spiking["hidden_rate"].append(res_s["avg_hidden_spike_rate"])
#         results_spiking["output_rate"].append(res_s["avg_output_spike_rate"])
        
#         print(" Seed Complete.\n")

#     # --- PRINT FINAL AVERAGED REPORT ---
#     print(f"{'='*60}")
#     print(" FINAL PHASE 1 RESULTS (AVERAGED OVER 5 SEEDS)")
#     print(f"{'='*60}")
    
#     print("\n[NON-SPIKING BASELINE]")
#     print(f"  - Avg Peak Accuracy:       {np.mean(results_non_spiking['peak_acc']):.2f}% (±{np.std(results_non_spiking['peak_acc']):.2f}%)")
#     print(f"  - Avg Hidden Spike Rate:   {np.mean(results_non_spiking['hidden_rate']) * 100:.2f}%")
#     print(f"  - Avg Output Spike Rate:   {np.mean(results_non_spiking['output_rate']) * 100:.2f}%")

#     print("\n[SPIKING BASELINE]")
#     print(f"  - Avg Peak Accuracy:       {np.mean(results_spiking['peak_acc']):.2f}% (±{np.std(results_spiking['peak_acc']):.2f}%)")
#     print(f"  - Avg Hidden Spike Rate:   {np.mean(results_spiking['hidden_rate']) * 100:.2f}%")
#     print(f"  - Avg Output Spike Rate:   {np.mean(results_spiking['output_rate']) * 100:.2f}%")
#     print(f"{'='*60}")

# if __name__ == "__main__":
#     run_experiment_suite()

def run_experiments():
    # 5 Hardcoded seeds for scientific robustness
    seeds = [42, 100, 777, 1024, 2026]
    epochs = 15

    # Dictionary to aggregate results across all seeds
    results = {
        "non_spiking_mean": {"test_accs": [], "times": [], "hidden_sr": []},
        "spiking_rate":     {"test_accs": [], "times": [], "hidden_sr": [], "output_sr": []},
        "spiking_im":       {"test_accs": [], "times": [], "hidden_sr": [], "output_sr": []}
    }

    for seed in seeds:
        print(f"\n{'='*50}")
        print(f"============== RUNNING SEED: {seed} ==============")
        print(f"{'='*50}")

        # for mode in ["non_spiking_mean", "spiking_rate"]:
        for mode in ["non_spiking_mean", "spiking_rate", "spiking_im"]:
            print(f"\n--- Training Model: {mode.upper()} ---")
            
            # CRITICAL: We reset the seed right before training!
            # This guarantees that the NON_SPIKING and SPIKING networks 
            # get the EXACT same dataset manifold and the EXACT same starting weights.
            set_seed(seed) 
            
            metrics = train_baseline(experiment_mode=mode, epochs=epochs)

            # Save the final unbiased metrics for this seed
            results[mode]["test_accs"].append(metrics["final_test_accuracy"])
            results[mode]["times"].append(metrics["training_time"])
            
            # Average the spike rate across the whole training run
            results[mode]["hidden_sr"].append(np.mean(metrics["hidden_spike_rate"]))
            if mode == "spiking_rate":
                results[mode]["output_sr"].append(np.mean(metrics["output_spike_rate"]))

    # ==========================================
    # PRINT FINAL SCIENTIFIC SUMMARY
    # ==========================================
    print("\n\n" + "="*50)
    print(" FINAL BENCHMARK SUMMARY (Averaged over 5 Seeds)")
    print("="*50)

    for mode in ["non_spiking_mean", "spiking_rate", "spiking_im"]:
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