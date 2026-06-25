import numpy as np
from src.baseline.train_baseline import train_baseline

def main():
    # 1. Define our experimental controls
    seeds = [42, 100, 2026, 777, 999]
    experiments = ["non_spiking_mean", "spiking_rate"]
    epochs = 15
    
    # Dictionary to store the results: { "experiment_name": [acc1, acc2, ...] }
    results = {exp: [] for exp in experiments}

    print("==================================================")
    print(" STARTING ROBUSTNESS BENCHMARK (5 SEEDS)")
    print("==================================================")

    # 2. Loop through all experiments and seeds
    for exp in experiments:
        print(f"\n>> Running Experiment: {exp.upper()}")
        
        for seed in seeds:
            print(f"   -> Testing Seed: {seed}...", end=" ", flush=True)
            
            # Run the training engine
            peak_acc = train_baseline(experiment_mode=exp, epochs=epochs, seed=seed)
            
            results[exp].append(peak_acc)
            print(f"Peak Accuracy: {peak_acc:.2f}%")

    # 3. Print the Final Report
    print("\n\n==================================================")
    print(" FINAL BENCHMARK RESULTS")
    print("==================================================")
    
    for exp in experiments:
        acc_list = results[exp]
        mean_acc = np.mean(acc_list)
        std_acc = np.std(acc_list)
        
        print(f"[{exp.upper()}]")
        print(f"  - Individual Seeds: {acc_list}")
        print(f"  - Average Accuracy: {mean_acc:.2f}% ± {std_acc:.2f}%\n")

if __name__ == "__main__":
    main()