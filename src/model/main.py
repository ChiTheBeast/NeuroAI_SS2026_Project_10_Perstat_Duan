import torch
import torch.optim as optim
import numpy as np
import json
import os

# Import your custom files
# (Ensure the paths match your directory structure, e.g., src.models...)
from src.model.recurrent_SNN import RecurrentSNN
from src.model.shd_dataset import get_shd_dataloaders
from src.model.SHD_training_validation import train_model


def set_all_seeds(seed):
    """
    Locks down all random number generators to ensure 100% reproducibility.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    # Force PyTorch to use deterministic algorithms
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    # 1. Hardware Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

    # We use 5 seeds for a statistically significant baseline
    seeds = [42, 123, 456, 789, 999]

    # 2. Load Data (Done ONCE outside the loop to save massive amounts of time)
    print("Initializing SHD Dataloaders... (This might take a moment to download/process)")
    train_loader, val_loader, test_loader = get_shd_dataloaders(
        data_dir="./data",
        time_steps=100,
        batch_size=128  # Safe default to prevent CUDA OutOfMemory errors
    )

    # Store results across all seeds
    all_test_accs = []
    all_peak_val_accs = []
    experiment_log = {}

    # 3. The Multi-Seed Experiment Loop
    for i, seed in enumerate(seeds):
        print(f"\n{'=' * 40}")
        print(f"Starting Run {i + 1}/{len(seeds)} | Seed: {seed}")
        print(f"{'=' * 40}")

        # Lock the seed before initializing ANYTHING
        set_all_seeds(seed)

        # 4. Initialize a FRESH model per seed
        model = RecurrentSNN(
            input_size=700,      # SHD Cochlear channels
            hidden_size=128,     # Width of your network
            n_classes=20,        # SHD Target classes
            num_layers=1,        # Change to 2 or 3 to test deeper recurrent dynamics!
            tau_decay=0.9,
            v_th=1.0,
            surrogate="superspike",
            output_type="spiking"
        ).to(device)

        # 5. Initialize FRESH Optimizer and Scheduler
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

        # Define a unique save path for this specific seed
        model_save_path = f"best_model_seed_{seed}.pth"

        # 6. Run your training function
        history, report, best_val_acc = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            epochs=50,       # Start with 50 for testing, increase later if not converging
            patience=10,     # Patience of 10 is good for SNNs since they can be noisy
            save_path=model_save_path
        )

        # 7. Record the final metrics for this seed
        final_test_acc = report["Final Test Accuracy"]
        all_test_accs.append(final_test_acc)
        all_peak_val_accs.append(best_val_acc)

        experiment_log[f"seed_{seed}"] = {
            "test_acc": final_test_acc,
            "val_acc": best_val_acc,
            "history": history
        }

    # 8. Calculate and Print Final Statistical Results
    print(f"\n{'=' * 40}")
    print("FINAL EXPERIMENT RESULTS")
    print(f"{'=' * 40}")

    mean_test = np.mean(all_test_accs)
    std_test = np.std(all_test_accs)
    mean_val = np.mean(all_peak_val_accs)

    print(f"Test Accuracy:  {mean_test:.2f}% ± {std_test:.2f}%")
    print(f"Peak Val Acc:   {mean_val:.2f}%")

    # 9. Save the aggregate results
    experiment_log["aggregate_stats"] = {
        "mean_test_acc": mean_test,
        "std_test_acc": std_test,
        "mean_val_acc": mean_val
    }

    with open("final_experiment_results.json", "w") as f:
        json.dump(experiment_log, f, indent=4)

    print("Aggregate results saved to 'final_experiment_results.json'")

if __name__ == "__main__":
    main()