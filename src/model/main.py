import torch
import torch.optim as optim
import numpy as np
import json
import os


# Import your custom files (Adjust these to match your file names)
# from model import SpikingMLP
# from data_loader import get_dataloaders
# from train import train_model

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
    # 1. Hardware & Experiment Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

    # We use 5 seeds for a statistically significant baseline
    seeds = [42, 123, 456, 789, 999]

    # Placeholder for your dataloaders
    # train_loader, val_loader, test_loader = get_dataloaders(batch_size=128)

    # Store results across all seeds
    all_test_accs = []
    all_peak_val_accs = []
    experiment_log = {}

    # 2. The Multi-Seed Experiment Loop
    for i, seed in enumerate(seeds):
        print(f"\n{'=' * 40}")
        print(f"Starting Run {i + 1}/{len(seeds)} | Seed: {seed}")
        print(f"{'=' * 40}")

        # Lock the seed before initializing ANYTHING
        set_all_seeds(seed)

        # 3. Initialize a FRESH model, optimizer, and scheduler per seed
        # model = SpikingMLP(input_size=784, hidden_size=128, output_size=10).to(device)

        # We must re-instantiate the optimizer here so momentum doesn't carry over!
        # optimizer = optim.Adam(model.parameters(), lr=1e-3)

        # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3)

        # Define a unique save path for this specific seed
        model_save_path = f"best_model_seed_{seed}.pth"

        # 4. Run your training function
        """
        history, report, best_val_acc = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            epochs=100,
            patience=10, # Give it a bit more patience for SNNs
            save_path=model_save_path
        )
        """

        # NOTE: Remove the placeholder variables below once you uncomment the real code above
        report = {"Final Test Accuracy": 0.0}
        best_val_acc = 0.0
        history = {}

        # 5. Record the final metrics for this seed
        final_test_acc = report["Final Test Accuracy"]
        all_test_accs.append(final_test_acc)
        all_peak_val_accs.append(best_val_acc)

        experiment_log[f"seed_{seed}"] = {
            "test_acc": final_test_acc,
            "val_acc": best_val_acc,
            "history": history
        }

    # 6. Calculate and Print Final Statistical Results
    print(f"\n{'=' * 40}")
    print("FINAL EXPERIMENT RESULTS")
    print(f"{'=' * 40}")

    mean_test = np.mean(all_test_accs)
    std_test = np.std(all_test_accs)
    mean_val = np.mean(all_peak_val_accs)

    print(f"Test Accuracy:  {mean_test:.2f}% ± {std_test:.2f}%")
    print(f"Peak Val Acc:   {mean_val:.2f}%")

    # 7. Save the aggregate results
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