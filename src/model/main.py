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
from src.model.plot_results import plot_experiment_comparison_curves, plot_peak_accuracy_bar, plot_accuracy_curve, \
    plot_im_penalty_curve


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

    # this should optimize our running time if we run it on RTX 4070Ti
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision('high')

    # We use 5 seeds for a statistically significant baseline
    seeds = [3129, 1337, 67, 5792, 9060]  # generated with np.random.randint()
    layer_configs = [1, 2, 3]

    # 2. Load Data (Done ONCE outside the loop to save massive amounts of time)
    print("Initializing SHD Dataloaders... (This might take a moment to download/process)")
    train_loader, val_loader, test_loader = get_shd_dataloaders(
        data_dir="./data",
        time_steps=100,
        batch_size=256  # Safe default to prevent CUDA OutOfMemory errors - change to 128 if there are errors!
    )

    # Define our 3 target experiments
    experiments = [
        {"name": "Non-Spiking", "output_type": "non_spiking", "use_im_loss": False},
        {"name": "Spiking", "output_type": "spiking", "use_im_loss": False},
        {"name": "Spiking + IM Loss", "output_type": "spiking", "use_im_loss": True}
    ]

    master_log = {}

    # 3. Outer Loop: Number of Layers
    for num_layers in layer_configs:
        print(f"\n{'#' * 50}")
        print(f"STARTING ARCHITECTURE: {num_layers} HIDDEN LAYER(S)")
        print(f"{'#' * 50}")

        curve_data_for_plot = {}
        peak_data_for_plot = {}

        # 4. Middle Loop: Experiment Type
        for exp in experiments:
            exp_name = exp["name"]
            print(f"\n{'=' * 40}\nRunning Config: {exp_name} | Layers: {num_layers}\n{'=' * 40}")

            all_test_accs = []
            all_peak_val_accs = []
            all_val_curves = []

            # --- NEW: Trackers to find the BEST seed for this configuration ---
            best_seed_val = 0.0
            best_seed_history = None
            best_seed_test_acc = 0.0
            best_seed_id = None

            # 5. The Multi-Seed Experiment Loop (Inner Loop)
            for i, seed in enumerate(seeds):
                print(f"--- Run {i + 1}/{len(seeds)} | Seed: {seed} ---")

                # Lock the seed before initializing ANYTHING
                set_all_seeds(seed)

                # 6. Initialize a FRESH model per seed
                model = RecurrentSNN(
                    input_size=700,  # SHD Cochlear channels
                    hidden_size=128,  # Width of your network
                    n_classes=20,  # SHD Target classes
                    num_layers=num_layers,
                    tau_decay=0.9,
                    v_th=1.0,
                    surrogate="superspike",
                    output_type=exp["output_type"]
                ).to(device)

                # 7. Initialize FRESH Optimizer and Scheduler
                optimizer = optim.Adam(model.parameters(), lr=1e-3)
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

                # Define a unique save path for this specific seed inside the results folder
                model_save_path = f"results/best_model_L{num_layers}_{exp_name.replace(' ', '')}_seed{seed}.pth"

                # 8. Run your training function
                history, report, best_val_acc = train_model(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    test_loader=test_loader,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    device=device,
                    epochs=100,  # Start with 100, relying on early stopping
                    patience=10,
                    save_path=model_save_path,
                    use_im_loss=exp["use_im_loss"]
                )

                final_test_accuracy = report["Final Test Accuracy"]

                # Record the final metrics for this seed for the master log
                all_test_accs.append(final_test_accuracy)
                all_peak_val_accs.append(best_val_acc)
                all_val_curves.append(history['val_acc'])

                # --- NEW: Check if this is the best seed we've seen so far ---
                if best_val_acc > best_seed_val:
                    best_seed_val = best_val_acc
                    best_seed_history = history
                    best_seed_test_acc = final_test_accuracy
                    best_seed_id = seed

            # --- 9. INDIVIDUAL RUN PLOTS (ONLY FOR THE BEST SEED) ---
            print(f"Generating detailed curve plots for the best seed ({best_seed_id})...")
            base_filename = f"L{num_layers}_{exp_name.replace(' ', '')}_BestSeed{best_seed_id}"

            # Plot 1: Train vs Val vs Test Curve for the champion seed
            plot_accuracy_curve(
                train_acc_list=best_seed_history['train_acc'],
                val_acc_list=best_seed_history['val_acc'],
                test_acc=best_seed_test_acc,
                save_path=f"results/curve_acc_{base_filename}.png"
            )

            # Plot 2: IM Penalty Curve (Only generated if IM Loss is active)
            if exp["use_im_loss"]:
                plot_im_penalty_curve(
                    im_loss_list=best_seed_history['reg_loss'],
                    save_path=f"results/curve_im_penalty_{base_filename}.png"
                )

            # --- Process Results for this Config (Averaging all 5 seeds) ---
            mean_peak_val = np.mean(all_peak_val_accs)
            peak_data_for_plot[exp_name] = mean_peak_val

            # Average the curves (padding shorter ones with their final value due to early stopping)
            max_epochs = max(len(curve) for curve in all_val_curves)
            padded_curves = [curve + [curve[-1]] * (max_epochs - len(curve)) for curve in all_val_curves]
            avg_val_curve = np.mean(padded_curves, axis=0).tolist()
            curve_data_for_plot[exp_name] = avg_val_curve

            # Save to Master Log
            master_log[f"{num_layers}L_{exp_name}"] = {
                "mean_test_acc": np.mean(all_test_accs),
                "std_test_acc": np.std(all_test_accs),
                "mean_val_acc": mean_peak_val,
                "best_seed_used_for_plot": best_seed_id
            }

        # --- 10. GENERATE AGGREGATED COMPARISON PLOTS (Per Layer Depth) ---
        print(f"\nGenerating comparison plots for {num_layers} Layer(s)...")
        plot_experiment_comparison_curves(
            curve_data_for_plot,
            save_path=f"results/comparison_curve_{num_layers}_layers.png"
        )
        plot_peak_accuracy_bar(
            peak_data_for_plot,
            save_path=f"results/peak_bar_{num_layers}_layers.png"
        )

    # 11. Final Save
    with open("results/final_master_experiment_results.json", "w") as f:
        json.dump(master_log, f, indent=4)
    print("\nAll experiments finished. Master log, best-run graphs, and comparison plots saved in /results folder!")


if __name__ == "__main__":
    # Create results folder if it doesn't exist
    os.makedirs("results", exist_ok=True)
    main()



