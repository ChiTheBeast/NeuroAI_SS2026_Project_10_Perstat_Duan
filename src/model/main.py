import torch
import torch.optim as optim
import numpy as np
import json
import os
import csv

# Import your custom files
from src.model.recurrent_SNN import RecurrentSNN
from src.model.shd_dataset import get_shd_dataloaders
from src.model.SHD_training_validation import train_model
from src.model.plot_results import plot_experiment_comparison_curves, plot_peak_accuracy_bar, plot_accuracy_curve, \
    plot_im_penalty_curve


def set_all_seeds(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # torch.backends.cudnn.deterministic = False
    # torch.backends.cudnn.benchmark = True


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision('high')

    seeds = [3129, 1337, 67, 5792, 9060]
    layer_configs = [1, 2, 3]

    print("Initializing SHD Dataloaders... (This might take a moment to download/process)")
    train_loader, val_loader, test_loader = get_shd_dataloaders(
        data_dir="./data",
        time_steps=100,
        batch_size=256
    )

    experiments = [
        {"name": "Non-Spiking", "output_type": "non_spiking", "use_im_loss": False, "lambda_val": 0.0},
        {"name": "Spiking", "output_type": "spiking", "use_im_loss": False, "lambda_val": 0.0},
        {"name": "Spiking + IM (L=0.1)", "output_type": "spiking", "use_im_loss": True, "lambda_val": 0.1},
        {"name": "Spiking + IM (L=2.0)", "output_type": "spiking", "use_im_loss": True, "lambda_val": 2.0}
    ]

    master_log = {}

    # --- NEW: Trackers for the Cross-Layer Plot ---
    cross_layer_im_means = {}
    cross_layer_im_stds = {}

    for num_layers in layer_configs:
        print(f"\n{'#' * 50}")
        print(f"STARTING ARCHITECTURE: {num_layers} HIDDEN LAYER(S)")
        print(f"{'#' * 50}")

        curve_data_for_plot = {}
        peak_data_for_plot = {}
        curve_std_for_plot = {}
        peak_std_for_plot = {}

        for exp in experiments:
            exp_name = exp["name"]
            print(f"\n{'=' * 40}\nRunning Config: {exp_name} | Layers: {num_layers}\n{'=' * 40}")

            all_test_accs = []
            all_peak_val_accs = []
            all_val_curves = []

            best_seed_val = 0.0
            best_seed_history = None
            best_seed_test_acc = 0.0
            best_seed_id = None

            for i, seed in enumerate(seeds):
                print(f"--- Run {i + 1}/{len(seeds)} | Seed: {seed} ---")
                set_all_seeds(seed)

                model = RecurrentSNN(
                    input_size=700,
                    hidden_size=128,
                    n_classes=20,
                    num_layers=num_layers,
                    tau_decay=0.9,
                    v_th=1.0,
                    surrogate="superspike",
                    output_type=exp["output_type"]
                ).to(device)

                # # Compile the temporal loop into optimized fused CUDA kernels
                # if hasattr(torch, "compile"):
                #     print("Compiling model with PyTorch 2.0 Inductor...")
                #     model = torch.compile(model)

                optimizer = optim.Adam(model.parameters(), lr=1e-3)
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

                model_save_path = f"results/best_model_L{num_layers}_{exp_name.replace(' ', '')}_seed{seed}.pth"

                history, report, best_val_acc = train_model(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    test_loader=test_loader,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    device=device,
                    epochs=100,
                    patience=10,
                    save_path=model_save_path,
                    use_im_loss=exp["use_im_loss"],
                    lambda_im=exp["lambda_val"]
                )

                final_test_accuracy = report["Final Test Accuracy"]

                all_test_accs.append(final_test_accuracy)
                all_peak_val_accs.append(best_val_acc)
                all_val_curves.append(history['val_acc'])

                if best_val_acc > best_seed_val:
                    best_seed_val = best_val_acc
                    best_seed_history = history
                    best_seed_test_acc = final_test_accuracy
                    best_seed_id = seed

            print(f"Generating detailed curve plots for the best seed ({best_seed_id})...")
            base_filename = f"L{num_layers}_{exp_name.replace(' ', '')}_BestSeed{best_seed_id}"

            plot_accuracy_curve(
                train_acc_list=best_seed_history['train_acc'],
                val_acc_list=best_seed_history['val_acc'],
                test_acc=best_seed_test_acc,
                save_path=f"results/curve_acc_{base_filename}.png"
            )

            if exp["use_im_loss"]:
                plot_im_penalty_curve(
                    im_loss_list=best_seed_history['reg_loss'],
                    save_path=f"results/curve_im_penalty_{base_filename}.png"
                )

            # Process Results for this Config (Mean and Std Dev)
            mean_peak_val = np.mean(all_peak_val_accs)
            std_peak_val = np.std(all_peak_val_accs)
            peak_data_for_plot[exp_name] = mean_peak_val
            peak_std_for_plot[exp_name] = std_peak_val

            max_epochs = max(len(curve) for curve in all_val_curves)
            padded_curves = [curve + [curve[-1]] * (max_epochs - len(curve)) for curve in all_val_curves]

            curve_data_for_plot[exp_name] = np.mean(padded_curves, axis=0).tolist()
            curve_std_for_plot[exp_name] = np.std(padded_curves, axis=0).tolist()

            # --- NEW: Catch the IM (L=2.0) data for the Cross-Layer Plot ---
            if exp_name == "Spiking + IM (L=2.0)":
                cross_layer_im_means[f"{num_layers} Layers"] = curve_data_for_plot[exp_name]
                cross_layer_im_stds[f"{num_layers} Layers"] = curve_std_for_plot[exp_name]

            master_log[f"{num_layers}L_{exp_name}"] = {
                "mean_test_acc": np.mean(all_test_accs),
                "std_test_acc": np.std(all_test_accs),
                "mean_val_acc": mean_peak_val,
                "std_val_acc": std_peak_val,
                "best_seed_used_for_plot": best_seed_id
            }

        # --- 10. GENERATE AGGREGATED COMPARISON PLOTS ---
        print(f"\nGenerating comparison plots for {num_layers} Layer(s)...")

        plot_experiment_comparison_curves(
            mean_dict=curve_data_for_plot,
            std_dict=curve_std_for_plot,
            save_path=f"results/comparison_curve_{num_layers}_layers_ALL.png"
        )

        lambda_curves = {k: v for k, v in curve_data_for_plot.items() if "IM" in k}
        lambda_stds = {k: v for k, v in curve_std_for_plot.items() if "IM" in k}
        plot_experiment_comparison_curves(
            mean_dict=lambda_curves,
            std_dict=lambda_stds,
            metric_name='IM Loss Validation Acc',
            save_path=f"results/comparison_curve_{num_layers}_layers_LAMBDAS_ONLY.png"
        )

        plot_peak_accuracy_bar(
            peak_means=peak_data_for_plot,
            peak_stds=peak_std_for_plot,
            save_path=f"results/peak_bar_{num_layers}_layers.png"
        )

    # --- NEW: 11. GENERATE THE CROSS-LAYER PLOT ---
    print("\nGenerating Cross-Layer Depth Comparison Plot...")
    plot_experiment_comparison_curves(
        mean_dict=cross_layer_im_means,
        std_dict=cross_layer_im_stds,
        metric_name='IM (L=2.0) Accuracy by Depth',
        save_path='results/comparison_curve_cross_layer_IM.png'
    )

    # 12. Final Save (JSON)
    with open("results/final_master_experiment_results.json", "w") as f:
        json.dump(master_log, f, indent=4)

    # 13. Final Save (CSV for Excel/Thesis)
    csv_file = "results/final_master_summary_table.csv"
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(
            ["Configuration", "Mean Test Acc (%)", "Std Test Acc (%)", "Mean Val Acc (%)", "Std Val Acc (%)",
             "Best Plot Seed"])
        for config, stats in master_log.items():
            writer.writerow([
                config,
                f"{stats['mean_test_acc']:.2f}",
                f"{stats['std_test_acc']:.2f}",
                f"{stats['mean_val_acc']:.2f}",
                f"{stats['std_val_acc']:.2f}",
                stats['best_seed_used_for_plot']
            ])

    print("\nAll experiments finished. Results safely stored in /results folder!")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    main()

