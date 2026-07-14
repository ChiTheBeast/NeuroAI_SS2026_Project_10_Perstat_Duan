import torch
import torch.optim as optim
import numpy as np
import json
import os
import csv

# Import your custom modules
from src.recurrent.recurrent_SNN import RecurrentSNN
from src.recurrent.shd_dataset import get_shd_dataloaders
from src.recurrent.SHD_training_validation import train_model
from src.recurrent.plot_results import (
    plot_experiment_comparison_curves,
    plot_peak_accuracy_bar,
    plot_test_accuracy_bar,
    plot_convergence_speed_curves,
    plot_accuracy_curve,
    plot_im_penalty_curve
)

# =====================================================================
# 1. MASTER CONTROL PANEL
# =====================================================================

DATA_CONFIG = {
    "data_dir": "./data",
    "time_steps": 100,  # 100 discrete time bins (10ms resolution per bin over 1000ms audio)
    "batch_size": 128,  # Reduce to 128 if VRAM runs out
    "num_workers": 8,  # Optimal/safe for Windows multiprocessing, 4 if there are problems with VRAM
    "reset_cache": False,    # Set to True ONCE if you modify preprocessing/transforms!

}

MODEL_CONFIG = {
    "input_size": 700,  # SHD (cochlear channels)
    "hidden_size": 128,  # Neurons per hidden layer
    "n_classes": 20,  # Spoken digit classes (0-9 English/German)
    "tau_decay": 0.85,  # Faster hidden decay
    "tau_out_decay": 0.99,  # Slow output integration decay - maybe change to 0.95 instead?
    "v_th": 1.0,  # Spiking firing threshold
    "surrogate": "superspike",  # Surrogate gradient approximation method
    "alpha": 100.0,  # Surrogate gradient steepness parameter
}

TRAIN_CONFIG = {
    "learning_rate": 2e-4,  # 1e-3,
    "epochs": 200,  # Maximum training epochs
    "patience": 20,  # Early stopping patience
    "sched_patience": 8,  # Learning rate decay patience
    "sched_factor": 0.5,  # Learning rate decay multiplier
    "target_accuracy": 70.0,  # Convergence speed benchmark target (%)
}

# The SWEEP MATRIX: All experimental variations to test sequentially
SWEEP_SEEDS = [3129, 1337, 67, 5892, 9060]  # 5 random seeds
SWEEP_LAYERS = [1]  # can be changed if more layers need to be tested

EXPERIMENTS = [
    {"name": "Non-Spiking", "output_type": "non_spiking", "use_im_loss": False, "lambda_val": 0.0},
    {"name": "Spiking", "output_type": "spiking", "use_im_loss": False, "lambda_val": 0.0},
    {"name": "Spiking + IM (L=0.1)", "output_type": "spiking", "use_im_loss": True, "lambda_val": 0.1},
    {"name": "Spiking + IM (L=2.0)", "output_type": "spiking", "use_im_loss": True, "lambda_val": 2.0}
]


# =====================================================================
# 2. UTILITY FUNCTIONS
# =====================================================================

def set_all_seeds(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =====================================================================
# 3. MAIN EXECUTION ENGINE
# =====================================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision('high')

    print("Initializing SHD Dataloaders...")
    train_loader, val_loader, test_loader = get_shd_dataloaders(
        data_dir=DATA_CONFIG["data_dir"],
        time_steps=DATA_CONFIG["time_steps"],
        batch_size=DATA_CONFIG["batch_size"],
        num_workers=DATA_CONFIG["num_workers"],
        reset_cache=DATA_CONFIG["reset_cache"],
    )

    master_log = {}
    cross_layer_im_means = {}
    cross_layer_im_stds = {}

    for num_layers in SWEEP_LAYERS:
        print(f"\n{'#' * 50}\nSTARTING ARCHITECTURE: {num_layers} HIDDEN LAYER(S)\n{'#' * 50}")

        curve_data_for_plot, peak_data_for_plot = {}, {}
        curve_std_for_plot, peak_std_for_plot = {}, {}
        test_data_for_plot, test_std_for_plot = {}, {}

        for exp in EXPERIMENTS:
            exp_name = exp["name"]
            print(f"\n{'=' * 40}\nRunning Config: {exp_name} | Layers: {num_layers}\n{'=' * 40}")

            all_test_accs, all_peak_val_accs, all_val_curves = [], [], []
            best_seed_val, best_seed_history, best_seed_test_acc, best_seed_id = 0.0, None, 0.0, None

            for i, seed in enumerate(SWEEP_SEEDS):
                print(f"\n--- Run {i + 1}/{len(SWEEP_SEEDS)} | Seed: {seed} ---")
                set_all_seeds(seed)

                model = RecurrentSNN(
                    input_size=MODEL_CONFIG["input_size"],
                    hidden_size=MODEL_CONFIG["hidden_size"],
                    n_classes=MODEL_CONFIG["n_classes"],
                    num_layers=num_layers,
                    tau_decay=MODEL_CONFIG["tau_decay"],
                    tau_out_decay=MODEL_CONFIG["tau_out_decay"],
                    v_th=MODEL_CONFIG["v_th"],
                    surrogate=MODEL_CONFIG["surrogate"],
                    alpha=MODEL_CONFIG["alpha"],
                    output_type=exp["output_type"],
                ).to(device)

                # optimizer = optim.Adam(model.parameters(), lr=TRAIN_CONFIG["learning_rate"])
                # scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                #     optimizer,
                #     mode='max',
                #     patience=TRAIN_CONFIG["sched_patience"],
                #     factor=TRAIN_CONFIG["sched_factor"]
                # )

                # AFTER (Zenke's Adamax configuration):
                optimizer = optim.Adamax(
                    model.parameters(),
                    lr=TRAIN_CONFIG["learning_rate"],
                    betas=(0.9, 0.999)
                )

                scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode='max',
                    patience=TRAIN_CONFIG["sched_patience"],
                    factor=TRAIN_CONFIG["sched_factor"]
                )

                model_save_path = f"results_recurrent/best_model_L{num_layers}_{exp_name.replace(' ', '')}_seed{seed}.pth"

                history, report, best_val_acc = train_model(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    test_loader=test_loader,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    device=device,
                    epochs=TRAIN_CONFIG["epochs"],
                    patience=TRAIN_CONFIG["patience"],
                    target_accuracy=TRAIN_CONFIG["target_accuracy"],
                    save_path=model_save_path,
                    use_im_loss=exp["use_im_loss"],
                    lambda_im=exp["lambda_val"]
                )

                final_test_accuracy = report["Final Test Accuracy"]
                all_test_accs.append(final_test_accuracy)
                all_peak_val_accs.append(best_val_acc)
                all_val_curves.append(history['val_acc'])

                # Summary update printed cleanly right after each seed completes
                print(
                    f"   [RESULT] Peak Val Acc: {best_val_acc:.2f}% | Final Held-Out Test Acc: {final_test_accuracy:.2f}%")

                if best_val_acc > best_seed_val:
                    best_seed_val, best_seed_history = best_val_acc, history
                    best_seed_test_acc, best_seed_id = final_test_accuracy, seed

            # Plotting & Logging for individual best seed run
            base_filename = f"L{num_layers}_{exp_name.replace(' ', '')}_BestSeed{best_seed_id}"
            plot_accuracy_curve(best_seed_history['train_acc'], best_seed_history['val_acc'], best_seed_test_acc,
                                f"results_recurrent/curve_acc_{base_filename}.png")

            if exp["use_im_loss"]:
                plot_im_penalty_curve(best_seed_history['reg_loss'], f"results_recurrent/curve_im_penalty_{base_filename}.png")

            mean_peak_val, std_peak_val = np.mean(all_peak_val_accs), np.std(all_peak_val_accs)
            peak_data_for_plot[exp_name], peak_std_for_plot[exp_name] = mean_peak_val, std_peak_val

            mean_test_val, std_test_val = np.mean(all_test_accs), np.std(all_test_accs)
            test_data_for_plot[exp_name], test_std_for_plot[exp_name] = mean_test_val, std_test_val

            max_epochs = max(len(c) for c in all_val_curves)
            padded_curves = [c + [c[-1]] * (max_epochs - len(c)) for c in all_val_curves]
            curve_data_for_plot[exp_name] = np.mean(padded_curves, axis=0).tolist()
            curve_std_for_plot[exp_name] = np.std(padded_curves, axis=0).tolist()

            if exp_name == "Spiking + IM (L=2.0)":
                cross_layer_im_means[f"{num_layers} Layers"] = curve_data_for_plot[exp_name]
                cross_layer_im_stds[f"{num_layers} Layers"] = curve_std_for_plot[exp_name]

            master_log[f"{num_layers}L_{exp_name}"] = {
                "mean_test_acc": mean_test_val, "std_test_acc": std_test_val,
                "mean_val_acc": mean_peak_val, "std_val_acc": std_peak_val,
                "best_seed_used_for_plot": best_seed_id
            }

        # # Generate layer-level comparison plots immediately after completing all experiments for this depth
        # plot_experiment_comparison_curves(curve_data_for_plot, curve_std_for_plot,
        #                                   save_path=f"results_recurrent/comparison_curve_{num_layers}_layers_ALL.png")

        lambda_curves = {k: v for k, v in curve_data_for_plot.items() if "IM" in k}
        lambda_stds = {k: v for k, v in curve_std_for_plot.items() if "IM" in k}
        plot_experiment_comparison_curves(lambda_curves, lambda_stds, metric_name='IM Loss Validation Acc',
                                          save_path=f"results_recurrent/comparison_curve_{num_layers}_layers_LAMBDAS_ONLY.png")

        plot_peak_accuracy_bar(peak_data_for_plot, peak_std_for_plot,
                               save_path=f"results_recurrent/peak_bar_{num_layers}_layers.png")

        # Plot Test Accuracy Bar Chart for this layer depth
        plot_test_accuracy_bar(
            test_data_for_plot,
            test_std_for_plot,
            save_path=f"results_recurrent/test_bar_{num_layers}_layers.png"
        )

        # Plot Convergence Speed Trajectory with Grey Uncertainty for this layer depth
        plot_convergence_speed_curves(
            curve_data_for_plot,
            curve_std_for_plot,
            target_accuracy=TRAIN_CONFIG["target_accuracy"],
            save_path=f"results_recurrent/convergence_speed_{num_layers}_layers.png"
        )

    plot_experiment_comparison_curves(cross_layer_im_means, cross_layer_im_stds,
                                      metric_name='IM (L=2.0) Accuracy by Depth',
                                      save_path='results_recurrent/comparison_curve_cross_layer_IM.png')

    with open("results_recurrent/final_master_experiment_results.json", "w") as f:
        json.dump(master_log, f, indent=4)

    with open("results_recurrent/final_master_summary_table.csv", mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(
            ["Configuration", "Mean Test Acc (%)", "Std Test Acc (%)", "Mean Val Acc (%)", "Std Val Acc (%)",
             "Best Plot Seed"])
        for config, stats in master_log.items():
            writer.writerow([config, f"{stats['mean_test_acc']:.2f}", f"{stats['std_test_acc']:.2f}",
                             f"{stats['mean_val_acc']:.2f}", f"{stats['std_val_acc']:.2f}",
                             stats['best_seed_used_for_plot']])

    print("\nAll experiments finished safely!")


if __name__ == "__main__":
    os.makedirs("results_recurrent", exist_ok=True)
    main()

