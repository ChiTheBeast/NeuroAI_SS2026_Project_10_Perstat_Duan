import torch

from src.randman_dataset import get_randman_dataloaders, N_CLASSES, N_UNITS
from src.two_layer_MLP import TwoLayerSNN
from src.train import run_experiment

HIDDEN_SIZE  = 256
N_EPOCHS     = 30
BATCH_SIZE   = 32
LR           = 1e-3
N_SEEDS      = 3
LOSS_CONFIGS = ["spiking_ce", "spiking_im", "non_spiking_ce"]
SAVE_DIR     = "./results"

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Running Randman experiment — {N_EPOCHS} epochs, {N_SEEDS} seeds, {LOSS_CONFIGS}")

    train_loader, test_loader = get_randman_dataloaders(
        n_classes=N_CLASSES,
        n_units=N_UNITS,
        batch_size=BATCH_SIZE,
    )

    spikes, labels = next(iter(train_loader))
    print(f"Batch shape: {spikes.shape} | Labels: {labels.shape} | Classes: {labels.unique().tolist()}")

    def make_model_spiking():
        return TwoLayerSNN(N_UNITS, HIDDEN_SIZE, N_CLASSES, output_type="spiking")

    def make_model_non_spiking():
        return TwoLayerSNN(N_UNITS, HIDDEN_SIZE, N_CLASSES, output_type="non_spiking")

    def model_fn_for(config):
        if config == "non_spiking_ce":
            return make_model_non_spiking
        return make_model_spiking

    # Run each config separately so model_fn matches output_type
    for config in LOSS_CONFIGS:
        run_experiment(
            model_fn=model_fn_for(config),
            train_loader=train_loader,
            test_loader=test_loader,
            loss_configs=[config],
            n_seeds=N_SEEDS,
            n_epochs=N_EPOCHS,
            lr=LR,
            device=device,
            save_dir=SAVE_DIR,
            dataset_name="randman",
            num_classes=N_CLASSES,
            hidden_size=HIDDEN_SIZE,
        )
