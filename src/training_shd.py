import torch

from src.shd_dataset import get_shd_dataloaders, N_NEURONS, N_CLASSES
from src.recurrent_snn import RecurrentSNN
from src.train import run_experiment

HIDDEN_SIZE  = 128
TIME_STEPS   = 100
N_EPOCHS     = 50
BATCH_SIZE   = 32
LR           = 1e-3
N_SEEDS      = 3
LOSS_CONFIGS = ["spiking_ce", "spiking_im", "non_spiking_ce"]
DATA_DIR     = "./data"
SAVE_DIR     = "./results"

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Running SHD experiment — {N_EPOCHS} epochs, {N_SEEDS} seeds, {LOSS_CONFIGS}")

    train_loader, test_loader = get_shd_dataloaders(
        data_dir=DATA_DIR,
        time_steps=TIME_STEPS,
        batch_size=BATCH_SIZE,
    )

    spikes, labels = next(iter(train_loader))
    print(f"Batch shape: {spikes.shape} | Labels: {labels.shape} | Classes range: [{labels.min()}, {labels.max()}]")

    def make_model_spiking():
        return RecurrentSNN(N_NEURONS, HIDDEN_SIZE, N_CLASSES, output_type="spiking")

    def make_model_non_spiking():
        return RecurrentSNN(N_NEURONS, HIDDEN_SIZE, N_CLASSES, output_type="non_spiking")

    def model_fn_for(config):
        if config == "non_spiking_ce":
            return make_model_non_spiking
        return make_model_spiking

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
            dataset_name="shd",
            num_classes=N_CLASSES,
            hidden_size=HIDDEN_SIZE,
        )
