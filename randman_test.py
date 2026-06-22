# test_randman.py
import torch
from randman import Randman
from src.two_layer_MLP import TwoLayerSNN  # Imports your model from models.py

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running sanity check on: {device}")

    # 1. Hyperparameters
    TIME_STEPS = 100
    BATCH_SIZE = 32
    INPUT_FEATURES = 784
    HIDDEN_UNITS = 256
    OUTPUT_CLASSES = 10

    # 2. Initialize Network from the other file
    model = TwoLayerSNN(
        input_size=INPUT_FEATURES,
        hidden_size=HIDDEN_UNITS,
        output_size=OUTPUT_CLASSES
    ).to(device)

    # 3. Generate structured Randman spikes
    rm_generator = Randman(OUTPUT_CLASSES, 1, INPUT_FEATURES, alpha=2.0)
    X_raw, Y_raw = rm_generator.make_spike_rasters(nb_samples_per_class=4, nb_steps=TIME_STEPS)

    # Trim to batch size and transform shape to [Time, Batch, Features]
    snn_input = torch.tensor(X_raw[:BATCH_SIZE], dtype=torch.float32).permute(1, 0, 2).to(device)

    # 4. Forward Pass Check
    model.train()
    out_spikes, hidden_mem = model(snn_input, return_hidden_mem=True)
    print(f"Forward pass successful! Output spikes shape: {out_spikes.shape}")

    # 5. Gradient Check (Crucial for IM-Loss)
    try:
        dummy_im_loss = hidden_mem.sum()
        dummy_im_loss.backward()
        print("Backward pass successful! Gradients flow through the hidden layer membrane.")
    except Exception as e:
        print(f"Gradient flow failed: {e}")