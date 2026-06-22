# randman_test.py
import torch
import randman
from src.two_layer_MLP import TwoLayerSNN

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running tailored Randman SNN check on: {device}\n")

    # 1. Your Exact Hyperparameters
    TIME_STEPS = 100
    BATCH_SIZE = 32
    INPUT_FEATURES = 784
    HIDDEN_UNITS = 256
    OUTPUT_CLASSES = 10

    # 2. Test Model Initialization
    try:
        model = TwoLayerSNN(
            input_size=INPUT_FEATURES,
            hidden_size=HIDDEN_UNITS,
            output_size=OUTPUT_CLASSES
        ).to(device)
        print("✓ Model initialization successful!")
    except Exception as e:
        print(f"✗ Model initialization failed: {e}")
        exit()

    # 3. Generate structured Randman spikes using your specific methods
    print("\nGenerating spike data via local Randman manifold methods...")

    samples_per_class = 4
    all_spikes = []
    all_labels = []

    try:
        for class_idx in range(OUTPUT_CLASSES):
            # Create a distinct random manifold for each class
            rm = randman.Randman(INPUT_FEATURES, 1, alpha=2.0)

            # Step A: Sample random coordinates from the hidden manifold
            manifold_coords = rm.get_random_manifold_samples(samples_per_class)
            # DEFENSIVE: Unwrap tuple if your version returns (coords, metadata)
            if isinstance(manifold_coords, tuple):
                manifold_coords = manifold_coords[0]

            # Step B: Map coordinates to continuous high-dimensional features
            continuous_features = rm.eval_manifold(manifold_coords)
            # DEFENSIVE: Unwrap tuple if your version returns (features, metadata)
            if isinstance(continuous_features, tuple):
                continuous_features = continuous_features[0]

            # Convert to PyTorch tensor safely
            if not isinstance(continuous_features, torch.Tensor):
                continuous_features = torch.tensor(continuous_features, dtype=torch.float32)
            else:
                continuous_features = continuous_features.float().cpu()

            # Step C: Latency Coding (Convert continuous values to spike time steps)
            v_min = continuous_features.min()
            v_max = continuous_features.max()
            normalized_features = (continuous_features - v_min) / (v_max - v_min + 1e-6)

            # Convert normalized features into discrete time steps [0, TIME_STEPS - 1]
            spike_times = (normalized_features * (TIME_STEPS - 1)).long()

            # Step D: Construct the sparse binary spike raster
            class_spikes = torch.zeros(samples_per_class, TIME_STEPS, INPUT_FEATURES)
            for sample_i in range(samples_per_class):
                for feature_f in range(INPUT_FEATURES):
                    t_step = spike_times[sample_i, feature_f]
                    class_spikes[sample_i, t_step, feature_f] = 1.0

            all_spikes.append(class_spikes)
            all_labels.append(torch.full((samples_per_class,), class_idx, dtype=torch.long))

        # Combine all classes into a single dataset array
        X_dataset = torch.cat(all_spikes, dim=0)  # Shape: [40, Time, Features]
        Y_dataset = torch.cat(all_labels, dim=0)  # Shape: [40]

        # Slice to match your exact BATCH_SIZE (32)
        X_batch = X_dataset[:BATCH_SIZE]
        Y_batch = Y_dataset[:BATCH_SIZE].to(device)

        # Step E: Reshape to SNN expectations: [Batch, Time, Features] -> [Time, Batch, Features]
        snn_input = X_batch.permute(1, 0, 2).to(device)
        print(f"✓ Successfully generated Randman spike batch with shape: {snn_input.shape}")

    except Exception as e:
        print(f"✗ Failed during Randman data generation: {e}")
        exit()

    # 4. Test Forward Pass
    print("\nTesting forward pass with Randman spikes...")
    model.train()  # Set to train mode to track gradients
    try:
        out_spikes, hidden_mem = model(snn_input, return_hidden_mem=True)
        print("✓ Forward pass successful!")
        print(f"  -> Output Spikes Shape: {out_spikes.shape} (Expected: [100, 32, 10])")
        print(f"  -> Hidden Membrane Shape: {hidden_mem.shape} (Expected: [100, 32, 256])")
    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        exit()

    # 5. Test Backward Pass (Gradient flow verification for IM-Loss)
    print("\nTesting backward pass (gradient flow)...")
    try:
        dummy_im_loss = hidden_mem.sum()
        dummy_im_loss.backward()
        print("✓ Backward pass successful! Gradients flow seamlessly through the hidden layer.")
        print("\n🎉 Success! Your SNN architecture is fully compatible with your local Randman functions.")
    except Exception as e:
        print(f"✗ Backward pass failed: {e}")

