import torch
import tonic
import tonic.transforms as transforms
from torch.utils.data import DataLoader, random_split

# Constants for the SHD dataset
N_NEURONS = 700  # neurons (cochlear channels), polarity is always 1 (no ON/OFF distinction)
N_CLASSES = 20  # 20 classes of German/English spoken digits (0-9)


def get_shd_dataloaders(
        data_dir: str = "./data",
        time_steps: int = 100,  # 100 ms
        batch_size: int = 256,  # 128 if 256 does not work
        num_workers: int = 8,  # can be changed if this is not suitable
):
    """
    Downloads and prepares SHD DataLoaders using the official dataset split.

    Strategy:
    - Official Training Data: Split into Train (90%) and Validation (10%) sets.
      This allows for model tuning and early stopping without 'seeing' the test data.
    - Official Test Data: Left untouched as the final held-out benchmark.

    Args:
        data_dir (str): Path to store/load dataset files.
        time_steps (int): Number of time bins for discretization (100ms window).
        batch_size (int): Number of samples per batch.
        num_workers (int): Parallel threads for data loading.

    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """

    # Transform to convert asynchronous events into frames [Time, Channels, Neurons]
    frame_transform = transforms.ToFrame(
        sensor_size=tonic.datasets.SHD.sensor_size,
        n_time_bins=time_steps,
    )

    # 1. Load the official sets
    # These automatically download to data_dir if not present.
    train_set_official = tonic.datasets.SHD(
        save_to=data_dir, train=True, transform=frame_transform
    )
    test_set = tonic.datasets.SHD(
        save_to=data_dir, train=False, transform=frame_transform
    )

    # 2. Split the Training set into Train/Validation
    # We use a fixed seed for reproducibility.
    train_size = int(0.9 * len(train_set_official))
    val_size = len(train_set_official) - train_size

    train_dataset, val_dataset = random_split(
        train_set_official,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(98)
    )

    # 3. Create DataLoaders
    # Pin_memory=True speeds up transfer to GPU.
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # Shuffle training data for model generalization
        collate_fn=_collate_fn,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate_fn,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate_fn,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader


def _collate_fn(batch):
    """
    Custom collate function for SNN data preparation.

    The batch from tonic is a list of tuples (frame_array, label).
    - frame_array: [Time, 1, 700]
    - labels: int

    Returns:
    - spikes: [Time, Batch, Neurons] (Standard format for SNNs)
    - labels: [Batch]
    """
    frames, labels = zip(*batch)

    # Convert frames to float32 and squeeze the channel dimension: [Time, 1, 700] -> [Time, 700]
    frames = [torch.tensor(f, dtype=torch.float32).squeeze(1) for f in frames]

    # Stack: [Batch, Time, Neurons] -> Permute: [Time, Batch, Neurons]
    spikes = torch.stack(frames, dim=0).permute(1, 0, 2)

    # Clamp to binary (0 or 1) to ensure discrete spikes
    spikes = spikes.clamp(0, 1)

    # Convert labels to long for loss calculation
    labels = torch.tensor(labels, dtype=torch.long)

    return spikes, labels  # do we need here more parameters?


