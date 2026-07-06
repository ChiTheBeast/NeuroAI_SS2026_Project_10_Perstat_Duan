import torch
import tonic
import tonic.transforms as transforms
from torch.utils.data import DataLoader, random_split
import os
import sys

# Constants for the SHD dataset
N_NEURONS = 700  # neurons (cochlear channels), polarity is always 1 (no ON/OFF distinction)
N_CLASSES = 20  # 20 classes of German/English spoken digits (0-9)


def get_shd_dataloaders(
        data_dir: str = "./data",
        time_steps: int = 100,  # 10 ms - bcs one single sample is 1000 ms long, 1000/100 = 10
        batch_size: int = 256,  # 128 if 256 does not work
        num_workers: int = 4,
):
    """
    Downloads and prepares SHD DataLoaders using the official dataset split.

    Strategy:
    - Official Training Data: Split into Train (90%) and Validation (10%) sets.
      This allows for model tuning and early stopping without 'seeing' the test data.
    - Official Test Data: Left untouched as the final held-out benchmark.
    - Disk Caching: Pre-bins audio frames to SSD on first run to eliminate CPU bottlenecks.

    Args:
        data_dir (str): Path to store/load dataset files.
        time_steps (int): Number of time bins for discretization (100ms window).
        batch_size (int): Number of samples per batch.
        num_workers (int): Parallel threads for data loading.

    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    os.makedirs(data_dir, exist_ok=True)

    # Transform to convert asynchronous events into frames [Time, Channels, Neurons]
    frame_transform = transforms.ToFrame(
        sensor_size=tonic.datasets.SHD.sensor_size,
        n_time_bins=time_steps,
    )

    # 1. Load the raw datasets WITHOUT applying the transform on-the-fly - downloads
    raw_train_set = tonic.datasets.SHD(save_to=data_dir, train=True)
    raw_test_set = tonic.datasets.SHD(save_to=data_dir, train=False)

    # 2. Wrap sets in DiskCachedDataset so the CPU only bins timestamps ONCE!
    cache_path_train = os.path.join(data_dir, f"cache_train_t{time_steps}")
    cache_path_test = os.path.join(data_dir, f"cache_test_t{time_steps}")
    os.makedirs(cache_path_train, exist_ok=True)
    os.makedirs(cache_path_test, exist_ok=True)

    train_set_official = tonic.DiskCachedDataset(
        raw_train_set,
        transform=frame_transform,
        cache_path=cache_path_train
    )
    test_set = tonic.DiskCachedDataset(
        raw_test_set,
        transform=frame_transform,
        cache_path=cache_path_test
    )

    # 3. Split the Training set into Train/Validation
    train_size = int(0.9 * len(train_set_official))
    val_size = len(train_set_official) - train_size

    train_dataset, val_dataset = random_split(
        train_set_official,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(98)  # seed for splitting the training data set into validation + train
    )

    # 4. Create DataLoaders
    # Windows compatibility check to prevent multiprocessing worker crashes
    is_windows = sys.platform.startswith('win')
    use_persistent = (num_workers > 0) and not is_windows

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # Shuffle training data for model generalization
        collate_fn=_collate_fn,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=use_persistent
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate_fn,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=use_persistent
    )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate_fn,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=use_persistent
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

    return spikes, labels

