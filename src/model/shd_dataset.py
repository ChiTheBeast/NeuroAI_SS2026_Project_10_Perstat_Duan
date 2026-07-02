import torch
import tonic
import tonic.transforms as transforms
from torch.utils.data import DataLoader, random_split
import os

# Constants for the SHD dataset
N_NEURONS = 700  # neurons (cochlear channels), polarity is always 1 (no ON/OFF distinction)
N_CLASSES = 20  # 20 classes of German/English spoken digits (0-9)


def get_shd_dataloaders(
        data_dir: str = "./data",
        time_steps: int = 100,  # 100 ms
        batch_size: int = 256,  # 128 if 256 does not work
        num_workers: int = 8,  # Parallel threads for data loading
):
    """
    Downloads and prepares SHD DataLoaders using the official dataset split.
    Uses DiskCachable wrapper to pre-bin audio and eliminate CPU loading bottlenecks.
    """

    # Transform to convert asynchronous events into frames [Time, Channels, Neurons]
    frame_transform = transforms.ToFrame(
        sensor_size=tonic.datasets.SHD.sensor_size,
        n_time_bins=time_steps,
    )

    # 1. Load the raw datasets WITHOUT the transform
    raw_train_set = tonic.datasets.SHD(save_to=data_dir, train=True)
    raw_test_set = tonic.datasets.SHD(save_to=data_dir, train=False)

    # 2. Wrap sets in DiskCachedDataset to execute and save the transform to disk ONCE
    # This prevents the CPU from re-binning raw timestamps on every single mini-batch!
    cache_path_train = os.path.join(data_dir, f"shd_cache_train_t{time_steps}")
    cache_path_test = os.path.join(data_dir, f"shd_cache_test_t{time_steps}")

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
    # We use a fixed seed for reproducibility.
    train_size = int(0.9 * len(train_set_official))
    val_size = len(train_set_official) - train_size

    train_dataset, val_dataset = random_split(
        train_set_official,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(98)
    )

    # 4. Create DataLoaders
    # persistent_workers=True keeps the 8 threads alive between epochs to prevent startup lag
    use_persistent = (num_workers > 0)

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


