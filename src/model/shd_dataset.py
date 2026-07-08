import torch
import tonic
import tonic.transforms as transforms
from torch.utils.data import DataLoader, random_split
import os
import sys

# Constants for the SHD dataset
N_NEURONS = 700  # neurons (cochlear channels), polarity is always 1
N_CLASSES = 20   # 20 classes of German/English spoken digits (0-9)


def get_shd_dataloaders(
        data_dir: str = "./data",
        time_steps: int = 100,  # 100 discrete time bins (10ms resolution)
        batch_size: int = 256,  # 128 if 256 causes VRAM limitations
        num_workers: int = 4,   # 4 is optimal/safe for Windows multiprocessing
        reset_cache: bool = False,  # NEW: Toggle to force rebuild stale disk caches
):
    """
    Downloads and prepares SHD DataLoaders using the official dataset split.

    Args:
        data_dir (str): Path to store/load dataset files.
        time_steps (int): Number of time bins for discretization (100 bins over 1s audio).
        batch_size (int): Number of samples per batch.
        num_workers (int): Parallel threads for data loading.
        reset_cache (bool): If True, deletes existing disk cache and re-computes frames.

    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    os.makedirs(data_dir, exist_ok=True)

    # Transform to convert asynchronous events into frames [Time, Channels, Neurons]
    frame_transform = transforms.ToFrame(
        sensor_size=tonic.datasets.SHD.sensor_size,
        n_time_bins=time_steps,
    )

    # 1. Load the raw datasets WITHOUT applying the transform on-the-fly
    raw_train_set = tonic.datasets.SHD(save_to=data_dir, train=True)
    raw_test_set = tonic.datasets.SHD(save_to=data_dir, train=False)

    # 2. Wrap sets in DiskCachedDataset with explicit cache control!
    cache_path_train = os.path.join(data_dir, f"cache_train_t{time_steps}")
    cache_path_test = os.path.join(data_dir, f"cache_test_t{time_steps}")
    os.makedirs(cache_path_train, exist_ok=True)
    os.makedirs(cache_path_test, exist_ok=True)

    train_set_official = tonic.DiskCachedDataset(
        raw_train_set,
        transform=frame_transform,
        cache_path=cache_path_train,
        reset_cache=reset_cache  # Forces Tonic to wipe old files if True!
    )
    test_set = tonic.DiskCachedDataset(
        raw_test_set,
        transform=frame_transform,
        cache_path=cache_path_test,
        reset_cache=reset_cache  # Forces Tonic to wipe old files if True!
    )

    # 3. Split the Training set into Train/Validation (Standard 90/10 Split)
    train_size = int(0.9 * len(train_set_official))
    val_size = len(train_set_official) - train_size

    train_dataset, val_dataset = random_split(
        train_set_official,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(96)
    )

    # 4. Create DataLoaders
    is_windows = sys.platform.startswith('win')
    use_persistent = (num_workers > 0) and not is_windows

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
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


# def _collate_fn(batch):
#     frames, labels = zip(*batch)
#     frames = [torch.tensor(f, dtype=torch.float32).squeeze(1) for f in frames]
#     spikes = torch.stack(frames, dim=0).permute(1, 0, 2)
#     spikes = spikes.clamp(0, 1)
#     labels = torch.tensor(labels, dtype=torch.long)
#     return spikes, labels


def _collate_fn(batch):
    frames, labels = zip(*batch)
    frames = [torch.tensor(f, dtype=torch.float32).squeeze(1) for f in frames]
    spikes = torch.stack(frames, dim=0).permute(1, 0, 2)
    labels = torch.tensor(labels, dtype=torch.long)
    return spikes, labels

