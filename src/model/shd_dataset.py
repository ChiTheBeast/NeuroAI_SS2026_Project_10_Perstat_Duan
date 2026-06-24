import torch
import tonic
import tonic.transforms as transforms
from torch.utils.data import DataLoader, random_split

N_NEURONS = 700
N_CLASSES = 20


def get_shd_dataloaders(  # version 2.0
        data_dir: str = "./data",
        time_steps: int = 100,
        batch_size: int = 128,  # Increased for efficiency
        num_workers: int = 4,  # Linux default
):
    """
    Returns DataLoaders for SHD with an 80/10/10 Train/Val/Test split.
    """
    frame_transform = transforms.ToFrame(
        sensor_size=tonic.datasets.SHD.sensor_size,
        n_time_bins=time_steps,
    )

    # 1. Load full datasets
    full_train_set = tonic.datasets.SHD(
        save_to=data_dir, train=True, transform=frame_transform
    )
    test_set = tonic.datasets.SHD(
        save_to=data_dir, train=False, transform=frame_transform
    )

    # 2. Split Training into Train (80%) and Val (10% of total original train)
    # The math: 80% train, 10% val, 10% remaining is effectively handled
    # by splitting the train set.
    train_size = int(0.8888 * len(full_train_set))  # Approx 80/90 of the train set
    val_size = len(full_train_set) - train_size
    train_dataset, val_dataset = random_split(
        full_train_set, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # 3. Create DataLoaders
    # Pin_memory=True is critical for fast CPU->GPU transfer
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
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
    Stack (frame_array, label) pairs into (spike_tensor, label_tensor).
    """
    frames, labels = zip(*batch)
    # Convert, squeeze, stack, and permute for SNN compatibility
    frames = [torch.tensor(f, dtype=torch.float32).squeeze(1) for f in frames]
    spikes = torch.stack(frames, dim=0).permute(1, 0, 2)
    spikes = spikes.clamp(0, 1)
    labels = torch.tensor(labels, dtype=torch.long)
    return spikes, labels