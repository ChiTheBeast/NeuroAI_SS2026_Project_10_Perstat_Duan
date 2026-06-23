import os

import h5py
import numpy as np
import torch
import tonic
import tonic.transforms as transforms
from torch.utils.data import DataLoader

"""
SHD (Spiking Heidelberg Digits) Dataset Loader

SHD is a neuromorphic speech dataset: spoken digits (0-9) in English and German,
encoded as spike trains from a simulated 700-channel cochlear model.

Key properties:
  - 700 input neurons (cochlear channels), polarity is always 1 (no ON/OFF distinction)
  - 20 classes: digits 0-9 in English + digits 0-9 in German
  - ~8,156 training samples, ~2,264 test samples
  - Each sample is a variable-length sequence of events (t, x, p)
  - Events are in microseconds; typical sample duration ≈ 1 second

Events dtype: [('t', int64), ('x', int64), ('p', int64)]
  - t: timestamp in microseconds
  - x: neuron index [0, 699]
  - p: polarity, always 1

For SNN training we bin events into discrete time steps using ToFrame,
producing a [T, 700] dense tensor per sample.
"""

N_NEURONS = 700
N_CLASSES = 20


def get_shd_dataloaders(
    data_dir: str = "./data",
    time_steps: int = 100,
    batch_size: int = 64,
    num_workers: int = 0,
):
    """
    Download (if needed) and return DataLoaders for SHD train and test splits.

    Args:
        data_dir:    Directory where the dataset will be cached.
        time_steps:  Number of time bins to split each sample into (T dimension).
        batch_size:  Batch size for both loaders.
        num_workers: Workers for DataLoader (keep 0 on macOS to avoid h5py issues).

    Returns:
        train_loader, test_loader — each yields (spike_tensor, label) batches,
        where spike_tensor has shape [T, batch_size, N_NEURONS].
    """
    frame_transform = transforms.ToFrame(
        sensor_size=tonic.datasets.SHD.sensor_size,
        n_time_bins=time_steps,
    )

    train_set = tonic.datasets.SHD(
        save_to=data_dir, train=True, transform=frame_transform
    )
    test_set = tonic.datasets.SHD(
        save_to=data_dir, train=False, transform=frame_transform
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate_fn,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate_fn,
        num_workers=num_workers,
    )

    return train_loader, test_loader


def _collate_fn(batch):
    """
    Stack (frame_array, label) pairs into (spike_tensor, label_tensor).

    ToFrame returns a numpy array of shape [T, C, H, W] = [T, 1, 1, 700].
    We squeeze it to [T, 700] and stack the batch into [T, B, 700]
    before permuting to [T, B, 700] which is what LIFNeuron expects.
    """
    frames, labels = zip(*batch)
    # Each frame: [T, 1, 1, 700] → squeeze → [T, 700]
    frames = [torch.tensor(f, dtype=torch.float32).squeeze(1).squeeze(1) for f in frames]
    # Stack along a new batch dim → [B, T, 700] → permute → [T, B, 700]
    spikes = torch.stack(frames, dim=0).permute(1, 0, 2)
    # Clamp so each bin is binary (ToFrame can produce >1 if multiple spikes land in a bin)
    spikes = spikes.clamp(0, 1)
    labels = torch.tensor(labels, dtype=torch.long)
    return spikes, labels


def explore_shd(data_dir: str = "./data", time_steps: int = 100):
    """
    Print key properties of the SHD dataset — useful as a first look.
    Downloads the dataset if not already cached.
    """
    frame_transform = transforms.ToFrame(
        sensor_size=tonic.datasets.SHD.sensor_size,
        n_time_bins=time_steps,
    )

    train_set = tonic.datasets.SHD(save_to=data_dir, train=True, transform=frame_transform)
    test_set = tonic.datasets.SHD(save_to=data_dir, train=False, transform=frame_transform)

    print("=" * 50)
    print("SHD Dataset Summary")
    print("=" * 50)
    print(f"  Input neurons  : {N_NEURONS}")
    print(f"  Classes        : {N_CLASSES}  (digits 0-9 in English + German)")
    print(f"  Class labels   : {[c.decode() for c in train_set.classes]}")
    print(f"  Train samples  : {len(train_set)}")
    print(f"  Test samples   : {len(test_set)}")
    print(f"  Time bins (T)  : {time_steps}")
    print(f"  Sensor size    : {tonic.datasets.SHD.sensor_size}  (x=700, y=1, p=1)")
    print(f"  Events dtype   : {tonic.datasets.SHD.dtype}")

    sample_frame, sample_label = train_set[0]
    sample_tensor = torch.tensor(sample_frame, dtype=torch.float32).squeeze(1).squeeze(1)
    total_spikes = sample_tensor.sum().item()
    active_neurons = (sample_tensor.sum(0) > 0).sum().item()

    print()
    print("  First training sample:")
    print(f"    Label          : {sample_label}  ({train_set.classes[sample_label].decode()})")
    print(f"    Frame shape    : {sample_tensor.shape}  [T x N_neurons]")
    print(f"    Total spikes   : {int(total_spikes)}")
    print(f"    Active neurons : {active_neurons} / {N_NEURONS}")
    print(f"    Sparsity       : {1 - total_spikes / (time_steps * N_NEURONS):.3f}")
    print("=" * 50)


def analyze_time_resolution(data_dir: str = "./data", n_samples: int = 200):
    """
    Analyze how the choice of T (time bins) affects information density for SHD.

    SHD samples are ~1 second of speech encoded as spike events in microseconds.
    ToFrame divides each sample's full duration into T equal bins regardless of
    the actual sample length, so T controls temporal resolution.

    Trade-offs:
      - T too small (e.g. 25):  multiple spikes collapse into one bin → information
        loss through over-binning; network sees coarse temporal structure only.
      - T too large (e.g. 500): each bin is very narrow → most bins are empty,
        gradient signal becomes very sparse and training slows.
      - T = 100–128: standard in SHD literature (Cramer et al. 2020, Zenke lab
        benchmarks). Balances temporal resolution against sparsity.

    Recommendation: use T=100 as the default. T=128 is a reasonable alternative
    if you want a power-of-two value for hardware efficiency.

    This function loads n_samples from the training set at several T values and
    prints sparsity and average spike count per bin to support the choice.
    Requires the dataset to be downloaded first (see explore_shd).
    """
    candidate_T = [25, 50, 100, 128, 250]

    # Load raw events directly to avoid re-downloading per T value
    raw_set = tonic.datasets.SHD(save_to=data_dir, train=True, transform=None)
    h5_path = os.path.join(raw_set.location_on_system, raw_set.data_filename)

    print("=" * 60)
    print("SHD Time Resolution Analysis")
    print(f"Sampling {n_samples} training examples across T values")
    print("=" * 60)
    print(f"{'T':>6}  {'sparsity':>10}  {'spikes/bin':>12}  {'active neurons/step':>20}")
    print("-" * 60)

    with h5py.File(h5_path, "r") as f:
        times_list  = [f["spikes/times"][i] for i in range(n_samples)]
        units_list  = [f["spikes/units"][i] for i in range(n_samples)]

    for T in candidate_T:
        frame_transform = transforms.ToFrame(
            sensor_size=tonic.datasets.SHD.sensor_size,
            n_time_bins=T,
        )
        total_spikes, total_cells, total_active = 0, 0, 0

        for times, units in zip(times_list, units_list):
            events = tonic.io.make_structured_array(
                times * 1e6, units, 1, dtype=tonic.datasets.SHD.dtype
            )
            frame = frame_transform(events).squeeze(1).squeeze(1)  # [T, 700]
            frame = np.clip(frame, 0, 1)
            total_spikes += frame.sum()
            total_cells  += T * N_NEURONS
            total_active += (frame.sum(axis=1) > 0).sum()

        sparsity      = 1.0 - total_spikes / total_cells
        spikes_per_bin = total_spikes / (n_samples * T)
        active_per_step = total_active / (n_samples * T)
        marker = " ← recommended" if T == 100 else ""
        print(f"{T:>6}  {sparsity:>10.4f}  {spikes_per_bin:>12.2f}  {active_per_step:>20.2f}{marker}")

    print("=" * 60)
    print("Conclusion: T=100 chosen for shd_dataset.py default.")
    print("  - Sparsity stays high (good for SNN energy efficiency)")
    print("  - Enough bins to capture sub-phoneme temporal patterns")
    print("  - Matches Cramer et al. 2020 and Zenke lab SHD benchmarks")
    print("=" * 60)


if __name__ == "__main__":
    explore_shd(data_dir="./data", time_steps=100)
