import torch
from torch.utils.data import DataLoader, TensorDataset
import randman

N_CLASSES  = 10
N_UNITS    = 100   # input neurons
N_SAMPLES  = 100   # samples per class
T          = 100   # time steps


def get_randman_dataloaders(
    n_classes: int = N_CLASSES,
    n_units: int = N_UNITS,
    n_samples: int = N_SAMPLES,
    time_steps: int = T,
    batch_size: int = 32,
    train_frac: float = 0.8,
    seed: int = 0,
):
    """
    Generate Randman spike train data and return train/test DataLoaders.

    Each class gets its own random manifold. Firing probabilities from the
    manifold are used to sample Bernoulli spikes over `time_steps` bins,
    producing [T, B, n_units] tensors matching LIFNeuron input format.

    Args:
        n_classes:   Number of classes (default 10).
        n_units:     Input neurons / embedding dimension (default 100).
        n_samples:   Samples per class (default 100 → 1000 total).
        time_steps:  Time bins T (default 100).
        batch_size:  DataLoader batch size.
        train_frac:  Fraction of data used for training (default 0.8).
        seed:        Global seed for reproducibility.

    Returns:
        train_loader, test_loader — each yields ([T, B, n_units], [B]) batches.
    """
    torch.manual_seed(seed)

    all_spikes = []
    all_labels = []

    for cls in range(n_classes):
        rm = randman.Randman(n_units, 1, alpha=2.0, seed=seed + cls)
        _, rates = rm.get_random_manifold_samples(n_samples)  # [n_samples, n_units]
        rates = rates.clamp(0.0, 1.0)

        # Sample Bernoulli spikes for each time step: [T, n_samples, n_units]
        spikes = torch.bernoulli(rates.unsqueeze(0).expand(time_steps, -1, -1))

        all_spikes.append(spikes)                                           # [T, N, n_units]
        all_labels.append(torch.full((n_samples,), cls, dtype=torch.long))

    # [T, total_samples, n_units] and [total_samples]
    all_spikes = torch.cat(all_spikes, dim=1)
    all_labels = torch.cat(all_labels, dim=0)

    # Shuffle
    perm = torch.randperm(all_spikes.size(1))
    all_spikes = all_spikes[:, perm, :]
    all_labels = all_labels[perm]

    # Train / test split — transpose to [total, T, n_units] for TensorDataset, then back
    n_total  = all_spikes.size(1)
    n_train  = int(n_total * train_frac)

    # Store as [total, T, n_units], collate will permute back to [T, B, n_units]
    spikes_t = all_spikes.permute(1, 0, 2)  # [total, T, n_units]

    train_ds = TensorDataset(spikes_t[:n_train],  all_labels[:n_train])
    test_ds  = TensorDataset(spikes_t[n_train:],  all_labels[n_train:])

    def collate(batch):
        s, l = zip(*batch)
        return torch.stack(s).permute(1, 0, 2), torch.stack(l)  # [T, B, n_units], [B]

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  collate_fn=collate)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, collate_fn=collate)

    return train_loader, test_loader
