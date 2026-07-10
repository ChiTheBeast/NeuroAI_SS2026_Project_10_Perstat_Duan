import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
# from randman import Randman 
from randman import make_classification_dataset

class RandmanDataset(Dataset):
    # def __init__(self, n_classes=10, n_samples=1000, dim=2, time_steps=100):
    def __init__(self, n_classes=10, n_samples=1000, dim_manifold=2, dim_embedding=10, time_steps=50):  # split n_samples to 80/10/10 
        """
        Generates a Randman dataset and bins it into dense PyTorch tensors.
        """
        self.time_steps = time_steps
        self.n_classes = n_classes
        
        print(f"Generating Randman dataset ({n_samples} samples, {n_classes} classes)...")
        # # Initialize Randman manifold
        # rm = Randman(n_classes=n_classes, dim=dim, alpha=2.0)
        
        # # Randman usually returns (X, y) where X contains spike times
        # # Depending on the specific randman version, this generates the raw data
        # X_raw, y_raw = rm.make_classification_dataset(n_samples)
        

        # 2. Randman's function expects samples *per class*, so we divide your total target
        samples_per_class = n_samples // n_classes
        
        # 3. Use the standalone function to generate the raw data
        X_raw, y_raw = make_classification_dataset(
            nb_classes=n_classes,
            nb_samples_per_class=samples_per_class,
            alpha=2.0,
            dim_manifold=dim_manifold,
            dim_embedding_space=dim_embedding)

        # --- DATA STANDARDIZATION LOGIC ---
        # Normalize the manifolds to a [0, 1] scale using Min-Max scaling
        X_min = X_raw.min(axis=0)
        X_max = X_raw.max(axis=0)
        # Adding 1e-7 prevents division by zero if a dimension is perfectly flat
        X_raw = (X_raw - X_min) / (X_max - X_min + 1e-7)

        # Convert raw spikes to dense binary tensors: [Samples, Time_steps, Features]
        # (You may need to adjust the feature dimension based on Randman's exact output shape)
        self.features = X_raw.shape[-1]
        self.X = self._bin_spikes(X_raw)
        self.y = torch.tensor(y_raw, dtype=torch.long)

    def _bin_spikes(self, X_raw):
        """
        Converts raw spike timings/analog values into a binary spike tensor.
        Shape out: [Samples, Time_Steps, Features]
        """
        # Note: If randman already returns dense tensors, you can bypass this.
        # This is a generic dense binner.
        X_tensor = torch.tensor(X_raw, dtype=torch.float32)
        
        # If X_tensor lacks a time dimension, we expand it and simulate Poisson 
        # or just repeat the input current. (Randman can output both depending on args)
        if len(X_tensor.shape) == 2: 
            # Expand to [Samples, Time_steps, Features]
            X_tensor = X_tensor.unsqueeze(1).repeat(1, self.time_steps, 1)
            
        return X_tensor

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# def get_randman_loaders(batch_size=32, time_steps=50): # timestep 100 or 50? seems the acc of 100 is better than 50.
#     dataset = RandmanDataset(time_steps=time_steps)

#     # --- 80/10/10 SPLIT LOGIC ---
#     total_size = len(dataset)
#     train_size = int(0.8 * total_size)
#     val_size = int(0.1 * total_size)
#     test_size = total_size - train_size - val_size 
    
#     train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
#         dataset, [train_size, val_size, test_size]
#     )
    
#     # Note: We now return 3 loaders!
#     train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
#     val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=True)
#     test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=True)
    
#     return train_loader, val_loader, test_loader, dataset.features
# Change the get_randman_loaders signature and logic at the bottom of the file

def get_randman_loaders(n_samples=5000, batch_size=32, time_steps=50): 
    # Pass n_samples into the dataset!
    dataset = RandmanDataset(n_samples=n_samples, time_steps=time_steps)
    
    # --- 70/15/15 SPLIT LOGIC ---
    total_size = len(dataset)
    train_size = int(0.70 * total_size)
    val_size = int(0.15 * total_size)
    test_size = total_size - train_size - val_size 
    
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=True)
    
    return train_loader, val_loader, test_loader, dataset.features