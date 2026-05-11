"""PyTorch Dataset and DataLoader for precomputed 52-dimensional MFCC features."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset


class MFCCFeatureDataset(Dataset):
    """Dataset wrapper for already extracted MFCC statistical features."""

    def __init__(self, X, y):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)
        if self.X.ndim != 2 or self.X.shape[1] != 52:
            raise ValueError(f"Expected X shape [num_samples, 52], got {tuple(self.X.shape)}")
        if self.y.ndim != 1 or len(self.y) != len(self.X):
            raise ValueError(f"Expected y shape [num_samples], got {tuple(self.y.shape)}")

    def __len__(self):
        """Return the number of samples."""
        return len(self.X)

    def __getitem__(self, index):
        """Return one feature vector shaped [52] and its integer label."""
        return self.X[index], self.y[index]


def create_data_loader(X, y, batch_size: int, shuffle: bool):
    """Create a PyTorch DataLoader from precomputed features and labels."""
    dataset = MFCCFeatureDataset(X, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
