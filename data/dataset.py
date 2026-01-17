import torch
from torch.utils.data import Dataset
import numpy as np

class ShortestPathDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        graph, source = self.X[idx]

        n = graph.shape[0]

        graph_flat = graph.flatten()
        source_onehot = np.zeros(n)
        source_onehot[source] = 1.0

        x = np.concatenate([graph_flat, source_onehot])
        y = self.y[idx]

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        )
