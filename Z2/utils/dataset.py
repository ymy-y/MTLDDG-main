import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class ProteinDataset(Dataset):
    def __init__(self, features, labels, feature_file=None):
        if isinstance(features, pd.DataFrame):
            features = features.values
        if isinstance(labels, pd.Series):
            labels = labels.values

        features = features.astype(np.float32)
        labels = labels.astype(np.float32)

        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)
        self.feature_file = feature_file

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

