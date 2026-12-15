"""Step 3 (experiment 4): a small 1D CNN over the WHOLE time-normalised clip.

Why (diagnosis from experiment 3): the arm-slot signal sits around the release, a
few frames out of 90. The baseline MLP cuts the clip into five 30-frame windows and
averages their predictions, so three of the five votes come from windows that never
see the release. Here the model sees all 90 frames at once:

    (T, F) -> Conv1d(F, 32, k=5) -> ReLU -> Conv1d(32, 32, k=5) -> ReLU
           -> max over time -> Dropout -> Linear(32, classes)

The temporal convolutions turn every short stretch of motion into 32 detectors;
max-pooling over time keeps, for each detector, its strongest response wherever it
happens, so the model can rely on the release frames without knowing where they are.
About 20k parameters (the baseline MLP has ~390k) because there are only ~18 clips
per training fold.

Training details (fixed before running the CV, identical for every config):
  * inputs standardised per channel with the training fold's mean / std
  * augmentation: random 80-frame crop of the 90 frames (+-5 frames timing jitter,
    which also covers the release detector being a few frames off); test uses all 90
  * Adam, lr 1e-3, weight decay 1e-4, batch 8, 150 epochs, last epoch kept

Usage: imported by p5_cross_validate.py (configs with model="cnn").
"""

import numpy as np
import torch
import torch.nn as nn

CNN_EPOCHS = 150
CNN_BATCH = 8
CNN_LR = 1e-3
CNN_WEIGHT_DECAY = 1e-4
CROP = 80
CHANNELS = 32
KERNEL = 5


class ArmSlotCNN(nn.Module):
    def __init__(self, in_features, num_classes, mean=None, std=None):
        super().__init__()
        self.register_buffer("mean", torch.zeros(in_features) if mean is None else torch.as_tensor(mean))
        self.register_buffer("std", torch.ones(in_features) if std is None else torch.as_tensor(std))
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, CHANNELS, KERNEL, padding=KERNEL // 2), nn.ReLU(),
            nn.Conv1d(CHANNELS, CHANNELS, KERNEL, padding=KERNEL // 2), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(CHANNELS, num_classes))

    def forward(self, x):                      # x: (B, T, F)
        x = (x - self.mean) / self.std
        h = self.conv(x.transpose(1, 2))       # (B, C, T)
        return self.head(h.amax(dim=2))        # max over time -> (B, classes)


def train_cnn(X, y, num_classes, seed):
    """X: (N, T, F) whole clips, y: (N,). Returns the model after the last epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mean = X.reshape(-1, X.shape[2]).mean(axis=0)
    std = X.reshape(-1, X.shape[2]).std(axis=0) + 1e-6
    model = ArmSlotCNN(X.shape[2], num_classes, mean.astype(np.float32), std.astype(np.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=CNN_LR, weight_decay=CNN_WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    model.train()
    for _ in range(CNN_EPOCHS):
        order = rng.permutation(len(X))
        for i in range(0, len(X), CNN_BATCH):
            idx = order[i:i + CNN_BATCH]
            starts = rng.integers(0, X.shape[1] - CROP + 1, size=len(idx))
            xb = torch.stack([Xt[j, s:s + CROP] for j, s in zip(idx, starts)])
            optimizer.zero_grad()
            criterion(model(xb), yt[idx]).backward()
            optimizer.step()
    model.eval()
    return model
