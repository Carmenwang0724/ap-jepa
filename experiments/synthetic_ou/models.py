import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, d_obs, d_latent, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_obs, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, d_latent),
        )

    def forward(self, x):
        return self.net(x)


class DiagonalPredictor(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d) * 0.5)

    def forward(self, y):
        return self.w * y
