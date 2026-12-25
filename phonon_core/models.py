import torch
from torch import nn


class QResidualNet(nn.Module):
    """Predict a centered frequency curve from visible values, mask and q index."""
    def __init__(self, hidden=32):
        super().__init__()
        self.stem = nn.Conv1d(3, hidden, 5, padding=2)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv1d(hidden, hidden, 5, padding=2*d, dilation=d),
                          nn.GELU(), nn.Conv1d(hidden, hidden, 1))
            for d in [1, 2, 4, 8]])
        self.head = nn.Conv1d(hidden, 1, 1)

    def forward(self, x):
        h = torch.nn.functional.gelu(self.stem(x))
        for block in self.blocks:
            h = torch.nn.functional.gelu(h + block(h))
        return self.head(h)[:, 0]


def mlp_mapper(in_dim=12, hidden=64, out_dim=8):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                         nn.Linear(hidden, hidden), nn.GELU(),
                         nn.Linear(hidden, out_dim))
