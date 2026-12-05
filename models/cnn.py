import torch
import torch.nn as nn


class MultiScaleConvBlock(nn.Module):
    """Parallel 1D convolutions with different kernel sizes, concatenated.

    Small kernels capture very local patterns (turns), larger ones capture
    helix-length context. Residual connection + LayerNorm over channels.
    """

    def __init__(self, channels: int, kernel_sizes=(3, 7, 11), dropout: float = 0.2):
        super().__init__()
        branch = channels // len(kernel_sizes)
        self.convs = nn.ModuleList(
            nn.Conv1d(channels, branch, k, padding=k // 2) for k in kernel_sizes
        )
        self.proj = nn.Conv1d(branch * len(kernel_sizes), channels, 1)
        self.norm = nn.LayerNorm(channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        # x: (B, C, L), mask: (B, L)
        h = torch.cat([conv(x) for conv in self.convs], dim=1)
        h = self.drop(self.act(self.proj(h)))
        x = self.norm((x + h).transpose(1, 2)).transpose(1, 2)
        return x * mask.unsqueeze(1)  # keep padding at zero


class CNN1D(nn.Module):
    def __init__(self, in_dim, num_classes=8, channels=192, n_blocks=3,
                 kernel_sizes=(3, 7, 11), dropout=0.2):
        super().__init__()
        self.inp = nn.Conv1d(in_dim, channels, 1)
        self.blocks = nn.ModuleList(
            MultiScaleConvBlock(channels, kernel_sizes, dropout) for _ in range(n_blocks)
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Conv1d(channels, num_classes, 1))

    def forward(self, x, mask):
        m = mask.float()
        h = self.inp(x.transpose(1, 2)) * m.unsqueeze(1)
        for block in self.blocks:
            h = block(h, m)
        return self.head(h).transpose(1, 2)
