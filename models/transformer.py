import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.shape[1]]


class TransformerSS(nn.Module):
    """Transformer encoder: self-attention lets every residue attend to every other residue.

    A small convolution before attention gives local context, which helps a lot
    when training a Transformer from scratch on ~10k proteins.
    """

    def __init__(self, in_dim, num_classes=8, d_model=128, n_heads=8, n_layers=4,
                 ff_dim=512, dropout=0.1, local_conv=True):
        super().__init__()
        self.inp = nn.Linear(in_dim, d_model)
        self.local = nn.Conv1d(d_model, d_model, 7, padding=3) if local_conv else None
        self.pos = SinusoidalPositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff_dim, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, x, mask):
        h = self.inp(x)
        if self.local is not None:
            h = h + self.local((h * mask.unsqueeze(-1)).transpose(1, 2)).transpose(1, 2)
        h = self.pos(h)
        h = self.encoder(h, src_key_padding_mask=~mask)
        return self.head(self.norm(h))
