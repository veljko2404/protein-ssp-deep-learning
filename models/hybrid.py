import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .cnn import MultiScaleConvBlock


class CNNBiLSTM(nn.Module):
    """CNN extracts local motifs, BiLSTM on top adds long-range context (DCRNN / NetSurfP style)."""

    def __init__(self, in_dim, num_classes=8, channels=192, n_conv_blocks=2,
                 kernel_sizes=(3, 7, 11), hidden=128, n_lstm_layers=2, dropout=0.3):
        super().__init__()
        self.inp = nn.Conv1d(in_dim, channels, 1)
        self.convs = nn.ModuleList(
            MultiScaleConvBlock(channels, kernel_sizes, dropout) for _ in range(n_conv_blocks)
        )
        self.lstm = nn.LSTM(channels, hidden, num_layers=n_lstm_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if n_lstm_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, num_classes))

    def forward(self, x, mask):
        m = mask.float()
        h = self.inp(x.transpose(1, 2)) * m.unsqueeze(1)
        for block in self.convs:
            h = block(h, m)
        h = h.transpose(1, 2)
        packed = pack_padded_sequence(h, mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        return self.head(out)
