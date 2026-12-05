import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiLSTM(nn.Module):
    """Bidirectional LSTM: every residue sees the whole sequence from both directions."""

    def __init__(self, in_dim, num_classes=8, hidden=192, n_layers=2, emb_dim=128, dropout=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, emb_dim), nn.GELU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=n_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, num_classes))

    def forward(self, x, mask):
        lengths = mask.sum(1).cpu()
        h = self.inp(x)
        # Packing makes the backward direction start at the real end, not at the padding
        packed = pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        return self.head(out)
