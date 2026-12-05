"""Model registry: build any model by name with a shared interface.

Every model takes x: (B, L, F) float features and mask: (B, L) bool (True = real residue)
and returns logits of shape (B, L, num_classes).
"""
from .cnn import CNN1D
from .lstm import BiLSTM
from .hybrid import CNNBiLSTM
from .transformer import TransformerSS

MODELS = {
    "cnn": CNN1D,
    "bilstm": BiLSTM,
    "cnn_bilstm": CNNBiLSTM,
    "transformer": TransformerSS,
}


def build_model(name: str, in_dim: int, num_classes: int = 8, **kwargs):
    return MODELS[name](in_dim=in_dim, num_classes=num_classes, **kwargs)


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
