"""Loading NetSurfP-2.0 .npz files into variable-length protein samples + PyTorch Dataset."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# Column layout (NetSurfP-2.0 README), data shape: N x L_max x 68
AA_COLS, HMM_COLS, Q8_COLS = slice(0, 20), slice(20, 50), slice(57, 65)
SEQ_MASK, DISORDER_MASK, EVAL_MASK = 50, 51, 52

Q8 = list("GHIBESTC")
Q3 = ["H", "E", "C"]
Q8_TO_Q3 = np.array([0, 0, 0, 1, 1, 2, 2, 2])  # G,H,I->H  B,E->E  S,T,C->C
IGNORE_INDEX = -100


def load_proteins(path, cache_dir="data/cache"):
    """Return a list of proteins: dict(aa=(L,20), hmm=(L,30), y=(L,) int, ids).

    Labels of invalid positions (disordered / not evaluated) are set to IGNORE_INDEX,
    so they are skipped by the loss and the metrics. The first call caches a compact
    version (no padding) so later loads are fast and use far less memory.
    """
    path = Path(path)
    cache = Path(cache_dir) / f"{path.stem}.npz"
    if cache.exists():
        c = np.load(cache, allow_pickle=True)
        aa, hmm, y, offsets, ids = c["aa"], c["hmm"], c["y"], c["offsets"], c["ids"]
    else:
        with np.load(path, allow_pickle=True) as f:
            data, ids = f["data"], f["pdbids"]
        seq = data[:, :, SEQ_MASK] == 1
        valid = seq & (data[:, :, DISORDER_MASK] == 1) & (data[:, :, EVAL_MASK] == 1)
        labels = np.where(valid, data[:, :, Q8_COLS].argmax(-1), IGNORE_INDEX)
        aa = data[:, :, AA_COLS][seq].astype(np.float32)
        hmm = data[:, :, HMM_COLS][seq].astype(np.float32)
        y = labels[seq].astype(np.int64)
        offsets = np.r_[0, np.cumsum(seq.sum(1))]
        del data
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, aa=aa, hmm=hmm, y=y, offsets=offsets, ids=ids)

    return [
        {"aa": aa[s:e], "hmm": hmm[s:e], "y": y[s:e], "id": str(ids[i])}
        for i, (s, e) in enumerate(zip(offsets[:-1], offsets[1:]))
    ]


def train_val_split(proteins, val_frac=0.05, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(proteins))
    n_val = int(len(proteins) * val_frac)
    return [proteins[i] for i in idx[n_val:]], [proteins[i] for i in idx[:n_val]]


class ProteinDataset(Dataset):
    """Per-protein samples. Features = one-hot (20) [+ HHblits profile (30)].

    max_len: during training, longer proteins are randomly cropped to this length.
    For evaluation keep max_len=None so the full protein is predicted.
    """

    def __init__(self, proteins, use_profile=True, max_len=None, random_crop=False):
        self.proteins = proteins
        self.use_profile = use_profile
        self.max_len = max_len
        self.random_crop = random_crop

    @property
    def in_dim(self):
        return 50 if self.use_profile else 20

    def __len__(self):
        return len(self.proteins)

    def __getitem__(self, i):
        p = self.proteins[i]
        x = np.concatenate([p["aa"], p["hmm"]], axis=1) if self.use_profile else p["aa"]
        y = p["y"]
        if self.max_len and len(y) > self.max_len:
            start = np.random.randint(0, len(y) - self.max_len + 1) if self.random_crop else 0
            x, y = x[start:start + self.max_len], y[start:start + self.max_len]
        return torch.from_numpy(x), torch.from_numpy(y)


def collate(batch):
    """Pad a batch to its longest protein. Returns x (B,L,F), y (B,L), mask (B,L)."""
    xs, ys = zip(*batch)
    L = max(len(y) for y in ys)
    x = torch.zeros(len(xs), L, xs[0].shape[1])
    y = torch.full((len(ys), L), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros(len(xs), L, dtype=torch.bool)
    for i, (xi, yi) in enumerate(zip(xs, ys)):
        x[i, : len(yi)], y[i, : len(yi)], mask[i, : len(yi)] = xi, yi, True
    return x, y, mask


def class_weights(proteins, power=0.5):
    """Inverse-frequency class weights, freq^-power, normalized to mean 1 (power=0.5 -> 1/sqrt f)."""
    y = np.concatenate([p["y"] for p in proteins])
    freq = np.bincount(y[y != IGNORE_INDEX], minlength=8) / (y != IGNORE_INDEX).sum()
    w = freq ** -power
    return torch.tensor(w / w.mean(), dtype=torch.float32)


class LengthBucketBatchSampler(torch.utils.data.Sampler):
    """Groups proteins of similar length into the same batch to minimize padding.

    Training (shuffle=True): indices are shuffled, split into large chunks, each chunk is
    sorted by length and cut into batches, then batch order is shuffled again.
    Evaluation (shuffle=False): all proteins sorted by length (no randomness needed).
    Less padding = less compute for every model and much less memory for attention.
    """

    def __init__(self, lengths, batch_size, shuffle=True, chunk_batches=50, seed=42):
        self.lengths = np.asarray(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.chunk = batch_size * chunk_batches
        self.rng = np.random.default_rng(seed)

    def _batches(self):
        if not self.shuffle:
            order = np.argsort(self.lengths, kind="stable")
            return [order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        idx = self.rng.permutation(len(self.lengths))
        batches = []
        for s in range(0, len(idx), self.chunk):
            chunk = idx[s:s + self.chunk]
            chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            batches += [chunk[i:i + self.batch_size] for i in range(0, len(chunk), self.batch_size)]
        self.rng.shuffle(batches)
        return batches

    def __iter__(self):
        for b in self._batches():
            yield b.tolist()

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def make_loader(dataset, batch_size, shuffle=False, seed=42):
    """DataLoader with length bucketing (crop length counts for training datasets)."""
    lengths = [len(p["y"]) for p in dataset.proteins]
    if dataset.max_len:
        lengths = [min(L, dataset.max_len) for L in lengths]
    sampler = LengthBucketBatchSampler(lengths, batch_size, shuffle=shuffle, seed=seed)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate)
