"""Training loop, evaluation and metrics (Q8, Q3, per-class F1)."""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dataset import IGNORE_INDEX, Q3, Q8, Q8_TO_Q3


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- metrics
def q3_confusion(cm8):
    """Collapse an 8x8 confusion matrix into 3x3 (H, E, C)."""
    cm3 = np.zeros((3, 3), dtype=np.int64)
    for i in range(8):
        for j in range(8):
            cm3[Q8_TO_Q3[i], Q8_TO_Q3[j]] += cm8[i, j]
    return cm3


def accuracy(cm):
    return np.trace(cm) / max(cm.sum(), 1)


def per_class_report(cm, labels):
    """Precision, recall, F1 and support per class from a confusion matrix (rows = true)."""
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(0), 1)
    recall = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {l: {"precision": p, "recall": r, "f1": f, "support": int(s)}
            for l, p, r, f, s in zip(labels, precision, recall, f1, cm.sum(1))}


def metrics_from_cm(cm8):
    cm3 = q3_confusion(cm8)
    f1_8 = [v["f1"] for v in per_class_report(cm8, Q8).values()]
    return {"q8": accuracy(cm8), "q3": accuracy(cm3), "macro_f1_q8": float(np.mean(f1_8)),
            "cm8": cm8, "cm3": cm3}


# ---------------------------------------------------------------- loops
@torch.no_grad()
def evaluate(model, loader, device, criterion=None):
    model.eval()
    cm = np.zeros((8, 8), dtype=np.int64)
    total_loss, n = 0.0, 0
    for x, y, mask in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        logits = model(x, mask)
        if criterion is not None:
            total_loss += criterion(logits.reshape(-1, 8), y.reshape(-1)).item() * len(x)
            n += len(x)
        valid = y != IGNORE_INDEX
        t = y[valid].cpu().numpy()
        p = logits.argmax(-1)[valid].cpu().numpy()
        np.add.at(cm, (t, p), 1)
    out = metrics_from_cm(cm)
    out["loss"] = total_loss / max(n, 1)
    return out


def train_one_epoch(model, loader, optimizer, scheduler, criterion, device, clip=1.0):
    model.train()
    total, n = 0.0, 0
    for x, y, mask in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        logits = model(x, mask)
        loss = criterion(logits.reshape(-1, 8), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        scheduler.step()
        total += loss.item() * len(x)
        n += len(x)
    return total / n


def fit(model, train_loader, val_loader, device, *, epochs=30, lr=1e-3, weight_decay=1e-2,
        class_weights=None, patience=5, ckpt_path=None, verbose=True):
    """Train with AdamW + OneCycle LR, early stopping on validation Q8. Returns history."""
    model.to(device)
    w = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=w, ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=epochs * len(train_loader), pct_start=0.1)

    history, best, bad_epochs = [], -1.0, 0
    start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, device)
        val = evaluate(model, val_loader, device, criterion)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val["loss"],
                        "val_q8": val["q8"], "val_q3": val["q3"]})
        improved = val["q8"] > best
        if improved:
            best, bad_epochs = val["q8"], 0
            if ckpt_path:
                Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), ckpt_path)
        else:
            bad_epochs += 1
        if verbose:
            print(f"epoch {epoch:3d} | train loss {train_loss:.4f} | val loss {val['loss']:.4f} "
                  f"| val Q8 {val['q8']:.4f} Q3 {val['q3']:.4f} | {time.time() - t0:.0f}s"
                  + (" *" if improved else ""))
        if bad_epochs >= patience:
            if verbose:
                print(f"Early stopping (no improvement for {patience} epochs)")
            break

    if ckpt_path and Path(ckpt_path).exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        json.dump(history, open(Path(ckpt_path).with_suffix(".json"), "w"), indent=2)
    return {"history": history, "best_val_q8": best, "train_time_s": time.time() - start}
