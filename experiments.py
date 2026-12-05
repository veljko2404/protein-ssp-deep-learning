"""Run all extra experiments with one command and print a summary table.

    !python experiments.py

1) Ablation: all 4 models without the evolutionary profile (one-hot input only)
2) Seeds: all 4 models with profile, seeds 42, 1, 2 -> mean ± std

Every finished run is appended to results/runs.csv. If Colab disconnects, just run the
command again: runs already in runs.csv are skipped. At the end the summary is saved to
results/summary.csv and everything is zipped into results_all.zip.


Results of the run:

device: cuda | 0 runs done, 16 to go

=== [1/16] cnn | seed 42 | profile False ===
    CB513 Q8 54.64 | Q3 68.30 | 2.9 min

=== [2/16] bilstm | seed 42 | profile False ===
    CB513 Q8 56.04 | Q3 70.34 | 5.5 min

=== [3/16] cnn_bilstm | seed 42 | profile False ===
    CB513 Q8 55.64 | Q3 69.93 | 6.1 min

=== [4/16] transformer | seed 42 | profile False ===
    CB513 Q8 52.94 | Q3 67.49 | 7.1 min

=== [5/16] cnn | seed 42 | profile True ===
    CB513 Q8 68.68 | Q3 82.15 | 3.0 min

=== [6/16] bilstm | seed 42 | profile True ===
    CB513 Q8 67.67 | Q3 81.82 | 5.6 min

=== [7/16] cnn_bilstm | seed 42 | profile True ===
    CB513 Q8 68.54 | Q3 82.26 | 6.2 min

=== [8/16] transformer | seed 42 | profile True ===
    CB513 Q8 64.71 | Q3 79.80 | 7.2 min

=== [9/16] cnn | seed 1 | profile True ===
    CB513 Q8 68.75 | Q3 82.22 | 3.0 min

=== [10/16] bilstm | seed 1 | profile True ===
    CB513 Q8 67.70 | Q3 81.87 | 5.5 min

=== [11/16] cnn_bilstm | seed 1 | profile True ===
    CB513 Q8 68.65 | Q3 82.25 | 6.2 min

=== [12/16] transformer | seed 1 | profile True ===
    CB513 Q8 64.81 | Q3 79.86 | 7.2 min

=== [13/16] cnn | seed 2 | profile True ===
    CB513 Q8 68.46 | Q3 82.10 | 3.0 min

=== [14/16] bilstm | seed 2 | profile True ===
    CB513 Q8 67.57 | Q3 81.68 | 5.6 min

=== [15/16] cnn_bilstm | seed 2 | profile True ===
    CB513 Q8 68.67 | Q3 82.20 | 6.2 min

=== [16/16] transformer | seed 2 | profile True ===
    CB513 Q8 64.85 | Q3 80.02 | 7.2 min

                         CB513_q8      CB513_q3      TS115_q8     CASP12_q8  seeds
profile model
True    bilstm       67.65 ± 0.07   81.79 ± 0.1   69.53 ± 0.2  66.04 ± 0.53      3
        cnn          68.63 ± 0.15  82.16 ± 0.06  70.68 ± 0.21  65.88 ± 0.25      3
        cnn_bilstm   68.62 ± 0.07  82.24 ± 0.03  70.51 ± 0.17  66.48 ± 0.42      3
        transformer  64.79 ± 0.07  79.89 ± 0.11  66.78 ± 0.19  60.11 ± 0.62      3
False   bilstm        56.04 ± 0.0   70.34 ± 0.0   60.06 ± 0.0   53.64 ± 0.0      1
        cnn           54.64 ± 0.0    68.3 ± 0.0   58.76 ± 0.0   53.75 ± 0.0      1
        cnn_bilstm    55.64 ± 0.0   69.93 ± 0.0   59.06 ± 0.0    55.2 ± 0.0      1
        transformer   52.94 ± 0.0   67.49 ± 0.0   57.41 ± 0.0   52.48 ± 0.0      1

saved: results/runs.csv, results/summary.csv, results_all.zip

"""
import csv
import shutil
from pathlib import Path

import pandas as pd

from dataset import ProteinDataset, class_weights, load_proteins, make_loader, train_val_split
from models import build_model
from trainer import evaluate, fit, free_memory, get_device, set_seed

DATA_DIR, CKPT_DIR, RESULTS_DIR = Path("data"), Path("checkpoints"), Path("results")
RUNS_CSV = RESULTS_DIR / "runs.csv"
MODELS = ["cnn", "bilstm", "cnn_bilstm", "transformer"]
LR = {"cnn": 1e-3, "bilstm": 1e-3, "cnn_bilstm": 1e-3, "transformer": 5e-4}
SEEDS = [42, 1, 2]
EPOCHS, MAX_LEN, BATCH_SIZE, EVAL_BATCH_SIZE = 20, 700, 32, 8
TEST_SETS = ["CB513", "TS115", "CASP12"]

# (model, seed, use_profile): ablation first, then extra seeds
PLAN = [(m, 42, False) for m in MODELS] + [(m, s, True) for s in SEEDS for m in MODELS]


def done_runs():
    if not RUNS_CSV.exists():
        return set()
    df = pd.read_csv(RUNS_CSV)
    return {(r.model, int(r.seed), bool(r.profile)) for r in df.itertuples()}


def main():
    device = get_device()
    RESULTS_DIR.mkdir(exist_ok=True)
    train_p, val_p = train_val_split(load_proteins(DATA_DIR / "Train_HHblits.npz"), 0.05, seed=42)
    tests = {n: load_proteins(DATA_DIR / f"{n}_HHblits.npz") for n in TEST_SETS}
    weights = class_weights(train_p)

    done = done_runs()
    todo = [p for p in PLAN if p not in done]
    print(f"device: {device} | {len(PLAN) - len(todo)} runs done, {len(todo)} to go\n")

    for i, (model_name, seed, profile) in enumerate(todo, 1):
        print(f"=== [{i}/{len(todo)}] {model_name} | seed {seed} | profile {profile} ===")
        free_memory(device)
        train_ds = ProteinDataset(train_p, profile, max_len=MAX_LEN, random_crop=True)
        train_loader = make_loader(train_ds, BATCH_SIZE, shuffle=True, seed=seed)
        val_loader = make_loader(ProteinDataset(val_p, profile), EVAL_BATCH_SIZE)

        set_seed(seed)
        model = build_model(model_name, train_ds.in_dim)
        name = model_name + ("" if profile else "_onehot") + ("" if seed == 42 else f"_seed{seed}")
        run = fit(model, train_loader, val_loader, device, epochs=EPOCHS, lr=LR[model_name],
                  class_weights=weights, ckpt_path=CKPT_DIR / f"{name}.pt", verbose=False)

        row = {"model": model_name, "profile": profile, "seed": seed,
               "val_q8": round(run["best_val_q8"] * 100, 2)}
        for n, prots in tests.items():
            m = evaluate(model, make_loader(ProteinDataset(prots, profile), EVAL_BATCH_SIZE), device)
            row[f"{n}_q8"], row[f"{n}_q3"] = round(m["q8"] * 100, 2), round(m["q3"] * 100, 2)
        print(f"    CB513 Q8 {row['CB513_q8']:.2f} | Q3 {row['CB513_q3']:.2f} "
              f"| {run['train_time_s'] / 60:.1f} min\n")

        new = not RUNS_CSV.exists()
        with open(RUNS_CSV, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    # ---------------- summary
    df = pd.read_csv(RUNS_CSV)
    cols = [c for c in df if c.endswith(("_q8", "_q3"))]
    g = df.groupby(["profile", "model"])[cols]
    mean, std = g.mean(), g.std().fillna(0)
    summary = mean.round(2).astype(str) + " ± " + std.round(2).astype(str)
    summary["seeds"] = g.size()
    summary = summary.sort_index(ascending=[False, True])
    summary.to_csv(RESULTS_DIR / "summary.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print(summary[["CB513_q8", "CB513_q3", "TS115_q8", "CASP12_q8", "seeds"]])

    shutil.make_archive("results_all", "zip", ".", "results")
    print("\nsaved: results/runs.csv, results/summary.csv, results_all.zip")


if __name__ == "__main__":
    main()
