# Protein Secondary Structure Prediction

Comparison of four deep learning architectures for predicting protein secondary structure from amino acid sequence: **CNN1D**, **BiLSTM**, **CNN-BiLSTM** and **Transformer**, implemented in PyTorch.

Course project — AI in Bioinformatics, MSc in Artificial Intelligence, University of Niš.

## Problem

Given a protein of L amino acids, predict a structural label for every position (sequence labeling). Labels come from the DSSP algorithm: 8 classes (Q8), which collapse to 3 (Q3).

| Q8 | Meaning | Q3 |
|---|---|---|
| H | α-helix | H |
| G | 3₁₀-helix | H |
| I | π-helix | H |
| E | β-strand | E |
| B | isolated β-bridge | E |
| T | turn | C |
| S | bend | C |
| C | loop / other | C |

## Results

Test accuracy (%), mean ± std over 3 seeds, models trained with the evolutionary profile:

| Model | Params | CB513 Q8 | CB513 Q3 | TS115 Q8 | CASP12 Q8 |
|---|---|---|---|---|---|
| CNN1D | 898K | **68.63 ± 0.15** | 82.16 ± 0.06 | **70.68 ± 0.21** | 65.88 ± 0.25 |
| BiLSTM | 1.39M | 67.65 ± 0.07 | 81.79 ± 0.10 | 69.53 ± 0.20 | 66.04 ± 0.53 |
| CNN-BiLSTM | 1.33M | 68.62 ± 0.07 | **82.24 ± 0.03** | 70.51 ± 0.17 | **66.48 ± 0.42** |
| Transformer | 916K | 64.79 ± 0.07 | 79.89 ± 0.11 | 66.78 ± 0.19 | 60.11 ± 0.62 |
| Majority baseline | — | 30.7 | 34.9 | — | — |

**Ablation — contribution of the HHblits evolutionary profile (CB513):**

| Model | Q8 with profile | Q8 one-hot only | Gain |
|---|---|---|---|
| CNN1D | 68.63 | 54.64 | +13.99 |
| BiLSTM | 67.65 | **56.04** | +11.61 |
| CNN-BiLSTM | 68.62 | 55.64 | +12.98 |
| Transformer | 64.79 | 52.94 | +11.85 |

### Findings

- **The evolutionary profile is the single most important input**, worth ~12.6 points of Q8 accuracy on average.
- **CNN1D and CNN-BiLSTM are statistically tied** — the 0.01 point difference is far below the seed-to-seed standard deviation.
- **Without the profile the ranking flips**: BiLSTM becomes the best model, since global context matters more when evolutionary information is missing.
- **The Transformer trained from scratch lags by ~4 points.** With no built-in locality bias it must learn that neighbouring residues matter, and ~10k proteins are not enough.
- **Errors concentrate at segment boundaries**: Q3 accuracy is ~70% right at a transition versus 90–92% inside segments, and 33% of all residues sit on a boundary. All four architectures show the same curve, so this is a property of the problem rather than of the models.
- **Rare classes are hardest**: F1 is ~88 for α-helix and ~80 for β-strand, but only 14–21 for the isolated β-bridge (1% of residues).

## Data

Public benchmark sets from [NetSurfP-2.0](https://services.healthtech.dtu.dk/services/NetSurfP-2.0/), filtered so that test proteins have no homologues in the training set.

| Set | Proteins | Residues | Role |
|---|---|---|---|
| Train | 10,848 | 2,778,438 | training + 5% validation split |
| CB513 | 513 | 144,360 | main test set |
| TS115 | 115 | 29,704 | additional test set |
| CASP12 | 21 | 7,256 | additional test set (hard targets) |

Each residue carries 68 values; this project uses one-hot encoding (20), the HHblits profile (30), the Q8 label (8) and three masks. A position counts as **valid** only if it is a real residue, ordered, and inside the evaluation mask.

Download the data into `data/`:

```bash
mkdir -p data
for f in Train CB513 TS115 CASP12; do
  wget -nc -P data https://services.healthtech.dtu.dk/services/NetSurfP-2.0/training_data/${f}_HHblits.npz
done
```

The first run builds a compact cache in `data/cache/`, which makes later loads much faster and far lighter on memory.

## Models

All models share one interface — `model(x, mask) -> logits (B, L, 8)` — and are trained under identical settings, so differences come from the architecture rather than the training recipe.

| Model | Layers | Context |
|---|---|---|
| **CNN1D** | 3 × multi-scale block (parallel kernels 3/7/11, 192 channels, residual + LayerNorm) | local, 31 residues |
| **BiLSTM** | Linear 50→128, 2 × BiLSTM (192 per direction) | whole protein |
| **CNN-BiLSTM** | 2 × multi-scale block, then 2 × BiLSTM (128 per direction) | local + whole protein |
| **Transformer** | Linear 50→128, local conv (k=7), sinusoidal positional encoding, 4 × pre-norm encoder layer (8 heads, FF 512) | whole protein |

Model sizes are deliberately similar (0.9M–1.4M parameters).

### Training

- Trained on Q8; Q3 is obtained by mapping the predicted Q8 class.
- Cross-entropy with class weights `1/√f` (rare classes get more weight), padding and invalid positions ignored.
- AdamW, 20 epochs, batch 32, warmup over the first 10% of steps then cosine decay (peak LR 1e-3, 5e-4 for the Transformer).
- No early stopping — the cosine schedule needs to finish. The epoch with the best validation Q8 is kept.
- Proteins longer than 700 residues are randomly cropped during training; full proteins are used at test time.
- Proteins of similar length share a batch (length bucketing), which cuts padding ~2.5× and roughly halves training time.

One model takes 3–7 minutes on a single NVIDIA T4 (Google Colab).

## Repository layout

```
models/
  __init__.py      model registry: build_model(name, in_dim)
  cnn.py           CNN1D + the shared multi-scale block
  lstm.py          BiLSTM
  hybrid.py        CNN-BiLSTM
  transformer.py   Transformer encoder
dataset.py         .npz loading, cache, Dataset, padding, length bucketing, class weights
trainer.py         training loop, evaluation, metrics (Q8, Q3, per-class F1)
helper.py          train a single model from the command line
experiments.py     all ablation + multi-seed runs in one command, resumable
data_analyze.ipynb exploratory data analysis
train.ipynb        train all four models and evaluate them
analysis.ipynb     result analysis and figures for the report
```

## Usage

```bash
pip install torch numpy pandas matplotlib
```

**Exploratory analysis** — run `data_analyze.ipynb`. Figures land in `results/eda/`.

**Train and evaluate all four models** — run `train.ipynb`. Checkpoints go to `checkpoints/`, results to `results/`.

**Train a single model:**

```bash
python helper.py --model cnn_bilstm          # any of: cnn, bilstm, cnn_bilstm, transformer
python helper.py --model cnn --seed 1        # another seed
python helper.py --model cnn --no-profile    # one-hot input only (ablation)
```

**Run every experiment** (4 ablation runs + 4 models × 3 seeds, ~1.5 h on a T4):

```bash
python experiments.py
```

Each finished run is appended to `results/runs.csv`; re-running the command skips what is already done, so an interrupted Colab session can simply be resumed.

**Analysis and report figures** — run `analysis.ipynb`. Needs `results/runs.csv` and the seed-42 checkpoints. Figures land in `results/figures/`.

## References

1. Kabsch, W., Sander, C. (1983). Dictionary of protein secondary structure. *Biopolymers*, 22(12), 2577–2637.
2. Jones, D. T. (1999). Protein secondary structure prediction based on position-specific scoring matrices. *JMB*, 292(2), 195–202.
3. Cuff, J. A., Barton, G. J. (1999). Evaluation and improvement of multiple sequence methods for protein secondary structure prediction. *Proteins*, 34(4), 508–519.
4. Remmert, M., Biegert, A., Hauser, A., Söding, J. (2012). HHblits. *Nature Methods*, 9(2), 173–175.
5. Li, Z., Yu, Y. (2016). Protein secondary structure prediction using cascaded convolutional and recurrent neural networks. *IJCAI*.
6. Klausen, M. S., et al. (2019). NetSurfP-2.0. *Proteins*, 87(6), 520–527.
7. Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS*, 30.
