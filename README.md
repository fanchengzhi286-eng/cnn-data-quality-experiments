# CNN Classification Performance under Data-Quality Constraints

**数据质量约束下卷积神经网络分类性能研究 — 完整实验代码**

Reproducible experiment code for an empirical study of how *training-data
quality* constrains the classification performance of convolutional neural
networks, using MNIST as a controlled testbed. Three model families —
**Softmax regression**, a **BP multilayer perceptron**, and a **CNN** — are
compared under identical, fully scripted conditions.

**Author:** Chengzhi Fan, Shandong University of Finance and Economics
（山东财经大学）

## Research question

How do the quantity and the cleanliness of training data limit what a CNN
can learn, and how does it degrade compared with simpler models? The study
varies three data-quality factors independently and in combination:

| Factor | Levels |
| --- | --- |
| Training-set size | 1,000 / 3,000 / 6,000 / 12,000 samples (nested, class-stratified subsets) |
| Test-time Gaussian noise | σ = 0.0, 0.1, 0.2, 0.3, 0.4, 0.5 |
| Training-time Gaussian noise | σ = 0.0, 0.15, 0.30 |
| Regularisation ablation | CNN vs. CNN without BatchNorm vs. CNN without Dropout |

Metrics reported for every run: accuracy, macro precision / recall / F1,
confusion matrix, training history and wall-clock training time.

## Experiment design

- **Baseline** — Softmax, BP and CNN trained on 12,000 clean samples
  (6 epochs); the CNN confusion matrix is plotted.
- **Sample size** — BP and CNN trained on each nested subset size
  (4 epochs each), showing the accuracy return per additional sample.
- **Test noise** — the baseline BP and CNN are evaluated on test data
  corrupted with Gaussian noise at six σ levels, without retraining.
- **Train noise** — the CNN is retrained on noise-corrupted training data
  at three σ levels.
- **Ablation** — CNN, CNN-no-BatchNorm and CNN-no-Dropout trained under
  identical conditions to isolate each component's contribution.

Historical reference values from the original study (Softmax 85.55%,
BP 91.85%, CNN 97.05%) are stored separately in `config.PAPER_REFERENCE`
and written to `historical_vs_rerun.csv` for comparison only; all other
outputs come from the current run.

## Data protocol

- Training data: the official MNIST training set. The four subset sizes are
  **nested** (the 1,000-sample set is contained in the 3,000-sample set,
  and so on) and class-stratified, drawn with the fixed seed.
- Validation (1,000 images) and held-out test (2,000 images) sets are
  **disjoint** splits of the official MNIST test set.
- Every split's indices are saved to the output directory
  (`train_indices_<n>.csv`, `val_indices.csv`, `test_indices.csv`), so any
  run can be audited and repeated exactly.
- Noise is injected with a dedicated seeded generator: the same
  (σ, seed) pair always yields the same corrupted tensors.

## How to run

Requires Python ≥ 3.10. Create a fresh virtual environment and install
compatible builds of PyTorch / torchvision for your platform plus the
remaining dependencies:

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision numpy scikit-learn matplotlib
# or:  python -m pip install -r requirements.txt
```

Then, from the repository root:

```bash
# 1. Sanity check on synthetic data (no download, not a research result)
python mnist_quality_experiments.py --mode smoke

# 2. Full experiment suite on CPU (downloads MNIST on first run)
python mnist_quality_experiments.py --mode all --device cpu

# 3. Individual experiment groups
python mnist_quality_experiments.py --mode baseline
python mnist_quality_experiments.py --mode sample_size
python mnist_quality_experiments.py --mode test_noise
python mnist_quality_experiments.py --mode train_noise
python mnist_quality_experiments.py --mode ablation
```

Useful flags: `--device auto|cpu|cuda` (default `cpu`), `--seed 2026`,
`--data-dir ./mnist_data`, `--output-dir ./results`.

> Note: `--mode test_noise` evaluates the baseline models, so run it
> together with (or after, in the same invocation as) `baseline` — `--mode all`
> handles the ordering automatically.

## Reproducibility

- **Seed 2026 everywhere**: Python `random`, NumPy and PyTorch are seeded;
  cuDNN is set to deterministic mode when CUDA is used.
- **Optimiser**: Adam, learning rate **0.001**, batch size 256,
  cross-entropy loss.
- **Epochs**: 6 for the baseline, 4 for all other experiment groups.
- Model architectures are verified at start-up: parameter counts must equal
  Softmax 7,850 / BP 235,146 / CNN 207,018 (CNN-no-BN 206,922), and a smoke
  run must print `SMOKE TEST PASSED`.
- Each run writes `run_config.json` (mode, seed, device, protocol) and
  `run_summary.json` alongside the per-experiment CSVs, training histories,
  confusion matrices, model checkpoints (`.pt`) and figures in the output
  directory.
- Exact rerun values can differ slightly from historical figures because
  hardware, library versions and the re-drawn (but fixed and saved) data
  splits affect training; the protocol and pipeline are what is reproduced.

## Repository structure

```
.
├── mnist_quality_experiments.py   # CLI entry point and experiment orchestration
├── config.py                      # Sizes, noise levels, classes, historical reference values
├── models.py                      # SoftmaxNet, BPNet, CNNNet (+ BN/Dropout switches), builders
├── data.py                        # MNIST loading, nested stratified subsets, noise injection
├── training.py                    # Training loop, evaluation, per-experiment runner
├── reporting.py                   # CSV writers and plotting (curves, confusion matrix, 3D bars)
├── requirements.txt
└── README.md
```

The code is organised into the modules above from the original single-file
script (`mnist_quality_experiments.py`); the experiment logic is unchanged.

## Outputs

The output directory (default `./results/`) contains, per experiment group:
result CSVs (`baseline_results.csv`, `sample_size_results.csv`,
`test_noise_results.csv`, `train_noise_results.csv`, `ablation_results.csv`),
per-run training histories and confusion matrices, model checkpoints,
2D accuracy curves, 3D bar charts and the CNN confusion-matrix figure.
