# -*- coding: utf-8 -*-
"""Data loading and data-quality manipulations for MNIST.

Training subsets are nested, class-stratified samples of the official MNIST
training set; the validation and held-out test sets are disjoint splits of
the official MNIST test set. Gaussian noise injection is seeded so that a
given (sigma, seed) pair always produces the same corrupted data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import MNIST

from config import CLASSES, TRAIN_SIZES


def as_tensor(images: torch.Tensor) -> torch.Tensor:
    return images.unsqueeze(1).to(dtype=torch.float32).div(255.0)


def inject_noise(x: torch.Tensor, sigma: float, seed: int) -> torch.Tensor:
    if sigma == 0:
        return x
    g = torch.Generator(device="cpu").manual_seed(seed)
    eps = torch.randn(x.shape, generator=g, dtype=x.dtype)
    return (x + float(sigma) * eps).clamp(0.0, 1.0)


def nested_stratified_indices(labels: np.ndarray, seed: int):
    """固定类别内顺序，保证1000/3000/6000/12000为嵌套样本集。"""
    rng = np.random.default_rng(seed)
    per_class = {}
    for c in CLASSES:
        ids = np.flatnonzero(labels == c)
        rng.shuffle(ids)
        per_class[c] = ids
    result = {}
    for n in TRAIN_SIZES:
        quota = n // 10
        assert min(len(v) for v in per_class.values()) >= quota
        ids = np.concatenate([per_class[c][:quota] for c in CLASSES])
        np.random.default_rng(seed + n).shuffle(ids)
        result[n] = ids.astype(np.int64)
    return result


def load_mnist(data_dir: Path, seed: int):
    train = MNIST(root=str(data_dir), train=True, download=True)
    test = MNIST(root=str(data_dir), train=False, download=True)
    train_y = train.targets.cpu().numpy().astype(np.int64)
    pools = nested_stratified_indices(train_y, seed)
    # 为贴近论文，验证集与测试集均从官方测试集分离。
    rng = np.random.default_rng(seed + 2026)
    perm = rng.permutation(len(test.targets))
    val_idx, test_idx = perm[:1000], perm[1000:3000]
    assert len(np.intersect1d(val_idx, test_idx)) == 0
    val = (as_tensor(test.data[val_idx]), test.targets[val_idx].long())
    heldout = (as_tensor(test.data[test_idx]), test.targets[test_idx].long())
    selected = {
        n: (as_tensor(train.data[ids]), train.targets[ids].long())
        for n, ids in pools.items()
    }
    return selected, val, heldout, pools, val_idx, test_idx
