# -*- coding: utf-8 -*-
"""Training loop, evaluation and the per-experiment runner."""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import CLASSES
from data import inject_noise
from models import build_model, parameter_count
from reporting import write_csv


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def iterate_predictions(model, x, device, batch_size=512):
    model.eval()
    output = []
    with torch.inference_mode():
        for xb in x.split(batch_size):
            logits = model(xb.to(device))
            output.append(logits.argmax(dim=1).cpu())
    return torch.cat(output).numpy()


def evaluate(model, data, device, sigma=0.0, seed=2026):
    x, y = data
    noisy = inject_noise(x, sigma, seed + 900)
    predictions = iterate_predictions(model, noisy, device)
    labels = y.cpu().numpy()
    p, r, f, _ = precision_recall_fscore_support(
        labels, predictions, average="macro",
        zero_division=0, labels=list(CLASSES)
    )
    result = {
        "accuracy": round(100.0 * accuracy_score(labels, predictions), 4),
        "macro_precision": round(100.0 * p, 4),
        "macro_recall": round(100.0 * r, 4),
        "macro_f1": round(100.0 * f, 4),
    }
    matrix = confusion_matrix(labels, predictions, labels=list(CLASSES))
    return result, predictions, matrix


def train_model(model, train, val, epochs, device, seed, sigma=0.0,
                batch_size=256, lr=1e-3):
    # 论文附录将训练噪声作为固定的加性噪声 realization。
    x, y = train
    x = inject_noise(x, sigma, seed + 800)
    generator = torch.Generator().manual_seed(seed)
    batches = DataLoader(
        TensorDataset(x, y), shuffle=True, batch_size=batch_size,
        num_workers=0, generator=generator
    )
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    history = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in batches:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
        val_scores, _, _ = evaluate(model, val, device, seed=seed)
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / len(x),
            "val_accuracy": val_scores["accuracy"],
        })
        print(f"epoch {epoch}/{epochs}  loss={history[-1]['train_loss']:.4f}"
              f"  val_acc={val_scores['accuracy']:.2f}%")
    return history, time.perf_counter() - start


def run_experiment(name, train, val, heldout, epochs,
                   outdir, device, seed, sigma=0.0, experiment="baseline",
                   info=None):
    set_seed(seed)
    model = build_model(name)
    print(f"RUN {experiment}: {name}, epochs={epochs}, noise={sigma}")
    history, seconds = train_model(
        model, train, val, epochs, device, seed, sigma=sigma
    )
    scores, pred, cm = evaluate(model, heldout, device, seed=seed)
    tag = f"{experiment}_{name}_s{sigma:.2f}".replace(".", "p")
    torch.save(model.cpu().state_dict(), outdir / (tag + ".pt"))
    model.to(device)
    write_csv(
        outdir / (tag + "_history.csv"),
        [{"model": name, **r} for r in history]
    )
    np.savetxt(outdir / (tag + "_confusion.csv"), cm, fmt="%d", delimiter=",")
    record = {
        "experiment": experiment, "model": name,
        "train_noise": sigma, "epochs": epochs, "seed": seed,
        "train_seconds": round(seconds, 4),
        "parameters": parameter_count(model), **scores
    }
    if info:
        record.update(info)
    return record, model
