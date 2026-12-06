# -*- coding: utf-8 -*-
"""Result serialisation (CSV) and plotting helpers."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def write_csv(path: Path, rows):
    rows = list(rows)
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def plot_line(rows, key, xlabel, name, outdir, x_type=float):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    names = sorted(set(row["model"] for row in rows))
    for model in names:
        subset = sorted(
            (row for row in rows if row["model"] == model),
            key=lambda row: x_type(row[key])
        )
        ax.plot(
            [x_type(r[key]) for r in subset],
            [float(r["accuracy"]) for r in subset],
            marker="o", label=model, linewidth=2
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Accuracy (%)")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(outdir / name, dpi=300)
    plt.close(fig)


def plot_confusion(cm, outdir):
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center",
                    fontsize=7, color="white" if cm[i, j] > cm.max()/2 else "black")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(outdir / "cnn_confusion_matrix.png", dpi=300)
    plt.close(fig)


def plot_3d(rows, xkey, xlabel, filename, outdir):
    if not rows:
        return
    models = sorted(set(r["model"] for r in rows))
    xs = sorted(set(float(r[xkey]) for r in rows))
    lookup = {(r["model"], float(r[xkey])): r["accuracy"] for r in rows}
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    for yi, model in enumerate(models):
        for xi, value in enumerate(xs):
            if (model, value) in lookup:
                z = float(lookup[(model, value)])
                ax.bar3d(xi, yi, 0, 0.55, 0.55, z, alpha=0.8, shade=True)
    ax.set_xticks(np.arange(len(xs)) + 0.25)
    ax.set_xticklabels([f"{x:g}" for x in xs])
    ax.set_yticks(np.arange(len(models)) + 0.25)
    ax.set_yticklabels(models)
    ax.set_zlabel("Accuracy (%)")
    ax.set_xlabel(xlabel)
    fig.tight_layout()
    fig.savefig(outdir / filename, dpi=300)
    plt.close(fig)
