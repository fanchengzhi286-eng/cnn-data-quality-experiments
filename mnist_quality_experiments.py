# -*- coding: utf-8 -*-
"""MNIST data-quality experiments: complete, executable entry point.

Experiments on how training-data quality constrains CNN classification
performance on MNIST, comparing Softmax regression, a BP network and a CNN.

Run:
    python mnist_quality_experiments.py --mode smoke
    python mnist_quality_experiments.py --mode all --device cpu
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import PAPER_REFERENCE, TEST_SIGMAS, TRAIN_SIGMAS, TRAIN_SIZES
from data import inject_noise, load_mnist
from models import verify_architectures
from reporting import plot_3d, plot_confusion, plot_line, write_csv
from training import evaluate, run_experiment, set_seed


def smoke_test(outdir: Path):
    print("Running synthetic CPU smoke test. This is not a research result.")
    verify_architectures()
    set_seed(2026)
    train = (torch.rand(32, 1, 28, 28), torch.arange(32) % 10)
    valid = (torch.rand(20, 1, 28, 28), torch.arange(20) % 10)
    for name in ("Softmax", "BP", "CNN", "CNN_no_BN",
                 "CNN_no_dropout"):
        rec, _ = run_experiment(
            name, train, valid, valid, 1, outdir,
            torch.device("cpu"), 2026, experiment="smoke"
        )
        assert 0.0 <= rec["accuracy"] <= 100.0
    trial = inject_noise(valid[0], 0.2, seed=2026)
    assert trial.min() >= 0.0 and trial.max() <= 1.0
    print("SMOKE TEST PASSED")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["smoke", "all", "baseline", "sample_size",
                           "test_noise", "train_noise", "ablation"],
        default="all"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("./mnist_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("./results"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"],
                        default="cpu")
    args = parser.parse_args()
    outdir = args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)
    verify_architectures()
    if args.mode == "smoke":
        smoke_test(outdir)
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu")
    device = torch.device(
        "cuda" if (args.device == "cuda" or
                   (args.device == "auto" and torch.cuda.is_available()))
        else "cpu"
    )
    trainsets, val, heldout, pools, val_idx, test_idx = load_mnist(
        args.data_dir, args.seed
    )
    np.savetxt(outdir / "val_indices.csv", val_idx, fmt="%d")
    np.savetxt(outdir / "test_indices.csv", test_idx, fmt="%d")
    for n, indices in pools.items():
        np.savetxt(outdir / f"train_indices_{n}.csv", indices, fmt="%d")
    (outdir / "run_config.json").write_text(
        json.dumps(
            {"mode": args.mode, "seed": args.seed, "device": str(device),
             "epochs_baseline": 6, "epochs_other": 4,
             "batch_size": 256, "learning_rate": 0.001,
             "val_n": 1000, "test_n": 2000,
             "protocol": "MNIST official-test disjoint validation/test split"},
            ensure_ascii=False, indent=2
        ), encoding="utf-8"
    )
    results = {}
    baseline_models = {}
    if args.mode in ("all", "baseline", "test_noise"):
        rows = []
        for name in ("Softmax", "BP", "CNN"):
            record, model = run_experiment(
                name, trainsets[12000], val, heldout, 6, outdir,
                device, args.seed, experiment="baseline",
                info={"train_n": 12000}
            )
            rows.append(record)
            baseline_models[name] = model
            if name == "CNN":
                _, _, cm = evaluate(model, heldout, device, seed=args.seed)
                plot_confusion(cm, outdir)
        write_csv(outdir / "baseline_results.csv", rows)
        results["baseline"] = rows
        # 历史论文值仅供核对，与重新运行的结果严格分离。
        comparison = []
        for row in rows:
            comparison.append({
                "model": row["model"], "paper_accuracy": PAPER_REFERENCE[row["model"]],
                "rerun_accuracy": row["accuracy"],
                "delta_pp": round(row["accuracy"] - PAPER_REFERENCE[row["model"]], 4)
            })
        write_csv(outdir / "historical_vs_rerun.csv", comparison)
    if args.mode in ("all", "sample_size"):
        rows = []
        for size in TRAIN_SIZES:
            for name in ("BP", "CNN"):
                record, _ = run_experiment(
                    name, trainsets[size], val, heldout, 4,
                    outdir, device, args.seed, experiment="sample_size",
                    info={"train_n": size}
                )
                rows.append(record)
        write_csv(outdir / "sample_size_results.csv", rows)
        plot_line(rows, "train_n", "Training samples",
                  "sample_size_accuracy.png", outdir, int)
        plot_3d(rows, "train_n", "Training samples",
                "sample_size_3d.png", outdir)
        results["sample_size"] = rows
    if args.mode in ("all", "test_noise"):
        rows = []
        for name in ("BP", "CNN"):
            model = baseline_models[name]
            for sigma in TEST_SIGMAS:
                scores, _, cm = evaluate(
                    model, heldout, device, sigma=sigma, seed=args.seed
                )
                rows.append({
                    "experiment": "test_noise", "model": name,
                    "sigma": sigma, **scores
                })
        write_csv(outdir / "test_noise_results.csv", rows)
        plot_line(rows, "sigma", "Gaussian noise sigma",
                  "test_noise_accuracy.png", outdir, float)
        plot_3d(rows, "sigma", "Gaussian noise sigma",
                "test_noise_3d.png", outdir)
        results["test_noise"] = rows
    if args.mode in ("all", "train_noise"):
        rows = []
        for sigma in TRAIN_SIGMAS:
            record, _ = run_experiment(
                "CNN", trainsets[12000], val, heldout, 4,
                outdir, device, args.seed, sigma=sigma,
                experiment="train_noise", info={"train_n": 12000}
            )
            rows.append(record)
        write_csv(outdir / "train_noise_results.csv", rows)
        results["train_noise"] = rows
    if args.mode in ("all", "ablation"):
        rows = []
        for name in ("CNN", "CNN_no_BN", "CNN_no_dropout"):
            record, _ = run_experiment(
                name, trainsets[12000], val, heldout, 4,
                outdir, device, args.seed, experiment="ablation",
                info={"train_n": 12000}
            )
            rows.append(record)
        write_csv(outdir / "ablation_results.csv", rows)
        results["ablation"] = rows
    (outdir / "run_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print("Completed; outputs:", outdir.resolve())


if __name__ == "__main__":
    main()
