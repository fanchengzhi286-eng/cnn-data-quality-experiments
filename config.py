# -*- coding: utf-8 -*-
"""Shared experiment configuration: dataset sizes, noise levels, classes.

These constants define the fixed experimental protocol used throughout the
repository (see README.md).
"""
from __future__ import annotations

TRAIN_SIZES = (1000, 3000, 6000, 12000)
TEST_SIGMAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
TRAIN_SIGMAS = (0.0, 0.15, 0.30)
CLASSES = tuple(range(10))
PAPER_REFERENCE = {
    "Softmax": 85.55,
    "BP": 91.85,
    "CNN": 97.05,
}
