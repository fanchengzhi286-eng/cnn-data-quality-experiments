# -*- coding: utf-8 -*-
"""Model definitions: Softmax regression, a BP multilayer perceptron and a
CNN with optional BatchNorm / Dropout (used for the ablation study).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SoftmaxNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(784, 10)

    def forward(self, x):
        return self.fc(x.flatten(1))


class BPNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


class CNNNet(nn.Module):
    def __init__(self, use_bn=True, use_dropout=True):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16) if use_bn else nn.Identity()
        self.bn2 = nn.BatchNorm2d(32) if use_bn else nn.Identity()
        self.drop = nn.Dropout(0.35) if use_dropout else nn.Identity()
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn1(self.c1(x))), 2)
        x = F.max_pool2d(F.relu(self.bn2(self.c2(x))), 2)
        x = F.relu(self.fc1(x.flatten(1)))
        return self.fc2(self.drop(x))


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def verify_architectures() -> None:
    expected = {
        "Softmax": (SoftmaxNet(), 7850),
        "BP": (BPNet(), 235146),
        "CNN": (CNNNet(), 207018),
        "CNN_no_BN": (CNNNet(use_bn=False), 206922),
        "CNN_no_dropout": (CNNNet(use_dropout=False), 207018),
    }
    for name, (model, n) in expected.items():
        actual = parameter_count(model)
        assert actual == n, (name, actual, n)
        out = model(torch.zeros(2, 1, 28, 28))
        assert out.shape == (2, 10)


def build_model(name: str) -> nn.Module:
    if name == "Softmax":
        return SoftmaxNet()
    if name == "BP":
        return BPNet()
    if name == "CNN":
        return CNNNet()
    if name == "CNN_no_BN":
        return CNNNet(use_bn=False)
    if name == "CNN_no_dropout":
        return CNNNet(use_dropout=False)
    raise ValueError(f"未知模型：{name}")
