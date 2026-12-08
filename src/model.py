"""Models (Objective 2): a small CNN baseline, ResNet-18 and EfficientNet-B0.

Every model has the same shape:
    features (CNN backbone)  ->  average + max pooling  ->  dropout  ->  1 logit

The single output is the logit for "tampered"; sigmoid(logit) is the
probability that the image is tampered.

Average + max pooling: a forgery is often a small local patch. Average
pooling alone spreads its signal over the whole image and dilutes it; max
pooling keeps the strongest local response. Using both works on small and
large edits, and lets the model run on images of any size.

`model.target_layer` is the last feature block; Grad-CAM hooks into it.
"""
from __future__ import annotations

import warnings

import torch
import torch.nn as nn

ARCHS = ("simple_cnn", "resnet18", "efficientnet_b0")


class AvgMaxPool(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)


def conv_block(c_in: int, c_out: int, pool: bool) -> nn.Sequential:
    layers = [
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


def simple_cnn_features(in_ch: int = 3) -> tuple[nn.Sequential, int]:
    """4 conv blocks (32-64-128-256 channels), total stride 8."""
    feats = nn.Sequential(
        conv_block(in_ch, 32, pool=True),
        conv_block(32, 64, pool=True),
        conv_block(64, 128, pool=True),
        conv_block(128, 256, pool=False),
    )
    return feats, 256


def _load_tv(builder, weights_enum, pretrained: bool):
    """Build a torchvision model, with ImageNet weights if possible.
    Returns (model, True if ImageNet weights were loaded)."""
    if pretrained:
        try:
            return builder(weights=weights_enum.DEFAULT), True
        except Exception as e:  # no internet, blocked download, ...
            warnings.warn(f"Could not download pretrained weights ({e}). Using random init.")
    return builder(weights=None), False


class ForgeryNet(nn.Module):
    def __init__(self, features: nn.Module, channels: int, dropout: float = 0.3):
        super().__init__()
        self.features = features
        self.pool = AvgMaxPool()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * channels, 1))

    @property
    def target_layer(self) -> nn.Module:
        return self.features[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x))).squeeze(1)


def build_model(arch: str, pretrained: bool = True, dropout: float = 0.3) -> ForgeryNet:
    import torchvision.models as tvm

    loaded = False
    if arch == "simple_cnn":
        feats, ch = simple_cnn_features()
    elif arch == "resnet18":
        m, loaded = _load_tv(tvm.resnet18, tvm.ResNet18_Weights, pretrained)
        feats = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
        ch = 512
    elif arch == "efficientnet_b0":
        m, loaded = _load_tv(tvm.efficientnet_b0, tvm.EfficientNet_B0_Weights, pretrained)
        feats, ch = m.features, 1280
    else:
        raise ValueError(f"Unknown arch '{arch}'. Choose from {ARCHS}.")
    net = ForgeryNet(feats, ch, dropout)
    net.pretrained_loaded = loaded       # True only if ImageNet weights were really loaded
    return net


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
