"""
model.py
========
Model definitions for Audio Deepfake Detection.
Currently supports:
  - ResNet18 (adapted for single-channel spectrogram input)
  - SimpleCNN (3-layer CNN baseline for E3)
"""

import torch
import torch.nn as nn
from torchvision import models

import config


class ResNet18AudioClassifier(nn.Module):
    """ResNet18 adapted for audio spectrogram classification.

    Modifications from standard ResNet18:
      1. First conv layer accepts 1-channel input (instead of 3-channel RGB)
      2. Final FC layer outputs NUM_CLASSES (2 for bonafide/spoof)
    """

    def __init__(self, num_classes=config.NUM_CLASSES, pretrained=False):
        super().__init__()

        # Load base ResNet18
        self.resnet = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT if pretrained else None
        )

        # Modify first conv layer: 3 channels -> 1 channel
        self.resnet.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )

        # Modify final FC layer
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        """
        Args:
            x: (batch, 1, n_features, time_frames)
        Returns:
            logits: (batch, num_classes)
        """
        return self.resnet(x)


class SimpleCNN(nn.Module):
    """Simple 3-layer CNN for audio spectrogram classification (E3 baseline).

    Architecture:
      - Conv(1→32) + BN + ReLU + MaxPool(2)
      - Conv(32→64) + BN + ReLU + MaxPool(2)
      - Conv(64→128) + BN + ReLU + MaxPool(2)
      - Global Average Pooling
      - Dropout(0.3)
      - FC → num_classes
    """

    def __init__(self, num_classes=config.NUM_CLASSES):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        """
        Args:
            x: (batch, 1, n_features, time_frames)
        Returns:
            logits: (batch, num_classes)
        """
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_model(model_name=None, num_classes=None):
    """Factory function to build a model by name.

    Args:
        model_name: 'resnet18' or 'simple_cnn' (default from config)
        num_classes: Number of output classes (default from config)

    Returns:
        nn.Module
    """
    model_name = model_name or config.MODEL_NAME
    num_classes = num_classes or config.NUM_CLASSES

    if model_name == "resnet18":
        return ResNet18AudioClassifier(num_classes=num_classes, pretrained=False)
    elif model_name == "simple_cnn":
        return SimpleCNN(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")


if __name__ == "__main__":
    # Quick test: forward pass with random data
    for name in ["resnet18", "simple_cnn"]:
        model = build_model(name)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Model: {name}, Parameters: {n_params:,}")

        # Simulate a batch: (batch=4, channels=1, freq=80, time=397)
        dummy_input = torch.randn(4, 1, 80, 397)
        output = model(dummy_input)
        print(f"  Input shape:  {dummy_input.shape}")
        print(f"  Output shape: {output.shape}")
        print()

