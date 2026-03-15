"""
ResNet18 model adapted for CIFAR-10 (32x32 images).

Task: Multi-class image classification (10 classes)
Model: ResNet18 — chosen over VGG16 (too many params for 32x32) and a simple CNN
       (underfits on CIFAR-10). ResNet's skip connections mitigate vanishing gradients
       and achieve ~93%+ accuracy with fewer parameters.
Supervision: Fully supervised with one-hot class labels.

Loss function (symbolically):
    L = -(1/N) * Σ_{i=1}^{N} Σ_{c=1}^{C} y_{ic} * log(p_{ic})  +  λ * ||θ||_2^2

    where:
    - N = batch size, C = 10 classes
    - y_{ic} = 1 if sample i belongs to class c, else 0
    - p_{ic} = softmax probability for class c
    - λ * ||θ||_2^2 = L2 regularization (weight_decay in AdamW)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(p=dropout)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet18CIFAR(nn.Module):
    """ResNet18 adapted for CIFAR-10 (smaller initial conv, no maxpool)."""

    def __init__(self, num_classes=10, dropout=0.3):
        super().__init__()
        self.in_channels = 64

        # Smaller initial conv for 32x32 input (instead of 7x7 for ImageNet)
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(64, 2, stride=1, dropout=dropout)
        self.layer2 = self._make_layer(128, 2, stride=2, dropout=dropout)
        self.layer3 = self._make_layer(256, 2, stride=2, dropout=dropout)
        self.layer4 = self._make_layer(512, 2, stride=2, dropout=dropout)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, out_channels, num_blocks, stride, dropout):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_channels, out_channels, s, dropout))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out


def build_model(num_classes: int = 10, dropout: float = 0.3) -> ResNet18CIFAR:
    """Build and return the ResNet18 model for CIFAR-10."""
    return ResNet18CIFAR(num_classes=num_classes, dropout=dropout)
