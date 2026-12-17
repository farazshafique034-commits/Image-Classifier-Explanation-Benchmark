"""ResNet-50 architecture with Torchvision V1.5 checkpoint compatibility."""

import torch
from torch import nn


class Bottleneck(nn.Module):
    """Three convolutions with a residual connection."""

    expansion = 4

    def __init__(self, in_channels: int, channels: int, stride: int = 1):
        super().__init__()
        out_channels = channels * self.expansion

        self.conv1 = nn.Conv2d(in_channels, channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(
            channels, channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        identity = inputs if self.downsample is None else self.downsample(inputs)
        features = self.relu(self.bn1(self.conv1(inputs)))
        features = self.relu(self.bn2(self.conv2(features)))
        features = self.bn3(self.conv3(features))
        return self.relu(features + identity)


class ResNet50(nn.Module):
    """Build the four residual stages containing 3, 4, 6, and 3 blocks."""

    def __init__(self, num_classes: int = 1000):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self.build_stage(64, 64, 3, stride=1)
        self.layer2 = self.build_stage(256, 128, 4, stride=2)
        self.layer3 = self.build_stage(512, 256, 6, stride=2)
        self.layer4 = self.build_stage(1024, 512, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(2048, num_classes)

    @staticmethod
    def build_stage(in_channels: int, channels: int, blocks: int, stride: int):
        stage = [Bottleneck(in_channels, channels, stride)]
        stage.extend(
            Bottleneck(channels * Bottleneck.expansion, channels)
            for _ in range(blocks - 1)
        )
        return nn.Sequential(*stage)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.maxpool(self.relu(self.bn1(self.conv1(inputs))))
        features = self.layer1(features)
        features = self.layer2(features)
        features = self.layer3(features)
        features = self.layer4(features)
        pooled = torch.flatten(self.avgpool(features), 1)
        return self.fc(pooled)
