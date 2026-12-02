"""MNIST autoencoder architecture supplied with the SparSink AE code."""

from __future__ import annotations

import torch
from torch import nn


class MNISTEncoder(nn.Module):
    def __init__(
        self,
        init_num_filters: int = 16,
        lrelu_slope: float = 0.2,
        inter_fc_dim: int = 128,
        embedding_dim: int = 10,
    ) -> None:
        super().__init__()
        self.embedding_dim_ = embedding_dim
        self.features = nn.Sequential(
            nn.Conv2d(1, init_num_filters, kernel_size=3, padding=1),
            nn.LeakyReLU(lrelu_slope, inplace=True),
            nn.Conv2d(init_num_filters, init_num_filters, kernel_size=3, padding=1),
            nn.LeakyReLU(lrelu_slope, inplace=True),
            nn.AvgPool2d(kernel_size=2),
            nn.Conv2d(init_num_filters, 2 * init_num_filters, kernel_size=3, padding=1),
            nn.LeakyReLU(lrelu_slope, inplace=True),
            nn.Conv2d(2 * init_num_filters, 2 * init_num_filters, kernel_size=3, padding=1),
            nn.LeakyReLU(lrelu_slope, inplace=True),
            nn.AvgPool2d(kernel_size=2),
            nn.Conv2d(2 * init_num_filters, 4 * init_num_filters, kernel_size=3, padding=1),
            nn.LeakyReLU(lrelu_slope, inplace=True),
            nn.Conv2d(4 * init_num_filters, 4 * init_num_filters, kernel_size=3, padding=1),
            nn.LeakyReLU(lrelu_slope, inplace=True),
            nn.AvgPool2d(kernel_size=2, padding=1),
        )
        self.fc = nn.Sequential(
            nn.Linear(4 * init_num_filters * 4 * 4, inter_fc_dim),
            nn.ReLU(inplace=True),
            nn.Linear(inter_fc_dim, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.fc(x.reshape(x.shape[0], -1))


class MNISTDecoder(nn.Module):
    def __init__(
        self,
        init_num_filters: int = 16,
        lrelu_slope: float = 0.2,
        inter_fc_dim: int = 128,
        embedding_dim: int = 10,
    ) -> None:
        super().__init__()
        self.init_num_filters = init_num_filters
        self.fc = nn.Sequential(
            nn.Linear(embedding_dim, inter_fc_dim),
            nn.Linear(inter_fc_dim, 4 * init_num_filters * 4 * 4),
            nn.ReLU(inplace=True),
        )
        self.features = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(4 * init_num_filters, 4 * init_num_filters, kernel_size=3, padding=1),
            nn.LeakyReLU(lrelu_slope, inplace=True),
            nn.Conv2d(4 * init_num_filters, 4 * init_num_filters, kernel_size=3, padding=1),
            nn.LeakyReLU(lrelu_slope, inplace=True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(4 * init_num_filters, 4 * init_num_filters, kernel_size=3),
            nn.LeakyReLU(lrelu_slope, inplace=True),
            nn.Conv2d(4 * init_num_filters, 4 * init_num_filters, kernel_size=3, padding=1),
            nn.LeakyReLU(lrelu_slope, inplace=True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(4 * init_num_filters, 2 * init_num_filters, kernel_size=3, padding=1),
            nn.LeakyReLU(lrelu_slope, inplace=True),
            nn.Conv2d(2 * init_num_filters, 2 * init_num_filters, kernel_size=3, padding=1),
            nn.LeakyReLU(lrelu_slope, inplace=True),
            nn.Conv2d(2 * init_num_filters, 1, kernel_size=3, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = self.fc(z)
        z = z.reshape(z.shape[0], 4 * self.init_num_filters, 4, 4)
        return torch.sigmoid(self.features(z))


class MNISTAutoencoder(nn.Module):
    def __init__(self, embedding_dim: int = 10) -> None:
        super().__init__()
        self.encoder = MNISTEncoder(embedding_dim=embedding_dim)
        self.decoder = MNISTDecoder(embedding_dim=embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))
