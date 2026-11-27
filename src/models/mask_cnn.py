"""예제 노트북의 3층 CNN 마스크 모델 (state_dict 키가 노트북과 동일)."""
from __future__ import annotations

import torch
from torch import nn

from .base import STFTModel


class MaskCNN(STFTModel):
    def __init__(self, n_fft: int = 512, hop: int = 128, hidden_channels=(64, 64),
                 kernel_sizes=(5, 3, 1)):
        super().__init__(n_fft, hop)
        bins = self.freq_bins
        c1, c2 = hidden_channels
        k1, k2, k3 = kernel_sizes
        self.mask_net = nn.Sequential(
            nn.Conv1d(bins, c1, kernel_size=k1, padding=k1 // 2),
            nn.ReLU(),
            nn.Conv1d(c1, c2, kernel_size=k2, padding=k2 // 2),
            nn.ReLU(),
            nn.Conv1d(c2, bins, kernel_size=k3, padding=k3 // 2),
            nn.Sigmoid(),
        )

    def estimate(self, spec: torch.Tensor) -> torch.Tensor:
        mask = self.mask_net(torch.log1p(spec.abs()))
        return mask.float() * spec
