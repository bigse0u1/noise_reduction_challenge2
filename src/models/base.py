"""STFT 영역 모델의 공통 부모 클래스."""
from __future__ import annotations

import torch
from torch import nn


class STFTModel(nn.Module):
    """noisy 파형 → (복원 복소 스펙트럼) 구조의 모델.

    하위 클래스는 ``estimate(spec)``만 구현합니다. STFT/iSTFT는 항상 float32로 계산해
    AMP(bf16) 학습 중에도 수치가 안정적입니다.
    """

    def __init__(self, n_fft: int = 512, hop: int = 128):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("window", torch.hann_window(n_fft))

    @property
    def freq_bins(self) -> int:
        return self.n_fft // 2 + 1

    def stft(self, wave: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=wave.device.type, enabled=False):
            return torch.stft(wave.float(), n_fft=self.n_fft, hop_length=self.hop,
                              window=self.window, return_complex=True)

    def istft(self, spec: torch.Tensor, length: int) -> torch.Tensor:
        with torch.autocast(device_type=spec.device.type, enabled=False):
            return torch.istft(spec, n_fft=self.n_fft, hop_length=self.hop,
                               window=self.window, length=length)

    def estimate(self, spec: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        """[B, T] 파형 → [B, F, frames] 복원 복소 스펙트럼."""
        return self.estimate(self.stft(noisy))

    def enhance(self, noisy: torch.Tensor) -> torch.Tensor:
        """[B, T] 파형 → [B, T] 복원 파형 (입력과 같은 길이)."""
        return self.istft(self(noisy), noisy.shape[-1])
