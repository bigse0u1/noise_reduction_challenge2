"""MP-SENet: 크기·위상 병렬 복원 + 시간·주파수 Conformer.

Y.-X. Lu, Y. Ai, Z.-H. Ling, "MP-SENet: A Speech Enhancement Model with Parallel Denoising of
Magnitude and Phase Spectra", Interspeech 2023 (arXiv:2305.13686) 의 구조를 논문 설명을 바탕으로
이 저장소의 STFTModel 형식에 맞춰 다시 작성했습니다 (공식 코드를 복사하지 않음, Metric 판별기 제외).

흐름
  noisy STFT → [압축 크기 |Y|^c, 위상 ∠Y] 2채널 (B, 2, T, F)
  → DenseEncoder (dilated DenseBlock + 주파수축 stride 2)
  → TS-Conformer × N (시간축 Conformer → 주파수축 Conformer)
  → MaskDecoder : 크기 마스크 (learnable sigmoid, 0~beta) × |Y|^c
  → PhaseDecoder: (실수, 허수) 두 출력의 atan2 로 위상을 직접 예측
  → 복원 크기^(1/c) · e^{j·위상}
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .base import STFTModel


def _fit_freq(x: torch.Tensor, size: int) -> torch.Tensor:
    """마지막 축(주파수) 길이를 size에 맞춥니다."""
    if x.shape[-1] > size:
        return x[..., :size]
    if x.shape[-1] < size:
        return F.pad(x, (0, size - x.shape[-1]))
    return x


class DenseBlock(nn.Module):
    """시간축 dilation 1, 2, 4, 8 을 쌓은 DenseNet 블록 (입력·이전 출력을 모두 이어 붙임)."""

    def __init__(self, channels: int, depth: int = 4, kernel=(3, 3)):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(depth):
            dil = 2 ** i
            self.layers.append(nn.Sequential(
                nn.Conv2d(channels * (i + 1), channels, kernel, dilation=(dil, 1),
                          padding=(dil * (kernel[0] - 1) // 2, (kernel[1] - 1) // 2)),
                nn.InstanceNorm2d(channels, affine=True),
                nn.PReLU(channels)))

    def forward(self, x):
        skip = x
        for layer in self.layers:
            x = layer(skip)
            skip = torch.cat([x, skip], dim=1)
        return x


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * mult), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(dim * mult, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class ConvModule(nn.Module):
    """Conformer 합성곱 모듈: pointwise → GLU → depthwise → BN → SiLU → pointwise."""

    def __init__(self, dim: int, expansion: int = 2, kernel: int = 31, dropout: float = 0.0):
        super().__init__()
        inner = dim * expansion
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Conv1d(dim, inner * 2, 1)
        self.dw = nn.Conv1d(inner, inner, kernel, padding=kernel // 2, groups=inner)
        self.bn = nn.BatchNorm1d(inner)
        self.pw2 = nn.Conv1d(inner, dim, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # [N, L, D]
        x = self.norm(x).transpose(1, 2)
        x = F.glu(self.pw1(x), dim=1)
        x = F.silu(self.bn(self.dw(x)))
        return self.drop(self.pw2(x)).transpose(1, 2)


class ConformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, ff_mult: int = 4, conv_kernel: int = 31, dropout: float = 0.0):
        super().__init__()
        self.ff1 = FeedForward(dim, ff_mult, dropout)
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.conv = ConvModule(dim, kernel=conv_kernel, dropout=dropout)
        self.ff2 = FeedForward(dim, ff_mult, dropout)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x):  # [N, L, D]
        x = x + 0.5 * self.ff1(x)
        h = self.attn_norm(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)


class TSConformer(nn.Module):
    """시간축 Conformer(주파수 빈마다) → 주파수축 Conformer(프레임마다)."""

    def __init__(self, dim: int, **kw):
        super().__init__()
        self.time = ConformerBlock(dim, **kw)
        self.freq = ConformerBlock(dim, **kw)

    def forward(self, x):  # [B, C, T, F]
        b, c, t, f = x.shape
        h = x.permute(0, 3, 2, 1).reshape(b * f, t, c)
        h = self.time(h) + h
        h = h.reshape(b, f, t, c).permute(0, 2, 1, 3).reshape(b * t, f, c)
        h = self.freq(h) + h
        return h.reshape(b, t, f, c).permute(0, 3, 1, 2)


class LearnableSigmoid(nn.Module):
    """beta · sigmoid(slope_f · x), 주파수마다 기울기를 학습. 마스크 범위는 (0, beta)."""

    def __init__(self, freq_bins: int, beta: float = 2.0):
        super().__init__()
        self.beta = beta
        self.slope = nn.Parameter(torch.ones(freq_bins))

    def forward(self, x):  # [..., F]
        return self.beta * torch.sigmoid(self.slope * x)


class MPSENet(STFTModel):
    def __init__(self, n_fft: int = 400, hop: int = 100, channels: int = 64, num_blocks: int = 4,
                 heads: int = 4, ff_mult: int = 4, conv_kernel: int = 31, dense_depth: int = 4,
                 compress: float = 0.3, beta: float = 2.0, dropout: float = 0.0, grad_ckpt: bool = False):
        super().__init__(n_fft, hop)
        self.compress = compress
        self.grad_ckpt = grad_ckpt  # 학습 시 Conformer 블록 활성값을 저장하지 않고 역전파 때 다시 계산 (메모리↓, 속도↓)
        c = channels
        fb = self.freq_bins

        self.enc_in = nn.Sequential(nn.Conv2d(2, c, 1), nn.InstanceNorm2d(c, affine=True), nn.PReLU(c))
        self.enc_dense = DenseBlock(c, dense_depth)
        self.enc_down = nn.Sequential(nn.Conv2d(c, c, (1, 3), stride=(1, 2)),
                                      nn.InstanceNorm2d(c, affine=True), nn.PReLU(c))

        self.blocks = nn.ModuleList([TSConformer(c, heads=heads, ff_mult=ff_mult, conv_kernel=conv_kernel,
                                                 dropout=dropout) for _ in range(num_blocks)])

        self.mask_dense = DenseBlock(c, dense_depth)
        self.mask_up = nn.ConvTranspose2d(c, c, (1, 3), stride=(1, 2))
        self.mask_out = nn.Sequential(nn.Conv2d(c, 1, 1), nn.InstanceNorm2d(1, affine=True), nn.PReLU(1),
                                      nn.Conv2d(1, 1, 1))
        self.mask_act = LearnableSigmoid(fb, beta)

        self.phase_dense = DenseBlock(c, dense_depth)
        self.phase_up = nn.Sequential(nn.ConvTranspose2d(c, c, (1, 3), stride=(1, 2)),
                                      nn.InstanceNorm2d(c, affine=True), nn.PReLU(c))
        self.phase_r = nn.Conv2d(c, 1, 1)
        self.phase_i = nn.Conv2d(c, 1, 1)

    def estimate(self, spec: torch.Tensor) -> torch.Tensor:  # [B, F, T] complex
        fb = spec.shape[1]
        mag_c = spec.abs().clamp_min(1e-8).pow(self.compress).transpose(1, 2)  # [B, T, F]
        phase = torch.angle(spec).transpose(1, 2)
        x = torch.stack([mag_c, phase], dim=1)  # [B, 2, T, F]

        x = self.enc_down(self.enc_dense(self.enc_in(x)))
        for block in self.blocks:
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        m = _fit_freq(self.mask_up(self.mask_dense(x)), fb)
        m = self.mask_act(self.mask_out(m).squeeze(1).float())  # [B, T, F]

        p = _fit_freq(self.phase_up(self.phase_dense(x)), fb)
        real, imag = self.phase_r(p).squeeze(1).float(), self.phase_i(p).squeeze(1).float()
        est_phase = torch.atan2(imag + 1e-8, real + 1e-8)

        # 하한 1e-5: 크기가 float32에서 정확히 0이 되면 angle/abs의 기울기가 0×∞ = NaN이 됩니다
        # (위상 손실이 angle(복원 스펙트럼)을 쓰기 때문). 1e-5는 들리지 않는 수준입니다.
        est_mag = (mag_c.float() * m).pow(1.0 / self.compress).clamp_min(1e-5)
        return torch.polar(est_mag, est_phase).transpose(1, 2)
