"""세밀한 보정 신경망 (5회차, E49).

입력: 잡음 음성과 모델 3개의 복원 음성 (STFT). 출력: 시간-주파수 칸마다 네 신호를 섞는 복소 비율과 이득.
크기뿐 아니라 위상도 고칠 수 있고, 처음에는 4회차 앙상블 비율과 같은 출력에서 시작합니다.
보정한 음성에 후처리 곡선(src/postfilter.eq_weight)을 적용하며, 4회차의 시간별 적응형 필터를 대신합니다.
학습: scripts/train_corrector.py (train 음성만 사용)
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

BASE_WEIGHTS = (0.5, 0.2, 0.3)   # 시작 비율 (MP-SENet, MossFormerGAN, ZipEnhancer). 학습 때와 같아야 함
N_FFT, HOP = 512, 128


def stft(x: torch.Tensor, n: int = N_FFT, hop: int = HOP) -> torch.Tensor:
    return torch.stft(x, n, hop, window=torch.hann_window(n, device=x.device), return_complex=True)


def compress(spec: torch.Tensor, p: float = 0.3):
    mag = torch.sqrt(spec.real ** 2 + spec.imag ** 2 + 1e-8)
    return spec * mag ** (p - 1), mag ** p


class DualPath(nn.Module):
    """주파수 방향 GRU → 시간 방향 GRU."""

    def __init__(self, c: int):
        super().__init__()
        self.nf, self.nt = nn.LayerNorm(c), nn.LayerNorm(c)
        self.f = nn.GRU(c, c // 2, batch_first=True, bidirectional=True)
        self.t = nn.GRU(c, c // 2, batch_first=True, bidirectional=True)
        self.pf, self.pt = nn.Linear(c, c), nn.Linear(c, c)

    def forward(self, x):
        B, C, F, T = x.shape
        y = x.permute(0, 3, 2, 1).reshape(B * T, F, C)
        y = y + self.pf(self.f(self.nf(y))[0])
        y = y.view(B, T, F, C).transpose(1, 2).reshape(B * F, T, C)
        y = y + self.pt(self.t(self.nt(y))[0])
        return y.view(B, F, T, C).permute(0, 3, 1, 2)


class CorrectionNet(nn.Module):
    def __init__(self, c: int = 48, blocks: int = 3):
        super().__init__()
        def block(conv):
            return nn.Sequential(conv, nn.GroupNorm(4, c), nn.PReLU(c))
        self.a = block(nn.Conv2d(13, c, (5, 3), (2, 1), (2, 1)))
        self.b = block(nn.Conv2d(c, c, (5, 3), (2, 1), (2, 1)))
        self.m = nn.Sequential(*[DualPath(c) for _ in range(blocks)])
        self.ub = block(nn.ConvTranspose2d(2 * c, c, (5, 3), (2, 1), (2, 1)))
        self.ua = block(nn.ConvTranspose2d(2 * c, c, (5, 3), (2, 1), (2, 1)))
        self.o = nn.Conv2d(c, 9, 3, padding=1)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def forward(self, noisy: torch.Tensor, est: torch.Tensor) -> torch.Tensor:
        """noisy [B, T], est [B, 3, T] → 보정한 파형 [B, T] (후처리 곡선 적용 전)."""
        B, _, T = est.shape
        w = torch.tensor(BASE_WEIGHTS, device=noisy.device)
        rms = (w[None, :, None] * est).sum(1).pow(2).mean(1).sqrt().clamp_min(1e-6)
        z = torch.cat([noisy[:, None], est], 1) / rms[:, None, None]
        S = stft(z.reshape(B * 4, T))
        S = S.view(B, 4, *S.shape[1:])
        C, mag = compress(S)
        freq = torch.linspace(-1, 1, S.shape[2], device=noisy.device)[None, None, :, None].expand(B, 1, -1, S.shape[3])
        h = torch.cat([C.real, C.imag, mag, freq], 1).float()
        with torch.autocast(noisy.device.type, torch.bfloat16, enabled=noisy.device.type == "cuda"):
            a = self.a(h)
            b = self.b(a)
            d = self.m(b)
            d = self.ub(torch.cat([d, b], 1))
            o = self.o(self.ua(torch.cat([d, a], 1)))
        o = o.float()
        q = torch.tanh(o[:, :8])
        cw = torch.complex(q[:, :4], q[:, 4:])
        cw = torch.cat([cw[:, :1], cw[:, 1:] + w[None, :, None, None]], 1)
        Y = (cw * S).sum(1) * torch.exp(1.4 * torch.tanh(o[:, 8]))
        y = torch.istft(Y, N_FFT, HOP, window=torch.hann_window(N_FFT, device=noisy.device), length=T)
        return y * rms[:, None]


class Corrector:
    """보정 신경망 여러 개의 출력 평균."""

    def __init__(self, path: str | Path, device: torch.device | str = "cpu"):
        self.nets = []
        for item in torch.load(path, map_location="cpu", weights_only=True)["nets"]:
            net = CorrectionNet(*item["cfg"])
            net.load_state_dict(item["state_dict"])
            self.nets.append(net.to(device).eval())

    @torch.inference_mode()
    def __call__(self, noisy: torch.Tensor, est: torch.Tensor) -> torch.Tensor:
        """noisy [T], est [3, T] → [T]."""
        return torch.stack([net(noisy[None], est[None])[0] for net in self.nets]).mean(0)
