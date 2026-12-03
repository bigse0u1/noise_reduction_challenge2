"""공식 MP-SENet(원래 크기)을 우리 학습·추론 틀(STFTModel)에 연결하는 래퍼.

- 모델 본체: src/models/official_mpsenet/ (공식 코드, MIT)
- 사전학습 가중치: weights/pretrained/mpsenet_g_best_dns (공식 best_ckpt/g_best_dns, DNS Challenge 학습)
  → configs에서 train.init_from 으로 불러와 미세조정합니다 (train.py).
- 공식 추론과 같게 입력 파형의 에너지를 1로 맞춘 뒤(norm_factor) 처리하고, 출력에서 되돌립니다.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .base import STFTModel
from .official_mpsenet.model import MPNet


class _MHANoWeights(nn.MultiheadAttention):
    """계산은 같고, 어텐션 가중치를 돌려주지 않아 메모리 효율적인 SDPA 커널을 씁니다 (학습 메모리 절감)."""

    def forward(self, query, key, value, **kw):
        kw["need_weights"] = False
        return super().forward(query, key, value, **kw)


class MPSENetOfficial(STFTModel):
    def __init__(self, n_fft: int = 400, hop: int = 100, dense_channel: int = 64, num_blocks: int = 4,
                 compress: float = 0.3, beta: float = 2.0, energy_norm: bool = True, grad_ckpt: bool = False):
        super().__init__(n_fft, hop)
        self.compress, self.energy_norm = compress, energy_norm
        h = SimpleNamespace(dense_channel=dense_channel, n_fft=n_fft, beta=beta)
        self.net = MPNet(h, num_tsblocks=num_blocks)
        self.grad_ckpt = grad_ckpt
        for mod in self.net.modules():
            if type(mod) is nn.MultiheadAttention:
                mod.__class__ = _MHANoWeights

    def _run_net(self, amp, pha):
        """MPNet.forward와 같은 계산. 학습 중에는 블록별 그래디언트 체크포인팅(선택)."""
        if not (self.grad_ckpt and self.training and torch.is_grad_enabled()):
            return self.net(amp, pha)[:2]
        net = self.net
        x = net.dense_encoder(torch.stack((amp, pha), dim=-1).permute(0, 3, 2, 1))
        for block in net.TSTransformer:
            x = checkpoint(block, x, use_reentrant=False)
        return amp * net.mask_decoder(x), net.phase_decoder(x)

    def estimate(self, spec: torch.Tensor) -> torch.Tensor:  # [B, F, T] complex
        re, im = spec.real.float(), spec.imag.float()
        mag = torch.sqrt(re ** 2 + im ** 2 + 1e-9).pow(self.compress)  # 공식 mag_pha_stft와 같은 계산
        pha = torch.atan2(im + 1e-10, re + 1e-5)
        amp_g, pha_g = self._run_net(mag, pha)
        # 하한 1e-5: 위상 손실의 angle() 기울기가 크기 0에서 NaN이 되는 것을 방지
        est_mag = amp_g.float().clamp_min(0).pow(1.0 / self.compress).clamp_min(1e-5)
        return torch.polar(est_mag, pha_g.float())

    def _norm(self, noisy: torch.Tensor) -> torch.Tensor:
        if not self.energy_norm:
            return noisy.new_ones(noisy.shape[0])
        return torch.sqrt(noisy.shape[-1] / noisy.float().pow(2).sum(-1).clamp_min(1e-8))

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        nf = self._norm(noisy)
        return self.estimate(self.stft(noisy * nf[:, None])) / nf[:, None, None]
