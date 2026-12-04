"""MossFormerGAN_SE_16K (ClearerVoice-Studio, Apache-2.0) 래퍼 — 제로샷 추론(enhance) + 미세조정(forward).

가중치: Hugging Face alibabasglab/MossFormerGAN_SE_16K (커밋 dcb1b20) last_best_checkpoint.pt
  → weights/pretrained/mossformergan_se_16k/  (scripts/make_pretrained_ckpt.py 로 우리 추론 형식 변환)
추론 과정은 ClearerVoice의 decode_one_audio_mossformergan_se_16k (10초 이하 입력)와 같게 구현:
에너지 정규화 → 길이를 hop 배수로(앞부분 반복) → Hamming STFT(400/100) → 크기 0.3승 압축 →
모델(실수·허수 출력) → 압축 해제 → iSTFT → 정규화 되돌림.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint

from .base import STFTModel
from .mossformergan_se.generator import MossFormerGAN_SE_16K


class MossFormerGANSE(STFTModel):
    def __init__(self, n_fft: int = 400, hop: int = 100, grad_ckpt: bool = False):
        super().__init__(n_fft, hop)
        self.grad_ckpt = grad_ckpt
        self.window = torch.hamming_window(n_fft, periodic=True)  # 기본 Hann 대신 원본과 같은 Hamming (stft/istft 공통)
        self.net = MossFormerGAN_SE_16K(SimpleNamespace(fft_len=n_fft, mode="inference")).model

    def _norm(self, noisy: torch.Tensor) -> torch.Tensor:
        """에너지 정규화 계수 [B] (원본 decode와 같음). 학습 판별기(train.MetricGAN) 입력에도 씁니다."""
        return torch.sqrt(noisy.shape[-1] / noisy.float().pow(2).sum(-1).clamp_min(1e-8))

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        """학습용: [B, T] → 복원 복소 스펙트럼 [B, F, frames]. enhance와 같은 계산(길이가 hop 배수일 때)."""
        nf = self._norm(noisy)[:, None]
        spec = self.stft(noisy * nf)
        with torch.autocast(device_type=spec.device.type, enabled=False):
            mag, pha = spec.abs().clamp_min(1e-8) ** 0.3, spec.angle()
            inp = torch.stack([mag * torch.cos(pha), mag * torch.sin(pha)], 1).permute(0, 1, 3, 2)
        real, imag = self._run_net(inp)
        with torch.autocast(device_type=spec.device.type, enabled=False):
            out = torch.complex(real.float(), imag.float()).permute(0, 1, 3, 2).squeeze(1)
            # 하한 1e-5: 위상 손실의 angle() 기울기가 크기 0에서 NaN이 되는 것을 방지
            out = torch.polar(out.abs().clamp_min(1e-8) ** (1 / 0.3), out.angle())
            out = torch.polar(out.abs().clamp_min(1e-5), out.angle())
        return out / nf[:, :, None]

    def _run_net(self, x):
        """SyncANet.forward와 같은 계산. 학습 중에는 블록별 그래디언트 체크포인팅(선택)."""
        if not (self.grad_ckpt and self.training and torch.is_grad_enabled()):
            return self.net(x)
        net = self.net
        mag = torch.sqrt(x[:, 0] ** 2 + x[:, 1] ** 2).unsqueeze(1)
        noisy_phase = torch.angle(torch.complex(x[:, 0], x[:, 1])).unsqueeze(1)
        h = net.dense_encoder(torch.cat([mag, x], dim=1))
        for block in net.blocks:
            h = checkpoint(block, h, use_reentrant=False)
        out_mag = net.mask_decoder(h) * mag
        c = net.complex_decoder(h)
        return [out_mag * torch.cos(noisy_phase) + c[:, 0:1], out_mag * torch.sin(noisy_phase) + c[:, 1:2]]

    @torch.no_grad()
    def enhance(self, noisy: torch.Tensor) -> torch.Tensor:  # [B, T] → [B, T], 원본 decode와 출력 동일
        outs = []
        for x in noisy.float():  # 파일 하나씩
            n = x.numel()
            nf = torch.sqrt(n / torch.sum(x ** 2).clamp_min(1e-8))
            pad = math.ceil(n / self.hop) * self.hop - n
            y = torch.cat([x, x[:pad]])[None] * nf
            spec = torch.stft(y, self.n_fft, self.hop, self.n_fft, window=self.window, center=True,
                              onesided=True, return_complex=True)
            mag, pha = spec.abs() ** 0.3, spec.angle()
            inp = torch.stack([mag * torch.cos(pha), mag * torch.sin(pha)], 1).permute(0, 1, 3, 2)
            real, imag = self.net(inp)
            out = torch.complex(real, imag).permute(0, 1, 3, 2).squeeze(1)
            out = torch.polar(out.abs() ** (1 / 0.3), out.angle())
            wav = torch.istft(out, self.n_fft, self.hop, self.n_fft, window=self.window, center=True, onesided=True)
            outs.append((wav[0] / nf)[:n])
        return torch.stack(outs)
