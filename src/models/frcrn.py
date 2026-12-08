"""FRCRN_SE_16K (ClearerVoice-Studio, Apache-2.0) 래퍼 — 제로샷 추론(enhance) + 미세조정(forward).

코드: github.com/modelscope/ClearerVoice-Studio 커밋 6b3774d 의 clearvoice/models/frcrn_se (수정 없이 src/models/frcrn_se/에 복사)
가중치: Hugging Face alibabasglab/FRCRN_SE_16K (커밋 3766e6a) last_best_checkpoint.pt
  → weights/pretrained/frcrn_se_16k/  (scripts/make_pretrained_ckpt.py frcrn 으로 우리 추론 형식 변환)
FRCRN은 자체 ConvSTFT(Hann^0.5, 640/320, 중심 패딩 없음) 위에서 복소 마스크를 두 번 추정하는 파형 입출력 모델입니다.
- enhance: ClearerVoice decode_one_audio_frcrn_se_16k (120초 이하 입력)와 같은 0 패딩 규칙 → model.inference → 원래 길이로 자름
- forward(학습용): enhance와 같은 패딩으로 파형을 복원한 뒤, 손실 계산을 위해 우리 STFT(400/100, 다른 모델과 같은 손실 영역)로 변환
"""
from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .base import STFTModel
from .frcrn_se.frcrn import FRCRN_SE_16K

SR = 16000


class FRCRNSE(STFTModel):
    def __init__(self, n_fft: int = 400, hop: int = 100):
        super().__init__(n_fft, hop)
        self.net = FRCRN_SE_16K(SimpleNamespace(win_len=640, win_inc=320, fft_len=640, win_type="hanning")).model

    def _norm(self, noisy: torch.Tensor) -> torch.Tensor:
        """학습 판별기(train.MetricGAN) 입력용 에너지 정규화 계수 [B] (모델 자체는 정규화 없이 원래 크기로 동작)."""
        return torch.sqrt(noisy.shape[-1] / noisy.float().pow(2).sum(-1).clamp_min(1e-8))

    @staticmethod
    def _pad_len(t: int) -> int:
        """원본 decode_one_audio_frcrn_se_16k의 0 패딩 길이 (1초 창, 0.75초 보폭 규칙). 출력이 패딩 길이에 민감해 학습도 같게."""
        window, stride = SR, int(SR * 0.75)
        if t < window:
            return window - t
        if t < window + stride:
            return window + stride - t
        if (t - window) % stride != 0:
            return t - (t - window) // stride * stride
        return 0

    def _wave(self, x: torch.Tensor) -> torch.Tensor:
        """[B, T] → [B, T] 복원 파형 (원본과 같은 0 패딩 후 자름)."""
        t = x.shape[-1]
        return self.net.inference_batch(F.pad(x.float(), (0, self._pad_len(t))))[..., :t]

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=noisy.device.type, enabled=False):
            return self.stft(self._wave(noisy))

    @torch.no_grad()
    def enhance(self, noisy: torch.Tensor) -> torch.Tensor:  # [B, T] → [B, T], 파일 하나씩 (원본 decode와 같음)
        return torch.cat([self._wave(x[None]) for x in noisy])
