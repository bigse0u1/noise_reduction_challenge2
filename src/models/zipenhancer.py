"""ZipEnhancer (Alibaba, ICASSP 2025, Apache-2.0) 래퍼 — 제로샷 추론 + 미세조정.

코드: github.com/modelscope/modelscope 커밋 e71057c 의 modelscope/models/audio/ans/zipenhancer.py,
      zipenhancer_layers/ → src/models/zipenhancer_se/ (ModelScope 등록용 클래스·import만 제거, 나머지 그대로)
가중치: ModelScope iic/speech_zipenhancer_ans_multiloss_16k_base 의 pytorch_model.bin (DNS Challenge 학습),
      sha256 b18896915e27a821585584221d0c0820f35e12145315ae3f1e73ccd5a68d195f
  → python scripts/make_pretrained_ckpt.py zipenhancer weights/pretrained/zipenhancer_16k/pytorch_model.bin weights/zipenhancer_zeroshot.pt
원본 추론(ZipenhancerDecorator.forward)과 같게: 입력 에너지 1로 정규화 → STFT 400/100, 크기 0.3 압축
→ 모델이 압축 크기·위상을 직접 추정 → 압축 해제 후 iSTFT → 정규화 되돌림.
"""
from __future__ import annotations

import torch

from .base import STFTModel
from .zipenhancer_se.zipenhancer import AttrDict, ZipEnhancer

FORMER_CONF = dict(  # ModelScope configuration.json 의 former_conf
    num_encoder_layers=[1, 1, 1, 1], downsampling_factor=[1, 2, 2, 1], f_downsampling_factor=[1, 2, 2, 1],
    encoder_dim=[64, 64, 64, 64], pos_dim=24, num_heads=4, query_head_dim=12, pos_head_dim=4, value_head_dim=8,
    feedforward_dim=[256, 256, 256, 256], cnn_module_kernel=15, causal=False, encoder_unmasked_dim=64,
    warmup_batches=4000.0)


class ZipEnhancerSE(STFTModel):
    def __init__(self, n_fft: int = 400, hop: int = 100, compress: float = 0.3):
        super().__init__(n_fft, hop)
        self.compress = compress
        self.net = ZipEnhancer(AttrDict(num_tsconformers=4, dense_channel=64, former_conf=FORMER_CONF,
                                        batch_first=True, model_num_spks=1))

    def estimate(self, spec: torch.Tensor) -> torch.Tensor:  # [B, F, T] complex
        re, im = spec.real.float(), spec.imag.float()
        mag = torch.sqrt(re ** 2 + im ** 2 + 1e-9).pow(self.compress)  # 원본 mag_pha_stft와 같은 계산
        pha = torch.atan2(im, re + 1e-5)
        amp_g, pha_g = self.net(mag, pha)[:2]
        # 하한 1e-5: 위상 손실의 angle() 기울기가 크기 0에서 NaN이 되는 것을 방지
        est_mag = amp_g.float().clamp_min(0).pow(1.0 / self.compress).clamp_min(1e-5)
        return torch.polar(est_mag, pha_g.float())

    def _norm(self, noisy: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(noisy.shape[-1] / noisy.float().pow(2).sum(-1).clamp_min(1e-8))

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        nf = self._norm(noisy)
        with torch.autocast(device_type=noisy.device.type, enabled=False):
            return self.estimate(self.stft(noisy * nf[:, None])) / nf[:, None, None]
