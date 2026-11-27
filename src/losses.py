"""학습 손실. config의 loss 항목에서 {이름: 가중치}로 조합합니다.

- log_mag_l1 : 로그 크기 L1 (예제 노트북의 손실)
- mag        : 압축 크기 |S|^c 의 MSE
- complex    : 압축 복소 스펙트럼 |S|^c·e^{j∠S} 의 MSE (위상까지 학습)
- time_l1    : 파형 L1
- mrstft     : 다중 해상도 STFT 손실 (spectral convergence + log 크기 L1)
- sisdr      : 음의 SI-SDR (dB, 작을수록 좋음 → 손실 스케일이 크므로 작은 가중치 권장)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

EPS = 1e-8


def _compress(spec: torch.Tensor, power: float) -> torch.Tensor:
    mag = spec.abs().clamp_min(EPS)
    return spec * (mag.pow(power) / mag)


def _stft_mag(wave: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
    window = torch.hann_window(n_fft, device=wave.device)
    spec = torch.stft(wave, n_fft=n_fft, hop_length=hop, window=window, return_complex=True)
    return spec.abs().clamp_min(EPS)


def si_sdr(estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    scale = (estimate * target).sum(-1, keepdim=True) / (target.pow(2).sum(-1, keepdim=True) + EPS)
    projection = scale * target
    noise = estimate - projection
    return 10 * torch.log10(projection.pow(2).sum(-1) / (noise.pow(2).sum(-1) + EPS) + EPS)


class EnhancementLoss(nn.Module):
    def __init__(self, weights: dict[str, float], compress: float = 0.3,
                 mrstft_resolutions=((512, 128), (1024, 256), (256, 64))):
        super().__init__()
        unknown = set(weights) - {"log_mag_l1", "mag", "complex", "time_l1", "mrstft", "sisdr"}
        if unknown:
            raise KeyError(f"알 수 없는 손실 항목: {sorted(unknown)}")
        self.weights = {k: float(v) for k, v in weights.items() if v}
        self.compress = compress
        self.resolutions = [tuple(r) for r in mrstft_resolutions]

    def forward(self, est_spec: torch.Tensor, clean_spec: torch.Tensor,
                est_wave: torch.Tensor, clean_wave: torch.Tensor):
        terms: dict[str, torch.Tensor] = {}
        w = self.weights
        if "log_mag_l1" in w:
            terms["log_mag_l1"] = F.l1_loss(torch.log1p(est_spec.abs()), torch.log1p(clean_spec.abs()))
        if "mag" in w:
            terms["mag"] = F.mse_loss(est_spec.abs().clamp_min(EPS).pow(self.compress),
                                      clean_spec.abs().clamp_min(EPS).pow(self.compress))
        if "complex" in w:
            e, c = _compress(est_spec, self.compress), _compress(clean_spec, self.compress)
            terms["complex"] = F.mse_loss(torch.view_as_real(e), torch.view_as_real(c))
        if "time_l1" in w:
            terms["time_l1"] = F.l1_loss(est_wave, clean_wave)
        if "mrstft" in w:
            total = est_wave.new_zeros(())
            for n_fft, hop in self.resolutions:
                e, c = _stft_mag(est_wave, n_fft, hop), _stft_mag(clean_wave, n_fft, hop)
                sc = torch.linalg.norm(c - e, dim=(-2, -1)) / torch.linalg.norm(c, dim=(-2, -1)).clamp_min(EPS)
                total = total + sc.mean() + F.l1_loss(torch.log(e), torch.log(c))
            terms["mrstft"] = total / len(self.resolutions)
        if "sisdr" in w:
            terms["sisdr"] = -si_sdr(est_wave, clean_wave).mean()

        loss = sum(w[k] * v for k, v in terms.items())
        return loss, {k: float(v.detach()) for k, v in terms.items()}
