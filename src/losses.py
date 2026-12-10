"""학습 손실. config의 loss 항목에서 {이름: 가중치}로 조합합니다.

- log_mag_l1 : 로그 크기 L1 (예제 노트북의 손실)
- mag        : 압축 크기 |S|^c 의 MSE
- complex    : 압축 복소 스펙트럼 |S|^c·e^{j∠S} 의 MSE (위상까지 학습)
- time_l1    : 파형 L1
- mrstft     : 다중 해상도 STFT 손실 (spectral convergence + log 크기 L1)
- sisdr      : 음의 SI-SDR (dB, 작을수록 좋음 → 손실 스케일이 크므로 작은 가중치 권장)
- eq_band    : 출력 후처리 필터의 이득으로 주파수를 가중한 압축 크기·복소 오차 (필터가 남기는 350–900 Hz에 학습을 집중, E43)
- phase      : anti-wrapping 위상 손실 = 순시 위상 + 군지연(주파수 차분) + 순시 주파수(시간 차분) (MP-SENet)
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .postfilter import EQ_GAINS_DB, EQ_KNOTS_HZ

EPS = 1e-8


def _compress(spec: torch.Tensor, power: float) -> torch.Tensor:
    mag = spec.abs().clamp_min(EPS)
    return spec * (mag.pow(power) / mag)


def _stft_mag(wave: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
    window = torch.hann_window(n_fft, device=wave.device)
    spec = torch.stft(wave, n_fft=n_fft, hop_length=hop, window=window, return_complex=True)
    return spec.abs().clamp_min(EPS)


def _anti_wrap(x: torch.Tensor) -> torch.Tensor:
    return torch.abs(x - 2 * math.pi * torch.round(x / (2 * math.pi)))


def phase_loss(est_spec: torch.Tensor, clean_spec: torch.Tensor) -> torch.Tensor:
    """[B, F, T] 복소 스펙트럼의 위상 차이. 2π 주기를 고려합니다."""
    e, c = torch.angle(est_spec), torch.angle(clean_spec)
    ip = _anti_wrap(c - e).mean()
    gd = _anti_wrap(torch.diff(c, dim=1) - torch.diff(e, dim=1)).mean()
    iaf = _anti_wrap(torch.diff(c, dim=2) - torch.diff(e, dim=2)).mean()
    return ip + gd + iaf


def si_sdr(estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    scale = (estimate * target).sum(-1, keepdim=True) / (target.pow(2).sum(-1, keepdim=True) + EPS)
    projection = scale * target
    noise = estimate - projection
    return 10 * torch.log10(projection.pow(2).sum(-1) / (noise.pow(2).sum(-1) + EPS) + EPS)


def eq_band_loss(est: torch.Tensor, clean: torch.Tensor, power: float = 0.3, sr: int = 16000) -> torch.Tensor:
    """후처리 이득 g(f)로 가중한 압축 스펙트럼 오차. 두 파형은 clean의 에너지로 정규화하고, 가중치는 평균 1."""
    est, clean = est.float(), clean.float()
    nf = torch.sqrt(clean.shape[-1] / clean.pow(2).sum(-1, keepdim=True).clamp_min(1e-8))
    total = est.new_zeros(())
    for n_fft, hop in ((512, 128), (256, 64)):
        win = torch.hann_window(n_fft, device=est.device)
        f = np.maximum(np.fft.rfftfreq(n_fft, 1 / sr), 1.0)
        g = 10 ** (np.interp(np.log2(f), np.log2(EQ_KNOTS_HZ), EQ_GAINS_DB) / 20)
        w = torch.tensor(g / g.mean(), dtype=torch.float32, device=est.device)[None, :, None]
        E, C = (torch.stft(x * nf, n_fft, hop, window=win, return_complex=True) for x in (est, clean))
        # 크기 0에서 기울기가 발산하지 않도록 하한을 더함
        em, cm = (torch.sqrt(X.real ** 2 + X.imag ** 2 + 1e-5) for X in (E, C))
        ec, cc = em.pow(power), cm.pow(power)
        cplx = (E / em * ec - C / cm * cc).abs().pow(2)
        total = total + (w * (ec - cc) ** 2).mean() + 0.1 * (w * cplx).mean()
    return total / 2


class EnhancementLoss(nn.Module):
    def __init__(self, weights: dict[str, float], compress: float = 0.3,
                 mrstft_resolutions=((512, 128), (1024, 256), (256, 64))):
        super().__init__()
        unknown = set(weights) - {"log_mag_l1", "mag", "complex", "time_l1", "mrstft", "sisdr", "phase", "consistency", "eq_band"}
        if unknown:
            raise KeyError(f"알 수 없는 손실 항목: {sorted(unknown)}")
        self.weights = {k: float(v) for k, v in weights.items() if v}
        self.compress = compress
        self.resolutions = [tuple(r) for r in mrstft_resolutions]

    def forward(self, est_spec: torch.Tensor, clean_spec: torch.Tensor,
                est_wave: torch.Tensor, clean_wave: torch.Tensor, est_spec_hat: torch.Tensor | None = None):
        """est_spec_hat: 복원 파형을 다시 STFT한 스펙트럼 (consistency 손실용, 없으면 그 항은 건너뜀)."""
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
        if "phase" in w:
            terms["phase"] = phase_loss(est_spec, clean_spec)
        if "consistency" in w and est_spec_hat is not None:
            # STFT 일관성 (MP-SENet 공식 학습의 loss_stft): 추정 스펙트럼과 그 iSTFT→STFT 결과의 압축 복소 MSE
            e, r = _compress(est_spec, self.compress), _compress(est_spec_hat, self.compress)
            terms["consistency"] = F.mse_loss(torch.view_as_real(e), torch.view_as_real(r))
        if "eq_band" in w:
            with torch.autocast(device_type=est_wave.device.type, enabled=False):
                terms["eq_band"] = eq_band_loss(est_wave, clean_wave, self.compress)
        if "sisdr" in w:
            terms["sisdr"] = -si_sdr(est_wave, clean_wave).mean()

        loss = sum(w[k] * v for k, v in terms.items())
        return loss, {k: float(v.detach()) for k, v in terms.items()}
