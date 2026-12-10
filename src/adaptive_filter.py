"""시간별 적응형 후처리 필터 (E46).

공통 곡선(src/postfilter.eq_weight)을 거친 출력에, 작은 모델(Conv1d + 양방향 GRU)이 정한 이득(dB)을 더합니다.
이득은 약 125 ms 간격 × 주파수 마디점 5개(320–900 Hz)이고, 사이는 선형 보간합니다.
학습: scripts/train_adaptive_filter.py (train만 사용, 실제 PESQ-WB를 보상으로 하는 정책 기울기)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

N_FFT, HOP = 512, 128
SEGMENT = 48000                # 학습에 쓴 길이(3초)
STEPS_PER_SEGMENT = 24         # 3초당 이득 시점 수
FREQ_KNOTS = np.log2([320, 450, 560, 710, 900])
MAX_STEP_DB = 3.0              # 모델 출력 1당 dB
_FREQ = np.fft.rfftfreq(N_FFT, 1 / 16000)
_LOGF = np.log2(np.maximum(_FREQ, 1))
_WIN = np.hanning(N_FFT + 1)[:N_FFT]
_KN = np.r_[FREQ_KNOTS[0] - 0.6, FREQ_KNOTS, FREQ_KNOTS[-1] + 0.6]   # 양 끝 바깥에서 0 dB
_FREQ_W = np.stack([np.interp(_LOGF, _KN, np.eye(len(_KN))[i + 1]) for i in range(len(FREQ_KNOTS))])
_EDGES = np.r_[0, np.geomspace(100, 8000, 24)]
_BANDS = [(_FREQ >= lo) & (_FREQ <= hi) for lo, hi in zip(_EDGES[:-1], _EDGES[1:])]
N_FEAT = 2 * len(_BANDS)


def num_frames(n: int) -> int:
    return n // HOP + 1


def num_steps(n: int) -> int:
    return max(2, round(STEPS_PER_SEGMENT * n / SEGMENT))


def _stft(y):
    y = np.pad(y, N_FFT // 2, mode="reflect")
    i = np.arange((len(y) - N_FFT) // HOP + 1)[:, None] * HOP + np.arange(N_FFT)
    return np.fft.rfft(y[i] * _WIN, axis=1)


def _istft(spec, n):
    x, T = np.fft.irfft(spec, N_FFT, axis=1) * _WIN, len(spec)
    out = np.zeros(max(N_FFT + HOP * (T - 1), n + N_FFT)); w = np.zeros_like(out)
    for t in range(T):
        out[t * HOP:t * HOP + N_FFT] += x[t]
        w[t * HOP:t * HOP + N_FFT] += _WIN ** 2
    return (out / np.maximum(w, 1e-3))[N_FFT // 2:N_FFT // 2 + n]


def features(est, noisy):
    """후처리 전 복원 파형·입력 파형 → [48, 프레임] 로그 대역 세기 (복원 파형의 세기로 정규화)."""
    rms, out = np.sqrt(np.mean(est ** 2)) + 1e-8, []
    for s in (est, noisy):
        p = np.abs(_stft(s / rms)) ** 2
        out += [np.log10(p[:, b].mean(1) + 1e-5) if b.any() else np.zeros(len(p)) for b in _BANDS]
    return np.stack(out).astype(np.float32) / 2


def apply_gains(y, gains):
    """y: 공통 곡선을 거친 파형, gains: [시점, 5] dB."""
    spec = _stft(y)
    x = np.linspace(0, len(gains) - 1, len(spec))
    g = np.stack([np.interp(x, np.arange(len(gains)), c) for c in gains.T], 1) @ _FREQ_W
    z = _istft(spec * 10 ** (g / 20), len(y))
    return (z / max(1.0, np.abs(z).max())).astype(np.float32)


class GainNet(nn.Module):
    def __init__(self, ch: int = 48, hidden: int = 32):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(N_FEAT, ch, 5, padding=2), nn.ReLU(),
                               nn.Conv1d(ch, ch, 5, padding=2, stride=2), nn.ReLU(), nn.Dropout(0.2))
        self.g = nn.GRU(ch, hidden, batch_first=True, bidirectional=True)
        self.t = nn.Linear(2 * hidden, len(FREQ_KNOTS))
        nn.init.zeros_(self.t.weight); nn.init.zeros_(self.t.bias)   # 시작은 0 dB (공통 곡선과 같음)

    def forward(self, x, steps: int = STEPS_PER_SEGMENT):  # [B, 48, 프레임] → [B, 시점, 5] dB
        h = self.g(self.f(x).transpose(1, 2))[0]
        h = nn.functional.adaptive_avg_pool1d(h.transpose(1, 2), steps).transpose(1, 2)
        return MAX_STEP_DB * self.t(h)


class AdaptiveFilter:
    def __init__(self, path: str | Path):
        self.net = GainNet()
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["net"])
        self.net.eval()

    def __call__(self, est, noisy, filtered):
        if len(est) < 4 * N_FFT:     # 너무 짧은 파일은 공통 곡선만
            return filtered
        with torch.no_grad():
            g = self.net(torch.from_numpy(features(est, noisy))[None], num_steps(len(est)))[0].numpy()
        return apply_gains(filtered, g)
