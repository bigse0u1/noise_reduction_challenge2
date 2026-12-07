"""출력 대역 가중 후처리 (전통 신호 처리, 학습 없음).

대역 [low, high] Hz 안은 0 dB, 바깥은 대역 경계로부터의 옥타브 거리 d에 따라
-atten·(1 - e^(-slope·d)) dB로 감쇠하는 영위상(FFT) 필터입니다.
제출 설정(400–800 Hz, 23 dB, slope 2)은 Val과 학습에 쓰지 않은 잡음(DEMAND, MUSAN sound-bible 등)에서
고른 값입니다. 입력 변형 평균을 켠 출력에서 7개 평가 세트 모두 23–24 dB가 최고였고, 26 dB부터는 떨어지기 시작해
(30 dB에서 크게 하락) 최고점 중 낮은 쪽인 23 dB를 씁니다.
"""
from __future__ import annotations

import numpy as np

from .audio import SAMPLE_RATE

DEFAULT_BAND = (400.0, 800.0, 23.0)  # (low Hz, high Hz, 감쇠 dB)


def band_weight(y: np.ndarray, low: float, high: float, atten_db: float, slope: float = 2.0,
                sr: int = SAMPLE_RATE) -> np.ndarray:
    pad = min(2048, y.size - 1)
    padded = np.pad(y, pad, mode="reflect") if pad > 0 else y
    n = int(2 ** np.ceil(np.log2(padded.size)))
    log_f = np.log2(np.maximum(np.fft.rfftfreq(n, 1 / sr), 1.0))
    octaves = np.maximum(np.log2(low) - log_f, 0.0) + np.maximum(log_f - np.log2(high), 0.0)
    gain = 10 ** (-atten_db * (1 - np.exp(-slope * octaves)) / 20)
    return np.fft.irfft(np.fft.rfft(padded, n) * gain, n)[pad:pad + y.size].astype(np.float32)


def band_weight_torch(y, low: float, high: float, atten_db: float, slope: float = 2.0, sr: int = SAMPLE_RATE):
    """band_weight의 미분 가능한 torch 버전 ([B, T] → [B, T]). 학습 중 후처리를 거친 출력에 손실을 줄 때 사용."""
    import torch
    import torch.nn.functional as F

    pad = min(2048, y.shape[-1] - 1)
    padded = F.pad(y[:, None], (pad, pad), mode="reflect")[:, 0]
    n = int(2 ** np.ceil(np.log2(padded.shape[-1])))
    log_f = np.log2(np.maximum(np.fft.rfftfreq(n, 1 / sr), 1.0))
    octaves = np.maximum(np.log2(low) - log_f, 0.0) + np.maximum(log_f - np.log2(high), 0.0)
    gain = torch.from_numpy(10 ** (-atten_db * (1 - np.exp(-slope * octaves)) / 20)).to(y.device, torch.float32)
    out = torch.fft.irfft(torch.fft.rfft(padded.float(), n) * gain, n)
    return out[:, pad:pad + y.shape[-1]]
