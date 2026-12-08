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

# 3회차 제출 기본: 마디점 이득 곡선 (E36). 위 대역 가중 곡선에서 출발해, 마디점마다 이득을 ±4/2/1 dB씩 바꿔 보며
# 맞춤 세트(train 일부 328개 + MUSAN free-sound 학습 제외분 + 영어·한국어 babble, 앙상블 후처리 전 출력)의
# 평균 PESQ-WB가 오르는 쪽으로 고른 값 (좌표 탐색, 1단계 마디점 10개 → 2단계 560·1000 Hz 추가).
# Validation·DEMAND·MUSAN sound-bible은 확인에만 사용 (입력 변형 평균 없이 val 3.707 → 3.774, DEMAND 3.912 → 3.970).
# 마디점 사이는 로그 주파수에서 선형 보간, 양 끝 바깥은 끝 값 유지. 최대 이득 0 dB (증폭 없음 → 잘림 없음).
# 1단계 곡선(마디점 10개): (62.5, 125, 250, 400, 800, 1250, 2000, 3150, 5000, 8000) Hz,
#   (-22.9, -26.2, -23.1, -4.0, 0.0, -28.7, -25.4, -26.6, -24.9, -25.0) dB  (val 3.721, DEMAND 3.929)
EQ_KNOTS_HZ = (62.5, 125.0, 250.0, 400.0, 560.0, 800.0, 1000.0, 1250.0, 2000.0, 3150.0, 5000.0, 8000.0)
EQ_GAINS_DB = (-26.9, -28.2, -28.1, -15.0, 0.0, -10.0, -30.3, -28.7, -29.4, -28.6, -26.9, -28.0)


def band_weight(y: np.ndarray, low: float, high: float, atten_db: float, slope: float = 2.0,
                sr: int = SAMPLE_RATE) -> np.ndarray:
    pad = min(2048, y.size - 1)
    padded = np.pad(y, pad, mode="reflect") if pad > 0 else y
    n = int(2 ** np.ceil(np.log2(padded.size)))
    log_f = np.log2(np.maximum(np.fft.rfftfreq(n, 1 / sr), 1.0))
    octaves = np.maximum(np.log2(low) - log_f, 0.0) + np.maximum(log_f - np.log2(high), 0.0)
    gain = 10 ** (-atten_db * (1 - np.exp(-slope * octaves)) / 20)
    return np.fft.irfft(np.fft.rfft(padded, n) * gain, n)[pad:pad + y.size].astype(np.float32)


def eq_weight(y: np.ndarray, knots_hz=EQ_KNOTS_HZ, gains_db=EQ_GAINS_DB, sr: int = SAMPLE_RATE) -> np.ndarray:
    """마디점 이득 곡선 영위상 FFT 필터 (band_weight와 같은 반사 패딩)."""
    pad = min(2048, y.size - 1)
    padded = np.pad(y, pad, mode="reflect") if pad > 0 else y
    n = int(2 ** np.ceil(np.log2(padded.size)))
    log_f = np.log2(np.maximum(np.fft.rfftfreq(n, 1 / sr), 1.0))
    gain = 10 ** (np.interp(log_f, np.log2(knots_hz), gains_db) / 20)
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
