"""출력 대역 가중 후처리 (전통 신호 처리, 학습 없음).

대역 [low, high] Hz 안은 0 dB, 바깥은 대역 경계로부터의 옥타브 거리 d에 따라
-atten·(1 - e^(-slope·d)) dB로 감쇠하는 영위상(FFT) 필터입니다.
제출 설정(400–800 Hz, 20 dB, slope 2)은 Val과 학습에 쓰지 않은 잡음(DEMAND, MUSAN sound-bible)에서
고른 값입니다. 감쇠를 26 dB 이상으로 키우면 점수가 급격히 떨어져, 최고점(22–24 dB)보다 약간 낮은 20 dB를 씁니다.
"""
from __future__ import annotations

import numpy as np

from .audio import SAMPLE_RATE

DEFAULT_BAND = (400.0, 800.0, 20.0)  # (low Hz, high Hz, 감쇠 dB)


def band_weight(y: np.ndarray, low: float, high: float, atten_db: float, slope: float = 2.0,
                sr: int = SAMPLE_RATE) -> np.ndarray:
    pad = min(2048, y.size - 1)
    padded = np.pad(y, pad, mode="reflect") if pad > 0 else y
    n = int(2 ** np.ceil(np.log2(padded.size)))
    log_f = np.log2(np.maximum(np.fft.rfftfreq(n, 1 / sr), 1.0))
    octaves = np.maximum(np.log2(low) - log_f, 0.0) + np.maximum(log_f - np.log2(high), 0.0)
    gain = 10 ** (-atten_db * (1 - np.exp(-slope * octaves)) / 20)
    return np.fft.irfft(np.fft.rfft(padded, n) * gain, n)[pad:pad + y.size].astype(np.float32)
