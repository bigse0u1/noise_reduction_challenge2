"""WAV 입출력과 평가 지표 (PESQ-WB, SNR)."""
from __future__ import annotations

import numpy as np
import soundfile as sf
from pesq import PesqError, pesq, pesq_batch

SAMPLE_RATE = 16_000


def read_wav(path) -> np.ndarray:
    samples, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if rate != SAMPLE_RATE:
        raise ValueError(f"16 kHz WAV가 필요합니다 ({rate} Hz): {path}")
    if samples.ndim != 1:
        raise ValueError(f"모노 WAV가 필요합니다 (채널 {samples.shape[1]}개): {path}")
    return samples


def write_wav(path, samples: np.ndarray, subtype: str = "PCM_16") -> None:
    samples = np.nan_to_num(np.asarray(samples, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    sf.write(str(path), np.clip(samples, -1.0, 1.0), SAMPLE_RATE, subtype=subtype)


def pesq_wb(clean: np.ndarray, estimate: np.ndarray) -> float:
    return float(pesq(SAMPLE_RATE, clean, estimate, mode="wb"))


def pesq_wb_batch(clean: np.ndarray, estimate: np.ndarray, workers: int = 8) -> np.ndarray:
    """[N, T] 배열 쌍의 PESQ-WB를 여러 프로세스로 계산합니다. 실패한 파일은 NaN."""
    scores = pesq_batch(SAMPLE_RATE, np.asarray(clean, np.float32), np.asarray(estimate, np.float32),
                        mode="wb", n_processor=workers, on_error=PesqError.RETURN_VALUES)
    scores = np.asarray(scores, dtype=np.float64)
    scores[scores < 0] = np.nan  # PesqError 코드는 음수로 반환됨
    return scores


def snr_db(clean: np.ndarray, estimate: np.ndarray) -> float:
    clean = clean.astype(np.float64)
    error = np.sum((clean - estimate) ** 2)
    return float("inf") if error == 0 else float(10 * np.log10(np.sum(clean ** 2) / error))
