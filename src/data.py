"""데이터 로딩 (노트북과 같은 .npy 캐시) + 동적 잡음 재합성 증강.

이 데이터셋은 noisy = clean + noise 가 표본 단위로 정확히 성립합니다
(samples.csv의 target_snr_db와 실측 SNR이 일치). 따라서 noise = noisy - clean 으로
잡음만 분리해 다른 clean 음성과 임의 SNR로 다시 섞을 수 있습니다.
"""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from .audio import SAMPLE_RATE, read_wav


class PairedSpeech:
    """한 분할의 manifest와 [N, 2(noisy/clean), T] float32 파형 배열."""

    def __init__(self, root: str | Path, split: str, cache_dir: str | Path | None = None,
                 rebuild: bool = False):
        root = Path(root)
        manifest_bytes = (root / split / "samples.csv").read_bytes()
        self.manifest = pd.read_csv(BytesIO(manifest_bytes), encoding="utf-8-sig")
        self.split = split
        lengths = self.manifest["num_samples"]
        sample_count = int(lengths.iloc[0])
        if not lengths.eq(sample_count).all():
            raise ValueError(f"{split}: 모든 파일의 표본 수가 같아야 합니다.")

        cache_dir = Path(cache_dir) if cache_dir else root / ".waveform_cache"
        key = sha256(manifest_bytes).hexdigest()[:20]
        # 노트북과 같은 캐시 이름을 사용하므로 노트북에서 만든 캐시를 그대로 재사용합니다.
        cache_path = cache_dir / f"{split}_v1_{SAMPLE_RATE}_{key}.npy"
        self.waveforms = self._load(root, cache_path, sample_count, rebuild)

    def _load(self, root: Path, cache_path: Path, sample_count: int, rebuild: bool) -> np.ndarray:
        shape = (len(self.manifest), 2, sample_count)
        if cache_path.is_file() and not rebuild:
            waveforms = np.load(cache_path, allow_pickle=False)
            if waveforms.shape == shape and waveforms.dtype == np.float32:
                return waveforms
        waveforms = np.empty(shape, dtype=np.float32)
        for i, row in enumerate(tqdm(self.manifest.itertuples(index=False), total=len(self.manifest),
                                     desc=f"{self.split}: WAV 읽기")):
            waveforms[i, 0] = read_wav(root / row.noisy_path)
            waveforms[i, 1] = read_wav(root / row.clean_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache_path.parent) as tmp:
            tmp_path = Path(tmp) / cache_path.name
            np.save(tmp_path, waveforms, allow_pickle=False)
            tmp_path.replace(cache_path)
        return waveforms

    def __len__(self) -> int:
        return len(self.manifest)


def concat_splits(parts: list[PairedSpeech]) -> tuple[pd.DataFrame, np.ndarray]:
    manifest = pd.concat([p.manifest for p in parts], ignore_index=True)
    waveforms = np.concatenate([p.waveforms for p in parts], axis=0)
    return manifest, waveforms


class TrainDataset(Dataset):
    """학습용 Dataset.

    mix_prob 확률로 다른 파일의 잡음을 가져와 snr_range의 임의 SNR로 섞고(동적 잡음 재합성),
    그렇지 않으면 원래 noisy를 사용합니다. 이후 임의 구간 자르기와 레벨 변화를 적용합니다.
    """

    def __init__(self, waveforms: np.ndarray, segment_seconds: float | None = None,
                 mix_prob: float = 0.5, snr_range: tuple[float, float] = (-5.0, 20.0),
                 gain_db_range: tuple[float, float] = (-6.0, 6.0), noise_roll: bool = True,
                 epoch_multiplier: int = 1):
        self.waveforms = torch.from_numpy(waveforms)
        total = self.waveforms.shape[-1]
        self.segment = total if not segment_seconds else min(total, int(segment_seconds * SAMPLE_RATE))
        self.mix_prob = mix_prob
        self.snr_range = snr_range
        self.gain_db_range = gain_db_range
        self.noise_roll = noise_roll
        self.epoch_multiplier = max(1, int(epoch_multiplier))

    def __len__(self) -> int:
        return len(self.waveforms) * self.epoch_multiplier

    @staticmethod
    def _uniform(low: float, high: float) -> float:
        return low + (high - low) * torch.rand(()).item()

    def __getitem__(self, index: int):
        index %= len(self.waveforms)
        noisy, clean = self.waveforms[index].clone()

        if torch.rand(()).item() < self.mix_prob:
            j = int(torch.randint(len(self.waveforms), ()))
            noise = self.waveforms[j, 0] - self.waveforms[j, 1]
            if self.noise_roll:
                noise = torch.roll(noise, int(torch.randint(noise.numel(), ())))
            snr = self._uniform(*self.snr_range)
            clean_power = clean.pow(2).mean()
            noise_power = noise.pow(2).mean()
            if clean_power > 1e-10 and noise_power > 1e-10:
                scale = torch.sqrt(clean_power / (noise_power * 10 ** (snr / 10)))
                noisy = clean + scale * noise

        if self.segment < clean.numel():
            start = int(torch.randint(clean.numel() - self.segment + 1, ()))
            noisy = noisy[start:start + self.segment]
            clean = clean[start:start + self.segment]

        if self.gain_db_range is not None:
            gain = 10 ** (self._uniform(*self.gain_db_range) / 20)
            noisy, clean = noisy * gain, clean * gain
        peak = noisy.abs().max()
        if peak > 0.99:
            noisy, clean = noisy * (0.99 / peak), clean * (0.99 / peak)
        return noisy, clean


class EvalDataset(Dataset):
    def __init__(self, waveforms: np.ndarray):
        self.waveforms = torch.from_numpy(waveforms)

    def __len__(self) -> int:
        return len(self.waveforms)

    def __getitem__(self, index: int):
        noisy, clean = self.waveforms[index]
        return noisy, clean
