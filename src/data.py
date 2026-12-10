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


def load_noise_dirs(dirs: list[str | Path], min_seconds: float = 1.0) -> list[torch.Tensor]:
    """외부 잡음 폴더의 WAV를 모두 16 kHz 모노 float32로 읽어 메모리에 올립니다 (하위 폴더 포함)."""
    import soundfile as sf
    from scipy.signal import resample_poly

    clips = []
    for d in dirs:
        for path in sorted(Path(d).rglob("*.wav")):
            samples, rate = sf.read(str(path), dtype="float32", always_2d=True)
            samples = samples.mean(axis=1)
            if rate != SAMPLE_RATE:
                g = np.gcd(rate, SAMPLE_RATE)
                samples = resample_poly(samples, SAMPLE_RATE // g, rate // g).astype(np.float32)
            if len(samples) >= min_seconds * SAMPLE_RATE and np.mean(samples ** 2) > 1e-10:
                clips.append(torch.from_numpy(samples))
    if not clips:
        raise FileNotFoundError(f"외부 잡음 WAV를 찾지 못했습니다: {dirs}")
    return clips


class TrainDataset(Dataset):
    """학습용 Dataset.

    mix_prob 확률로 잡음을 새로 골라 snr_range의 임의 SNR로 섞고(동적 잡음 재합성),
    그렇지 않으면 원래 noisy를 사용합니다. 이후 임의 구간 자르기와 레벨 변화를 적용합니다.

    재합성할 때 잡음 출처 (히든 테스트의 '처음 보는 잡음' 대비, 기본값은 모두 0/없음):
    - synth_prob     : 합성 유색 잡음 (스펙트럼 기울기 white~brown + 무작위 대역 모양 + 느린 진폭 변조)
    - extra_prob     : noise_dirs 의 외부 잡음 WAV (출처를 docs/experiments.md 에 기록할 것)
    - 나머지         : train 의 다른 파일에서 분리한 잡음 (noise = noisy − clean)
    - second_noise_prob : 위에서 고른 잡음에 train 잡음 하나를 더 섞음 (상대 레벨 −10~+10 dB)
    """

    def __init__(self, waveforms: np.ndarray, segment_seconds: float | None = None,
                 mix_prob: float = 0.5, snr_range: tuple[float, float] = (-5.0, 20.0),
                 gain_db_range: tuple[float, float] = (-6.0, 6.0), noise_roll: bool = True,
                 epoch_multiplier: int = 1, synth_prob: float = 0.0, extra_prob: float = 0.0,
                 noise_dirs: list[str] | None = None, second_noise_prob: float = 0.0,
                 clean_npy: str | None = None, clean_prob: float = 0.0):
        self.waveforms = torch.from_numpy(waveforms)
        total = self.waveforms.shape[-1]
        self.segment = total if not segment_seconds else min(total, int(segment_seconds * SAMPLE_RATE))
        self.mix_prob = mix_prob
        self.snr_range = snr_range
        self.gain_db_range = gain_db_range
        self.noise_roll = noise_roll
        self.epoch_multiplier = max(1, int(epoch_multiplier))
        self.synth_prob = synth_prob
        self.extra_prob = extra_prob
        self.second_noise_prob = second_noise_prob
        # clean_prob 확률로 외부 깨끗한 음성(clean_npy, [N, T])을 쓰고 반드시 새 잡음을 섞음
        self.clean_prob = clean_prob
        self.extra_clean = torch.from_numpy(np.load(clean_npy)) if (clean_npy and clean_prob > 0) else None
        self.extra_noises = load_noise_dirs(noise_dirs) if (noise_dirs and extra_prob > 0) else []
        if extra_prob > 0 and not self.extra_noises:
            raise ValueError("extra_prob > 0 이면 augment.noise_dirs 가 필요합니다.")

    def __len__(self) -> int:
        return len(self.waveforms) * self.epoch_multiplier

    @staticmethod
    def _uniform(low: float, high: float) -> float:
        return low + (high - low) * torch.rand(()).item()

    def _train_noise(self) -> torch.Tensor:
        j = int(torch.randint(len(self.waveforms), ()))
        noise = self.waveforms[j, 0] - self.waveforms[j, 1]
        if self.noise_roll:
            noise = torch.roll(noise, int(torch.randint(noise.numel(), ())))
        return noise

    def _synthetic_noise(self, n: int) -> torch.Tensor:
        """유색 잡음: 1/f^β (β∈[0,2]) 기울기 × 8개 대역 무작위 이득(±12 dB) × 느린 진폭 변조(50%)."""
        spec = torch.fft.rfft(torch.randn(n))
        freqs = torch.linspace(0, 1, spec.numel())
        beta = self._uniform(0.0, 2.0)
        shape = freqs.clamp_min(1.0 / spec.numel()).pow(-beta / 2)
        band_db = (torch.rand(8) * 24 - 12)
        env = torch.nn.functional.interpolate(band_db.view(1, 1, -1), size=spec.numel(), mode="linear",
                                              align_corners=True).view(-1)
        noise = torch.fft.irfft(spec * shape * 10 ** (env / 20), n=n)
        if torch.rand(()).item() < 0.5:
            rate = self._uniform(0.2, 4.0)  # Hz
            t = torch.arange(n) / SAMPLE_RATE
            depth = self._uniform(0.2, 0.9)
            noise = noise * (1 - depth * 0.5 * (1 + torch.sin(2 * np.pi * rate * t + self._uniform(0, 6.28))))
        return noise

    def _extra_noise(self, n: int) -> torch.Tensor:
        clip = self.extra_noises[int(torch.randint(len(self.extra_noises), ()))]
        if clip.numel() >= n:
            start = int(torch.randint(clip.numel() - n + 1, ()))
            return clip[start:start + n]
        return clip.repeat(n // clip.numel() + 1)[:n]

    @staticmethod
    def _unit(x: torch.Tensor) -> torch.Tensor:
        return x / x.pow(2).mean().sqrt().clamp_min(1e-8)

    def _pick_noise(self, n: int) -> torch.Tensor:
        # 옵션을 끈 경우 난수를 추가로 뽑지 않아 기존 설정의 재현성이 그대로 유지됩니다.
        r = torch.rand(()).item() if (self.synth_prob or self.extra_prob) else 1.0
        if r < self.synth_prob:
            noise = self._synthetic_noise(n)
        elif r < self.synth_prob + self.extra_prob:
            noise = self._extra_noise(n)
        else:
            noise = self._train_noise()
        if self.second_noise_prob and torch.rand(()).item() < self.second_noise_prob:
            rel = 10 ** (self._uniform(-10, 10) / 20)
            noise = self._unit(noise) + rel * self._unit(self._train_noise())
        return noise

    def __getitem__(self, index: int):
        index %= len(self.waveforms)
        noisy, clean = self.waveforms[index].clone()

        use_extra = self.extra_clean is not None and torch.rand(()).item() < self.clean_prob
        if use_extra:
            clean = self.extra_clean[int(torch.randint(len(self.extra_clean), ()))].clone()
            noisy = clean.clone()

        if use_extra or torch.rand(()).item() < self.mix_prob:
            noise = self._pick_noise(clean.numel())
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
