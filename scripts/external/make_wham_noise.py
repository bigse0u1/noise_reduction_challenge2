"""WHAM! 잡음을 학습 잡음 폴더로 정리합니다.

WHAM! noise (Wichern et al., Interspeech 2019, wham.whisper.ai, CC BY-NC 4.0):
샌프란시스코 만 지역 카페·식당·바·공원·거리에서 녹음한 실제 환경 잡음. 알아들을 수 있는 말소리 구간은 원 제작자가 제거.
받은 곳: HF `nguyenvulebinh/wham` (커밋 32f5f99, parquet 10조각, 16 kHz FLAC, 25,000개 = 원본 tr + cv).
이 중 앞 2조각(5,000개)만 씁니다.

- 클립은 원 녹음 파일(noise_file)에서 잘라 낸 구간이라, 같은 원 녹음의 클립을 이어 붙여 원 녹음당 파일 하나로 만들고
  최대 --max-seconds 초로 자릅니다. (학습 코드가 잡음을 '파일 단위'로 고르므로, 클립 5,000개를 그대로 넣으면
  WHAM 비중이 78%가 되어 기존 잡음 비중이 크게 줄어들기 때문. ESC-50과 같은 이유)
- 2채널 녹음 중 1번 채널만 들어 있는 판입니다(모노).
- 학습 잡음으로만 씁니다(검증셋에는 쓰지 않음).

  python -I scripts/external/make_wham_noise.py --src external/downloads/wham_hf --out external/wham_train
"""
import argparse
import io
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="parquet 조각이 있는 폴더")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-seconds", type=float, default=180.0)
    args = ap.parse_args()
    groups = defaultdict(dict)  # 원 녹음 → {utterance_id: 파형}
    for shard in sorted(args.src.glob("*.parquet")):
        t = pq.read_table(shard)
        for r in t.to_pylist():
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
            assert sr == 16000, sr
            groups[r["noise_file"]][r["utterance_id"]] = x[:, 0]
    args.out.mkdir(parents=True, exist_ok=True)
    total, cap = 0.0, int(args.max_seconds * 16000)
    for src, clips in sorted(groups.items()):
        y = np.concatenate([clips[k] for k in sorted(clips)])[:cap]
        if y.size < 16000:
            continue
        y = y / max(np.abs(y).max(), 1e-8) * 0.9
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(src).stem)
        sf.write(str(args.out / f"{name}.wav"), y, 16000, subtype="PCM_16")
        total += y.size / 16000
    print(f"원 녹음 {len(groups)}개 → {len(list(args.out.glob('*.wav')))}개, 총 {total / 3600:.2f}시간 → {args.out}")


if __name__ == "__main__":
    main()
