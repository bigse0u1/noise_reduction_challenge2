"""추가 학습용 깨끗한 한국어 음성: Zeroth-Korean(OpenSLR SLR40, CC BY 4.0) train 첫 조각에서 3초 구간을 뽑습니다.

  python -I scripts/external/make_zeroth_clean.py --parquet external/zeroth_raw/train0.parquet --out external/zeroth_clean.npy
test 조각은 검증셋 babble_ko에 쓰므로 사용하지 않습니다. 결과: [N, 48000] float32, 발화당 최대 2구간.
"""
import argparse
import io

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("--parquet", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
rng, n, out, snr = np.random.default_rng(args.seed), 48000, [], []
for a in pq.read_table(args.parquet, columns=["audio"]).column("audio").to_pylist():
    x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
    if sr != 16000 or x.ndim != 1 or len(x) < n:
        continue
    # 배경 잡음이 큰 녹음 제외: 20 ms 프레임 에너지의 95% − 10% 분위가 35 dB 이상인 발화만
    e = 10 * np.log10((x[:len(x) // 320 * 320].reshape(-1, 320) ** 2).mean(1) + 1e-10)
    d = float(np.percentile(e, 95) - np.percentile(e, 10)); snr.append(d)
    if d < 35:
        continue
    for s in ([int(rng.integers(len(x) - n + 1))] if len(x) < 2 * n + 1 else [int(rng.integers(len(x) // 2 - n + 1)), int(len(x) // 2 + rng.integers(len(x) - len(x) // 2 - n + 1))]):
        c = x[s:s + n] / (np.abs(x[s:s + n]).max() + 1e-8) * 10 ** (rng.uniform(-12, -1) / 20)
        out.append(c.astype(np.float32))
out = np.stack(out); np.save(args.out, out)
print(f"발화 {len(snr)}개, 동적 범위 분위 {np.percentile(snr, [5, 25, 50, 75, 95]).round(1)} → 구간 {len(out)}개 ({len(out) * 3 / 60:.0f}분)")
