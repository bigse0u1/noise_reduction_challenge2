"""DEMAND (Hugging Face 미러 0x3/DEMAND-acoustic-noise, CC BY 4.0) 에서 16 kHz 1번 채널만 추출합니다.

원본: Thiemann, Ito, Vincent (2013), https://zenodo.org/records/1227121 (Zenodo가 막혀 미러 사용)
미러의 parquet 22개를 하나씩 받아, 녹음마다 ch01 중 16 kHz인 것만 external/demand/ 에 저장하고 parquet는 지웁니다.
  python -I scripts/external/fetch_demand.py
"""
import io
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "external" / "demand"
TMP = ROOT / "external" / "downloads" / "demand_shards"
URL = "https://huggingface.co/datasets/0x3/DEMAND-acoustic-noise/resolve/main/data/train-{:05d}-of-00022.parquet"

OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)
group = 0  # ch01이 나올 때마다 새 녹음으로 셈 (미러에 환경 이름이 없어 순번으로 저장)
for i in range(22):
    shard = TMP / f"s{i}.parquet"
    if not shard.exists():
        subprocess.run(["curl", "-s", "-L", "-o", str(shard), URL.format(i)], check=True)
    t = pq.read_table(shard)
    for name, audio in zip(t.column("file_name").to_pylist(), t.column("audio").to_pylist()):
        if name != "ch01":
            continue
        group += 1
        x, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
        src = audio.get("path") or ""
        print(f"shard {i} rec {group:02d} sr {sr} len {len(x)/sr:.0f}s path {src}", flush=True)
        if sr == 16000:
            sf.write(OUT / f"demand_{group:02d}.wav", x.astype(np.float32), sr, subtype="PCM_16")
    shard.unlink()
print("done", len(list(OUT.glob("*.wav"))), "files")
