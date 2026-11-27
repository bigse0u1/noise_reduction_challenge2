"""예제 노트북이 저장한 state_dict(outputs/best_mask_cnn.pt)를 infer.py용 체크포인트로 변환.

  python scripts/convert_baseline.py                          # → weights/baseline_mask_cnn.pt
  python scripts/convert_baseline.py --src outputs/best_mask_cnn.pt --dst weights/best.pt
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.checkpoint import save_inference_checkpoint  # noqa: E402
from src.models import build_model  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--src", default=ROOT / "outputs" / "best_mask_cnn.pt", type=Path)
parser.add_argument("--summary", default=ROOT / "outputs" / "training_summary.json", type=Path)
parser.add_argument("--dst", default=ROOT / "weights" / "baseline_mask_cnn.pt", type=Path)
args = parser.parse_args()

model_cfg = {"name": "mask_cnn",
             "kwargs": {"n_fft": 512, "hop": 128, "hidden_channels": [64, 64], "kernel_sizes": [5, 3, 1]}}
meta = {}
if args.summary.is_file():
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    cfg = summary.get("config", {})
    model_cfg["kwargs"].update({k: cfg[k] for k in ("n_fft", "hop") if k in cfg})
    for key in ("hidden_channels", "kernel_sizes"):
        if key in cfg:
            model_cfg["kwargs"][key] = list(cfg[key])
    meta = {"epoch": summary.get("best_epoch"), "val_pesq_wb": summary.get("best_validation_pesq_wb")}

model = build_model(model_cfg["name"], **model_cfg["kwargs"])
model.load_state_dict(torch.load(args.src, map_location="cpu", weights_only=True))
save_inference_checkpoint(args.dst, model, model_cfg, source=str(args.src.name), **meta)
print(f"저장: {args.dst} (val PESQ-WB {meta.get('val_pesq_wb')})")
