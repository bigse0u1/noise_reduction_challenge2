"""추론용 체크포인트 저장/불러오기.

추론용 파일에는 모델 이름·설정·가중치가 모두 들어 있어 config 없이 infer.py만으로 실행됩니다.
"""
from __future__ import annotations

from pathlib import Path

import torch

from .models import STFTModel, build_model

FORMAT = "dlnr-v1"


def save_inference_checkpoint(path: str | Path, model: STFTModel, model_cfg: dict, **meta) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": FORMAT, "model": {"name": model_cfg["name"], "kwargs": model_cfg.get("kwargs", {})},
               "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, **meta}
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_model(path: str | Path, device: torch.device | str = "cpu") -> tuple[STFTModel, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError(f"{path}: 추론용 체크포인트가 아닙니다. (원본 노트북 가중치라면 "
                         "scripts/convert_baseline.py로 변환하세요)")
    model = build_model(payload["model"]["name"], **payload["model"]["kwargs"])
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval(), payload
