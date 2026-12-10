"""공개 사전학습 가중치를 우리 추론 형식(dlnr-v1)으로 변환 → infer.py --ckpt 로 바로 사용·앙상블.

  python scripts/make_pretrained_ckpt.py mossformergan weights/pretrained/mossformergan_se_16k/last_best_checkpoint.pt weights/mossformergan_zeroshot.pt
  python scripts/make_pretrained_ckpt.py frcrn weights/pretrained/frcrn_se_16k/last_best_checkpoint.pt weights/frcrn_zeroshot.pt
  python scripts/make_pretrained_ckpt.py zipenhancer weights/pretrained/zipenhancer_16k/pytorch_model.bin weights/zipenhancer_zeroshot.pt
  python scripts/make_pretrained_ckpt.py mpsenet_official weights/pretrained/mpsenet_g_best_dns weights/mpsenet_dns_zeroshot.pt
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.checkpoint import save_inference_checkpoint  # noqa: E402
from src.models import build_model  # noqa: E402

name, src, dst = sys.argv[1:4]
model = build_model(name)
ck = torch.load(src, map_location="cpu", weights_only=True)
sd = ck.get("generator", ck.get("model", ck))
sd = {k.removeprefix("module."): v for k, v in sd.items()}
model.net.load_state_dict(sd)  # strict: 키가 하나라도 안 맞으면 오류
save_inference_checkpoint(dst, model, {"name": name, "kwargs": {}}, source=src, note="pretrained, no fine-tuning")
print("저장:", dst, sum(p.numel() for p in model.parameters()) / 1e6, "M")
