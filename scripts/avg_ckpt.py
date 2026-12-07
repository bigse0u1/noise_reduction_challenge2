"""여러 추론용 체크포인트의 가중치를 평균해 하나로 저장합니다 (체크포인트 가중치 평균).

  python scripts/avg_ckpt.py runs/official_ft_gan40_*/epoch0{32,36,40}.pt --out runs/ckpt_avg/og40_avg3.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    payloads = [torch.load(p, map_location="cpu", weights_only=False) for p in args.ckpts]
    out = dict(payloads[-1])
    sd = {}
    for k, v in payloads[-1]["state_dict"].items():
        if v.is_floating_point():
            sd[k] = torch.stack([p["state_dict"][k].float() for p in payloads]).mean(0).to(v.dtype)
        else:
            sd[k] = v
    out["state_dict"] = sd
    out["averaged_from"] = [str(p) for p in args.ckpts]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f"{len(payloads)}개 평균 → {args.out}")


if __name__ == "__main__":
    main()
