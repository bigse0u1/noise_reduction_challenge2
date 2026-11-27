"""'처음 보는 잡음' 모의 실험 분석: 학습에서 뺀 잡음 종류(unseen)와 나머지(seen)의 val 점수를 나눠 봅니다.

  python scripts/unseen_report.py runs/lo_base_*/ runs/lo_synth03_*/

각 실행 폴더의 config.yaml에서 data.exclude_categories를 읽고, best.pt로 val을 평가합니다
(이미 <run>/eval_validation/per_file.csv가 있으면 그것을 씁니다).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent


def main():
    rows = []
    for run in map(Path, sys.argv[1:]):
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        exclude = cfg["data"].get("exclude_categories") or []
        per_file = run / "eval_validation" / "per_file.csv"
        if not per_file.exists():
            subprocess.run([sys.executable, "evaluate.py", "--ckpt", str(run / "best.pt")], cwd=ROOT, check=True,
                           stdout=subprocess.DEVNULL)
        d = pd.read_csv(per_file)
        unseen = d.noise_category.isin(exclude)
        rows.append({"run": run.name, "all": d.output_pesq_wb.mean(),
                     "seen": d.output_pesq_wb[~unseen].mean(), "unseen": d.output_pesq_wb[unseen].mean(),
                     "unseen_input": d.input_pesq_wb[unseen].mean(), "n_unseen": int(unseen.sum()),
                     "unseen_snr": d.output_snr_db[unseen].mean()})
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
