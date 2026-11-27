"""runs/*/summary.json 을 모아 docs/results.md 결과표를 만듭니다.

  python scripts/summarize_runs.py [--queue experiments/queue.yaml]

- 큐 파일을 주면 실험별 note(가설·메모)를 함께 표시합니다.
- 진행 중인 실험(summary.json 없음)은 history.csv의 현재 최고점으로 표시합니다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent


def flatten_sets(cfg: dict, base: dict, prefix: str = "") -> list[str]:
    """base config 대비 달라진 항목을 key=value 문자열로."""
    out = []
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        b = base.get(k) if isinstance(base, dict) else None
        if isinstance(v, dict) and isinstance(b, dict):
            out += flatten_sets(v, b, key + ".")
        elif v != b and k != "run_root":
            out.append(f"{key}={v}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "results.md")
    args = parser.parse_args()

    notes, bases = {}, {}
    if args.queue and args.queue.exists():
        for it in yaml.safe_load(args.queue.read_text(encoding="utf-8")) or []:
            notes[it["name"]] = it.get("note", "")
            bases[it["name"]] = it["config"]

    rows = []
    for run in sorted((ROOT / "runs").glob("*_2*T*")):
        cfg_path = run / "config.yaml"
        if not cfg_path.exists():
            continue
        name = run.name.rsplit("_", 1)[0]
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        summary_path = run / "summary.json"
        hist_path = run / "history.csv"
        if summary_path.exists():
            s = json.loads(summary_path.read_text(encoding="utf-8"))
            best, epoch, done = s["best_val_pesq_wb"], s["best_epoch"], s["epochs_completed"]
            minutes, status, params = s["elapsed_seconds"] / 60, s["stop_reason"], s["params"] / 1e6
        elif hist_path.exists():
            h = pd.read_csv(hist_path)
            if h.empty:
                continue
            best, epoch, done = h.best_pesq_wb.iloc[-1], int(h.best_epoch.iloc[-1]), int(h.epoch.iloc[-1])
            minutes, status, params = h.elapsed_s.iloc[-1] / 60, "진행 중", float("nan")
        else:
            continue
        base_cfg_file = ROOT / bases.get(name, f"configs/{name}.yaml")
        diff = ""
        if base_cfg_file.exists():
            base = yaml.safe_load(base_cfg_file.read_text(encoding="utf-8"))
            diff = ", ".join(flatten_sets(cfg, base))
        rows.append({"run": run.name, "model": cfg["model"]["name"], "base": base_cfg_file.name,
                     "changes": diff or "-", "val_pesq_wb": best, "best_epoch": epoch, "epochs": done,
                     "params_M": params, "minutes": minutes, "status": status, "note": notes.get(name, "")})

    df = pd.DataFrame(rows)
    lines = ["# 실험 결과표 (자동 생성)", "",
             "`python scripts/summarize_runs.py`가 `runs/*/summary.json`에서 만듭니다. 직접 고치지 마세요.",
             "해석과 결론은 [experiments.md](experiments.md)에 적습니다.", "",
             "검증셋 164쌍 기준. 입력(noisy) 1.395, 예제 CNN 1.692.", ""]
    if df.empty:
        lines.append("_아직 결과 없음_")
    else:
        df = df.sort_values("val_pesq_wb", ascending=False)
        lines += ["| 순위 | 실행 | 모델 | 기준 config | 바꾼 설정 | Val PESQ-WB | best/전체 epoch | 파라미터(M) | 시간(분) | 상태 | 메모 |",
                  "| ---: | :--- | :--- | :--- | :--- | ---: | :---: | ---: | ---: | :--- | :--- |"]
        for i, r in enumerate(df.itertuples(), 1):
            params = "" if pd.isna(r.params_M) else f"{r.params_M:.2f}"
            lines.append(f"| {i} | `{r.run}` | {r.model} | {r.base} | {r.changes} | **{r.val_pesq_wb:.4f}** | "
                         f"{r.best_epoch}/{r.epochs} | {params} | {r.minutes:.0f} | {r.status} | {r.note} |")
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"저장: {args.out} ({len(df)}개 실행)")


if __name__ == "__main__":
    main()
