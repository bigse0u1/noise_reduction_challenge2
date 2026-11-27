"""실험 큐 실행기: YAML에 적은 실험을 GPU 하나에서 차례로 학습합니다.

  python scripts/run_queue.py experiments/queue.yaml            # 큐 실행 (이미 끝난 실험은 건너뜀)
  python scripts/run_queue.py experiments/queue.yaml --dry-run  # 실행할 명령만 출력

큐 파일 형식
  - name: crn_mix08                 # 실행 이름 (runs/<name>_<시각>/ 로 저장, 고유해야 함)
    config: configs/crn_4060ti.yaml
    set: [augment.mix_prob=0.8]     # train.py --set 덮어쓰기 (선택)
    note: 동적 합성 비율을 0.6 → 0.8   # 가설·메모 (선택, 결과표에 표시)

- runs/<name>_*/summary.json 이 있으면 끝난 실험으로 보고 건너뜁니다.
- 큐 파일은 실행 중에도 고칠 수 있습니다. 실험 하나가 끝날 때마다 파일을 다시 읽습니다.
- 실험마다 로그는 runs/logs/<name>.log 에 저장되고, 끝날 때마다 docs/results.md 를 갱신합니다.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def is_done(name: str) -> bool:
    return any((d / "summary.json").exists() for d in (ROOT / "runs").glob(f"{name}_2*"))


def load_queue(path: Path) -> list[dict]:
    items = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    names = [it["name"] for it in items]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise ValueError(f"큐에 중복된 이름: {sorted(dup)}")
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("queue", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    failed: set[str] = set()
    while True:
        pending = [it for it in load_queue(args.queue) if not is_done(it["name"]) and it["name"] not in failed]
        if not pending:
            break
        item = pending[0]
        cmd = [sys.executable, "train.py", "--config", item["config"], "--name", item["name"]]
        if item.get("set"):
            cmd += ["--set", *[str(s) for s in item["set"]]]
        print(f"[{datetime.now():%H:%M:%S}] 시작 {item['name']}: {' '.join(cmd[1:])}", flush=True)
        if args.dry_run:
            failed.add(item["name"])
            continue
        log = ROOT / "runs" / "logs" / f"{item['name']}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as f:
            code = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if code != 0:
            failed.add(item["name"])
            print(f"[{datetime.now():%H:%M:%S}] 실패 {item['name']} (exit {code}) → {log}", flush=True)
        else:
            print(f"[{datetime.now():%H:%M:%S}] 완료 {item['name']}", flush=True)
        subprocess.call([sys.executable, "scripts/summarize_runs.py", "--queue", str(args.queue)], cwd=ROOT,
                        stdout=subprocess.DEVNULL)
    if args.dry_run:
        print(f"dry-run: 실행할 실험 {len(failed)}개", flush=True)
    else:
        print(f"큐 종료 | 실패 {sorted(failed) if failed else '없음'}", flush=True)


if __name__ == "__main__":
    main()
