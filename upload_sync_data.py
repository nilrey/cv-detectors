'''
Cинхронизация разметки с эталоном и автоматическая заливка в ClearML
'''

from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path

REF = "data/sync/reference/annotation_gostinny_dvor_001_completed.json"
DET = "data/output/20261130_130050_yolo12x/json/spb_gostiny_dvor_001.jsonl"
OUT = "data/sync/results"
PROJECT = "Синхронизированная разметка"
TASK = "Yolo 12 x"
RUN_NAME = datetime.now().strftime("%Y%m%d_%H%M%S")


def _run(cmd: list[str]) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parent)


def main() -> None:
    run_dir = Path(OUT) / RUN_NAME

    _run([
        sys.executable, "-m", "scripts.sync_dets",
        "--ref", REF,
        "--det", DET,
        "--out", OUT,
        "--run-name", RUN_NAME,
    ])

    _run([
        sys.executable, "-m", "scripts.report_clearml",
        "--ref", REF,
        "--sync", str(run_dir / "sync.jsonl"),
        "--out", str(run_dir / "report"),
        "--project", PROJECT,
        "--task", TASK,
    ])

    print("done:", run_dir)


if __name__ == "__main__":
    main()