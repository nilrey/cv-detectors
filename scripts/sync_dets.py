from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from src.eval.sync import sync


def _log_path(det_path: str) -> Path:
    return Path(det_path.replace("/json/", "/logs/").replace("\\json\\", "\\logs\\"))


def _read_log_meta(log_path: Path) -> dict:
    meta = {"detector": None, "weights": None, "source": None, "log": str(log_path)}
    if not log_path.exists():
        print(f"warning: log not found: {log_path}")
        return meta
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev = row.get("event")
            if ev == "detector":
                meta["detector"] = row.get("det")
                meta["weights"] = row.get("weights")
            elif ev == "video_start":
                meta["source"] = row.get("source")
    return meta

DEF_REF = "data/sync/reference/annotation_gostinny_dvor_001_completed.json"
DEF_DET= ""
DEF_OUT = "data/sync/results"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ref", default=DEF_REF)
    p.add_argument("--det", default=DEF_DET)
    p.add_argument("--out", default=DEF_OUT)
    p.add_argument("--run-name", default=None)
    args = p.parse_args()

    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    log_meta = _read_log_meta(_log_path(args.det))
    meta = {
        "run_name": run_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ref": args.ref,
        "det": args.det,
        "log": log_meta["log"],
        "model": log_meta["detector"],
        "weights": log_meta["weights"],
        "source": log_meta["source"],
    }
    meta_path = out_dir / "meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    res = sync(args.ref, args.det, out_dir)
    print("run:", run_name)
    print("meta:", meta_path)
    print("sync:", res["sync"])
    print("metrics:", res["metrics"])
    s = res["summary"]
    print(
        "tp/fp/fn:",
        s["tp"],
        s["fp"],
        s["fn"],
        "precision:",
        round(s["precision"], 4),
        "recall:",
        round(s["recall"], 4),
        "f1:",
        round(s["f1"], 4),
    )


if __name__ == "__main__":
    main()