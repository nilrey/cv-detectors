from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from clearml import Task


def _load_ref(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _build_reference_metrics(ref: dict) -> dict:
    F = len(ref.get("images", []))

    cat_id_to_name = {c["id"]: c["name"] for c in ref.get("categories", [])}

    lcs_by_t: dict[int, int] = defaultdict(int)
    objs_by_cls: dict[str, int] = defaultdict(int)
    track_cls: dict[int, str] = {}

    for ann in ref.get("annotations", []):
        attrs = ann.get("attributes") or {}
        tid = attrs.get("track_id")
        if tid is None:
            continue
        tid = int(tid)
        cls = cat_id_to_name.get(ann["category_id"], str(ann["category_id"]))
        lcs_by_t[tid] += 1
        objs_by_cls[cls] += 1
        track_cls.setdefault(tid, cls)

    tracks_by_cls: dict[str, int] = defaultdict(int)
    for tid, cls in track_cls.items():
        tracks_by_cls[cls] += 1

    N = len(lcs_by_t)
    mean_lcs = (sum(lcs_by_t.values()) / N) if N else 0.0

    return {
        "F": F,
        "N": N,
        "T": N,
        "Err": 0.0,
        "mean_LCS": mean_lcs,
        "mean_LES": 0.0,
        "count_Et": 0,
        "LCS": {str(t): lcs_by_t[t] for t in sorted(lcs_by_t)},
        "LES": {str(t): 0 for t in sorted(lcs_by_t)},
        "Et": {str(t): 0 for t in sorted(lcs_by_t)},
        "ref_objs_by_cls": dict(objs_by_cls),
        "ref_tracks_by_cls": dict(tracks_by_cls),
    }

REF = "data/sync/reference/annotation_gostinny_dvor_001_completed.json"
PROJECT = "Синхронизированная разметка"
TASK = "Эталонные значения Гостинный двор 001"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ref", default=REF)
    p.add_argument("--out", default="data/sync/results/reference_report")
    p.add_argument("--project", default=PROJECT)
    p.add_argument("--task", default=TASK)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref = _load_ref(args.ref)
    tm = _build_reference_metrics(ref)

    tm_path = out_dir / "reference_metrics.json"
    with tm_path.open("w", encoding="utf-8") as f:
        json.dump(tm, f, ensure_ascii=False, indent=2)

    task = Task.init(project_name=args.project, task_name=args.task)
    task.upload_artifact("reference", args.ref)
    task.upload_artifact("reference_metrics", str(tm_path))

    log = task.get_logger()

    log.report_scalar("Метрики треков", "F", tm["F"], 0)
    log.report_scalar("Метрики треков", "N", tm["N"], 0)
    log.report_scalar("Метрики треков", "T", tm["T"], 0)
    log.report_scalar("Метрики треков", "Err", tm["Err"], 0)
    log.report_scalar("Метрики треков", "LCS", tm["mean_LCS"], 0)
    log.report_scalar("Метрики треков", "LES", tm["mean_LES"], 0)
    log.report_scalar("Метрики треков", "Et", tm["count_Et"], 0)

    log.report_single_value("frames", tm["F"])
    log.report_single_value("F", tm["F"])
    log.report_single_value("N", tm["N"])
    log.report_single_value("T", tm["T"])
    log.report_single_value("Err", tm["Err"])
    log.report_single_value("LCS", tm["mean_LCS"])
    log.report_single_value("LES", tm["mean_LES"])
    log.report_single_value("Et", tm["count_Et"])

    for t_id, v in tm["LCS"].items():
        log.report_scalar("LCS", t_id, v, 0)
    for t_id, v in tm["LES"].items():
        log.report_scalar("LES", t_id, v, 0)
    for t_id, v in tm["Et"].items():
        log.report_scalar("Et", t_id, v, 0)

    log.report_histogram(
        title="Обнаруженные объекты по классам",
        series="count",
        values=list(tm["ref_objs_by_cls"].values()),
        xlabels=list(tm["ref_objs_by_cls"].keys()),
        xaxis="class",
        yaxis="count",
    )
    log.report_histogram(
        title="Детекция уникальных треков по классам",
        series="count",
        values=list(tm["ref_tracks_by_cls"].values()),
        xlabels=list(tm["ref_tracks_by_cls"].keys()),
        xaxis="class",
        yaxis="count",
    )
    # log.report_histogram(
    #     title="Распределение LCS",
    #     series="count",
    #     values=list(tm["LCS"].values()),
    #     xlabels=list(tm["LCS"].keys()),
    #     xaxis="ref_track_id",
    #     yaxis="frames",
    # )

    task.close()
    print("reference report done:", out_dir)


if __name__ == "__main__":
    main()