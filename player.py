from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

COLOR_TP = (0, 255, 0)
COLOR_FP = (0, 0, 255)
COLOR_FN = (0, 255, 255)
COLOR_FRAME_TEXT = (255, 255, 255)


def load_jsonl(path: str | Path) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    bad = 0
    with Path(path).open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                bad += 1
                print(f"[warn] line {ln}: bad json ({e})")
                continue
            out[int(row["frame_idx"])] = row.get("objects", [])
    if bad:
        print(f"[warn] skipped {bad} bad lines")
    return out


def _color(match: str) -> tuple[int, int, int]:
    if match == "tp":
        return COLOR_TP
    if match == "fp":
        return COLOR_FP
    return COLOR_FN


def _label(o: dict) -> str:
    parts = [str(o.get("match", "-"))]
    tid = o.get("track_id")
    rid = o.get("ref_track_id")
    parts.append(f"trk={tid}" if tid is not None else "trk=-")
    if rid is not None:
        parts.append(f"ref={rid}")
    return " ".join(parts)


def _safe_bbox(bbox, w, h):
    x1, y1, x2, y2 = map(float, bbox)
    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w - 1))
    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    return int(x1), int(y1), int(x2), int(y2)


def draw_objects(frame, objects, ref_ids, trk_ids, matches):
    h, w = frame.shape[:2]
    for o in objects:
        if matches and o.get("match") not in matches:
            continue
        if ref_ids and o.get("ref_track_id") not in ref_ids:
            continue
        if trk_ids and o.get("track_id") not in trk_ids:
            continue
        bb = _safe_bbox(o["bbox"], w, h)
        if bb is None:
            continue
        x1, y1, x2, y2 = bb
        color = _color(o.get("match"))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
        cv2.putText(
            frame,
            _label(o),
            (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return frame


def draw_frame_idx(frame, idx: int):
    """Рисует номер кадра белым шрифтом в левом нижнем углу."""
    h, w = frame.shape[:2]
    text = f"frame {idx}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.7
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = 10
    y = h - 10
    # чёрная подложка для читаемости на светлом фоне
    pad = 4
    cv2.rectangle(
        frame,
        (x - pad, y - th - pad),
        (x + tw + pad, y + baseline + pad),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        frame,
        text,
        (x, y),
        font,
        scale,
        COLOR_FRAME_TEXT,
        thickness,
        cv2.LINE_AA,
    )
    return frame


def main(json_path, video_path, output_path, ref_ids, trk_ids, matches):
    frames_map = load_jsonl(json_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"cannot open video: {video_path}")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS) or 30)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"video: {video_path} -> {w}x{h}, fps={fps}, frames={total}")
    print(f"jsonl: {json_path} -> {len(frames_map)} frames, "
          f"min={min(frames_map) if frames_map else '-'}, "
          f"max={max(frames_map) if frames_map else '-'}")
    if frames_map and max(frames_map) >= total:
        print("[warn] frame_idx in jsonl exceeds video frame count!")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    if not out.isOpened():
        print(f"cannot open writer: {output_path}")
        cap.release()
        return

    idx = 0
    drawn_total = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        objs = frames_map.get(idx, [])
        drawn_total += len(objs)
        frame = draw_objects(frame, objs, ref_ids, trk_ids, matches)
        frame = draw_frame_idx(frame, idx)
        out.write(frame)
        if idx % 30 == 0:
            print(f"frame {idx}/{total}")
        idx += 1

    cap.release()
    out.release()
    print(f"saved {output_path} (drawn objects: {drawn_total})")


def _out_name(matches, trk_ids) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    parts = [ts]
    if matches:
        parts.append("-".join(sorted(matches)))
    if trk_ids:
        parts.append("-".join(str(i) for i in sorted(trk_ids)))
    return "_".join(parts) + ".mp4"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    PATH_ORIG_VIDEO = "data/input/spb_gostiny_dvor_001.mp4"
    PATH_OUT = "data/player"
    PATH_JSONL = "data/sync/results/20261130_140500_detr_resnet_50_dc5/sync.jsonl"
    
    p.add_argument("--json", default=PATH_JSONL)
    p.add_argument("--video", default=PATH_ORIG_VIDEO)
    p.add_argument("--out", default=None)
    p.add_argument("--ref-ids", nargs="*", type=int, default=[])
    p.add_argument("--trk-ids", nargs="*", type=int, default=[])
    p.add_argument("--matches", nargs="*", default=["tp", "fp", "fn"])
    args = p.parse_args()

    matches = set(args.matches)
    trk_ids = set(args.trk_ids)
    out_path = args.out or f"{PATH_OUT}/{_out_name(matches, trk_ids)}"
    main(args.json, args.video, out_path, set(args.ref_ids), trk_ids, matches)