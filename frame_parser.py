#!/usr/bin/env python3
"""
Парсер JSONL-файла с детекциями/треками.

Использование:
  python parser.py file.jsonl --frame 0
  python parser.py file.jsonl --frame 0 --classes car person
  python parser.py file.jsonl --frame 0 --ref-ids 124 122 3
  python parser.py file.jsonl --frame 0 --trk-ids 14 7
  python parser.py file.jsonl --frame 0 --classes car --ref-ids 124 --trk-ids 14

Вывод: ref_track_id ; class_name ; track_id
Отсортировано по ref_track_id (None в конце).
"""

import argparse
import json
import sys


def parse_args():
    p = argparse.ArgumentParser(description="Фильтр объектов по frame из JSONL")
    p.add_argument("path", help="путь к .jsonl файлу")
    p.add_argument("--frame", type=int, default=None,
                   help="номер кадра (frame_idx). Если не указан — ничего не делаем.")
    p.add_argument("--classes", nargs="+", default=None,
                   help="фильтр по классам, например: car person")
    p.add_argument("--ref-ids", nargs="+", type=int, default=None,
                   help="фильтр по ref_track_id через пробел")
    p.add_argument("--trk-ids", nargs="+", type=int, default=None,
                   help="фильтр по track_id через пробел")
    return p.parse_args()


def load_frame_objects(path, frame_idx):
    """Читает jsonl, возвращает список объектов для нужного frame_idx."""
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[warn] строка {line_no}: некорректный JSON ({e})", file=sys.stderr)
                continue
            if rec.get("frame_idx") == frame_idx:
                return rec.get("objects", [])
    return None  # кадр не найден


def main():
    args = parse_args()

    # Ключевое условие: без --frame ничего не делаем
    if args.frame is None:
        return

    objects = load_frame_objects(args.path, args.frame)
    if objects is None:
        print(f"[error] frame_idx={args.frame} не найден в {args.path}", file=sys.stderr)
        sys.exit(1)

    classes = set(args.classes) if args.classes else None
    ref_ids = set(args.ref_ids) if args.ref_ids else None
    trk_ids = set(args.trk_ids) if args.trk_ids else None

    filtered = []
    for obj in objects:
        if classes is not None and obj.get("class_name") not in classes:
            continue
        if ref_ids is not None and obj.get("ref_track_id") not in ref_ids:
            continue
        if trk_ids is not None and obj.get("track_id") not in trk_ids:
            continue
        filtered.append(obj)

    # Сортировка по ref_track_id; None — в конец
    filtered.sort(key=lambda o: (o.get("ref_track_id") is None,
                                 o.get("ref_track_id") if o.get("ref_track_id") is not None else 0))

    for o in filtered:
        ref = o.get("ref_track_id")
        ref_str = "None" if ref is None else str(ref)
        print(f"{ref_str} ; {o.get('class_name')} ; {o.get('track_id')}")


if __name__ == "__main__":
    main()