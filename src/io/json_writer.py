"""Писатель результатов обработки в JSON и JSONL.

Реализует интерфейс логгера/писателя, совместимый с раннером:
``on_video_start``, ``on_frame``, ``on_video_end``, ``finalize``, ``reset``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.domain.models import BatchResult, FrameResult, VideoResult


def _frame_to_dict(fr: FrameResult) -> dict[str, Any]:
    """Преобразует :class:`FrameResult` в словарь для сериализации в JSON.

    Args:
        fr: Результат обработки кадра.

    Returns:
        Словарь с ключами ``frame_idx``, ``objects`` (список объектов с полями
        ``track_id``, ``bbox``, ``score``, ``class_id``, ``class_name``,
        ``is_detected``, ``roi``) и ``rois`` (список ROI или ``None``).
    """
    return {
        "frame_idx": fr.frame_idx,
        "objects": [
            {
                "track_id": t.track_id,
                "bbox": list(t.bbox),
                "score": t.score,
                "class_id": t.class_id,
                "class_name": t.class_name,
                "is_detected": t.is_detected,
                "roi": list(t.roi) if t.roi is not None else None,
            }
            for t in fr.objects
        ],
        "rois": [list(r) for r in fr.rois] if fr.rois is not None else None,
    }


def _video_to_dict(vr: VideoResult) -> dict[str, Any]:
    """Преобразует :class:`VideoResult` в словарь для сериализации в JSON.

    Args:
        vr: Результат обработки видео.

    Returns:
        Словарь с метаданными видео, списком кадров (через
        :func:`_frame_to_dict`) и полем ``summary``.
    """
    return {
        "source": vr.source,
        "timestamp": vr.timestamp,
        "width": vr.width,
        "height": vr.height,
        "fps": vr.fps,
        "total_frames": vr.total_frames,
        "frames": [_frame_to_dict(f) for f in vr.frames],
        "summary": vr.summary,
    }


class JsonWriter:
    """Писатель результатов в JSON и/или JSONL.

    По завершении видео сохраняет полный результат в
    ``{json_dir}/{stem}.json`` (если ``save_json``). Если ``save_jsonl``,
    на каждом кадре дописывает строку в ``{json_dir}/{stem}.jsonl``.

    Attributes:
        json_dir: Директория для выходных файлов (создаётся при инициализации).
        save_json: Сохранять ли итоговый JSON по видео.
        save_jsonl: Сохранять ли построчный JSONL по кадрам.
        json_format: Формат JSON-вывода (в текущей реализации не используется,
            сохранён для расширяемости).
    """

    def __init__(
        self,
        json_dir: str | Path,
        save_json: bool = True,
        save_jsonl: bool = True,
        json_format: str = "full",
    ):
        """Инициализирует писатель.

        Args:
            json_dir: Директория для выходных файлов. Создаётся при
                необходимости.
            save_json: Сохранять ли итоговый JSON по видео.
            save_jsonl: Сохранять ли JSONL по кадрам.
            json_format: Формат JSON-вывода.
        """
        self.json_dir = Path(json_dir)
        self.json_dir.mkdir(parents=True, exist_ok=True)
        self.save_json = save_json
        self.save_jsonl = save_jsonl
        self.json_format = json_format
        self._jsonl_fh = None
        self._video: VideoResult | None = None

    def on_video_start(self, video_result: VideoResult) -> None:
        """Запоминает текущее видео и открывает JSONL-файл (если нужно).

        Args:
            video_result: Объект :class:`VideoResult` для обрабатываемого видео.
        """
        self._video = video_result
        if self.save_jsonl:
            path = self.json_dir / f"{Path(video_result.source).stem}.jsonl"
            self._jsonl_fh = path.open("w", encoding="utf-8")

    def on_frame(self, frame_result: FrameResult) -> None:
        """Дописывает кадр в JSONL-файл (если он открыт).

        Каждая строка содержит метаданные видео (``source``, ``width``,
        ``height``, ``fps``) и поля кадра из :func:`_frame_to_dict`.

        Args:
            frame_result: Результат обработки кадра.
        """
        if self._jsonl_fh is not None and self._video is not None:
            payload = {
                "source": self._video.source,
                "width": self._video.width,
                "height": self._video.height,
                "fps": self._video.fps,
                **_frame_to_dict(frame_result),
            }
            self._jsonl_fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def on_video_end(self) -> None:
        """Сохраняет итоговый JSON по видео (если ``save_json``) и закрывает
        JSONL-файл.

        Если текущее видео не установлено (``on_video_start`` не вызывался),
        метод ничего не делает.
        """
        if self._video is None:
            return
        if self.save_json:
            path = self.json_dir / f"{Path(self._video.source).stem}.json"
            with path.open("w", encoding="utf-8") as f:
                json.dump(_video_to_dict(self._video), f, ensure_ascii=False)
        if self._jsonl_fh is not None:
            self._jsonl_fh.close()
            self._jsonl_fh = None
        self._video = None

    def finalize(self) -> None:
        """Закрывает открытый JSONL-файл, если он есть."""
        if self._jsonl_fh is not None:
            self._jsonl_fh.close()
            self._jsonl_fh = None

    def reset(self) -> None:
        """Сбрасывает состояние писателя (закрывает файл и очищает видео)."""
        self.finalize()
        self._video = None