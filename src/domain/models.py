"""Доменные модели данных пайплайна обработки видео.

Содержит датаклассы для детекций, треков, результатов по кадру/видео
и итогового пакетного результата.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Detection:
    """Результат детекции одного объекта на кадре.

    Attributes:
        bbox: Координаты ограничивающего прямоугольника ``(x1, y1, x2, y2)``.
        score: Уверенность детекции.
        class_id: Числовой идентификатор класса.
        class_name: Имя класса.
    """
    bbox: tuple[float, float, float, float]
    score: float
    class_id: int
    class_name: str


@dataclass
class Track:
    """Трек объекта (детекция, ассоциированная с идентификатором трека).

    Attributes:
        track_id: Идентификатор трека.
        bbox: Координаты ограничивающего прямоугольника ``(x1, y1, x2, y2)``.
        score: Уверенность.
        class_id: Числовой идентификатор класса.
        class_name: Имя класса.
        is_detected: ``True``, если объект был детектирован в текущем кадре
            (а не только предсказан трекером).
        roi: Координаты ROI ``(x1, y1, x2, y2)`` или ``None``.
    """
    track_id: int
    bbox: tuple[float, float, float, float]
    score: float
    class_id: int
    class_name: str
    is_detected: bool
    roi: tuple[float, float, float, float] | None = None


@dataclass
class DetectorOutput:
    """Выход детектора для одного кадра.

    Attributes:
        detections: Список детекций.
        aux: Произвольные дополнительные данные (например, ``{"rois": [...]}``).
    """
    detections: list[Detection]
    aux: dict[str, Any] | None = None


@dataclass
class FrameResult:
    """Результат обработки одного кадра.

    Attributes:
        frame_idx: Индекс кадра с нуля.
        objects: Список треков на кадре.
        rois: Список ROI ``(x1, y1, x2, y2)`` или ``None``.
    """
    frame_idx: int
    objects: list[Track]
    rois: list[tuple[float, float, float, float]] | None = None


@dataclass
class VideoResult:
    """Результат обработки одного видео.

    Attributes:
        source: Путь к исходному видеофайлу.
        timestamp: Временная метка начала обработки (ISO 8601, UTC).
        width: Ширина кадра.
        height: Высота кадра.
        fps: Частота кадров.
        total_frames: Общее число кадров.
        frames: Список :class:`FrameResult` по обработанным кадрам.
        summary: Сводка по видео (например, ``processed_frames``,
            ``total_objects``).
    """
    source: str
    timestamp: str
    width: int
    height: int
    fps: float
    total_frames: int
    frames: list[FrameResult] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchResult:
    """Итоговый результат пакетной обработки видео.

    Attributes:
        results: Список :class:`VideoResult` по успешно обработанным видео.
        success_count: Количество успешно обработанных видео.
        failed_count: Количество видео, обработка которых завершилась ошибкой.
        errors: Список сообщений об ошибках.
        summary: Сводка по пакету (``success``, ``failed``, ``videos``).
    """
    results: list[VideoResult] = field(default_factory=list)
    success_count: int = 0
    failed_count: int = 0
    errors: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)