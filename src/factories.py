"""Фабрики для сборки детекторов и трекеров по конфигурации.

Сопоставляет строковое имя из ``config.detector.name`` /
``config.tracker.name`` с конкретной реализацией и создаёт её с параметрами
из конфигурации.
"""
from __future__ import annotations

from src.config.schema import AppConfig, RuntimeParams
from src.detectors.cascade import CascadeDetector
from src.detectors.detr import DetrDetector
from src.detectors.yolo import YoloDetector
from src.trackers.botsort import BotSortTracker
from src.trackers.iou import IouTracker
from src.detectors.rtdetr import RtDetrDetector


def _build_single_detector(name: str, params: dict):
    """Создаёт одиночный детектор по имени.

    Args:
        name: Имя детектора (``"yolo"``, ``"rtdetr"``, ``"detr"``).
        params: Параметры, передаваемые в конструктор детектора.

    Returns:
        Экземпляр соответствующего детектора.

    Raises:
        ValueError: Если имя детектора неизвестно.
    """
    if name == "yolo":
        return YoloDetector(**params)
    if name == "rtdetr":
        return RtDetrDetector(**params)
    if name == "detr":
        return DetrDetector(**params)
    raise ValueError(f"unknown detector: {name}")


def build_detector(config: AppConfig, params: RuntimeParams):
    """Создаёт детектор по конфигурации.

    Поддерживает составной детектор ``"cascade"``: в параметрах ожидаются
    вложенные секции ``segmenter`` и ``inner`` (каждая — словарь с ``name``
    и, опционально, ``params``), из которых собираются сегментатор и внутренний
    детектор, а оставшиеся параметры передаются в конструктор
    :class:`CascadeDetector`.

    Args:
        config: Корневая конфигурация приложения (используется
            ``config.detector``).
        params: Рантайм-параметры запуска.

    Returns:
        Экземпляр детектора.

    Raises:
        ValueError: Если имя детектора неизвестно.
    """
    name = config.detector.name
    cfg = dict(config.detector.params)
    if name == "cascade":
        seg = cfg.pop("segmenter")
        inner = cfg.pop("inner")
        segmenter = _build_single_detector(seg["name"], seg.get("params", {}))
        inner_det = _build_single_detector(inner["name"], inner.get("params", {}))
        return CascadeDetector(segmenter=segmenter, inner=inner_det, **cfg)
    return _build_single_detector(name, cfg)


def build_tracker(config: AppConfig, params: RuntimeParams):
    """Создаёт трекер по конфигурации.

    Args:
        config: Корневая конфигурация приложения (используется
            ``config.tracker``).
        params: Рантайм-параметры запуска.

    Returns:
        Экземпляр трекера.

    Raises:
        ValueError: Если имя трекера неизвестно.
    """
    name = config.tracker.name
    cfg = dict(config.tracker.params)
    if name == "iou":
        return IouTracker(**cfg)
    if name == "botsort":
        return BotSortTracker(**cfg)
    raise ValueError(f"unknown tracker: {name}")