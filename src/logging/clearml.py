"""Логгер результатов пайплайна в ClearML.

Реализует интерфейс, совместимый с :class:`src.logging.local.LocalLogger`:
хуки ``on_video_start``, ``on_frame``, ``on_video_end``, ``on_batch_end``,
а также ``finalize`` и ``reset``. Метрики отправляются через
``task.get_logger()``.
"""
from __future__ import annotations

from collections import defaultdict


class ClearMLLogger:
    """Логгер, отправляющий метрики обработки видео в задачу ClearML.

    Агрегирует по каждому видео количество кадров, счётчики объектов по
    классам, количество уникальных треков по классам и распределение
    confidence. По завершении видео метрики отправляются в ClearML.

    Attributes:
        name: Идентификатор логгера (``"clearml"``).
        task: Объект задачи ClearML (``clearml.Task``), переданный при создании.
    """

    name = "clearml"

    def __init__(self, task):
        """Инициализирует логгер.

        Args:
            task: Задача ClearML, полученная через ``Task.init(...)``.
                Должна поддерживать метод ``get_logger()``.
        """
        self.task = task
        self._class_counts: dict[str, int] = defaultdict(int)
        self._track_ids: dict[str, set[int]] = defaultdict(set)
        self._confidences: list[float] = []
        self._frame_count = 0

    def on_video_start(self, video_result) -> None:
        """Сбрасывает внутренние счётчики и сообщает о старте видео в ClearML.

        Args:
            video_result: Объект :class:`VideoResult` для обрабатываемого видео.
        """
        self._class_counts = defaultdict(int)
        self._track_ids = defaultdict(set)
        self._confidences = []
        self._frame_count = 0
        self.task.get_logger().report_text(f"start video: {video_result.source}")

    def on_frame(self, frame_result) -> None:
        """Накапливает статистику по объектам одного кадра.

        Args:
            frame_result: Объект :class:`FrameResult` с треками кадра.
        """
        self._frame_count += 1
        for obj in frame_result.objects:
            self._class_counts[obj.class_name] += 1
            self._track_ids[obj.class_name].add(obj.track_id)
            self._confidences.append(obj.score)

    def on_video_end(self) -> None:
        """Отправляет в ClearML накопленные метрики по завершении видео.

        Отправляет:
            - скаляр ``frames_processed`` с числом обработанных кадров;
            - скаляры ``class_counts`` по каждому классу;
            - скаляры ``unique_tracks`` по каждому классу;
            - гистограмму ``confidence``, если накоплены значения.
        """
        logger = self.task.get_logger()
        logger.report_scalar("frames_processed", "value", self._frame_count, 0)
        for cls, cnt in self._class_counts.items():
            logger.report_scalar("class_counts", cls, cnt, 0)
        for cls, ids in self._track_ids.items():
            logger.report_scalar("unique_tracks", cls, len(ids), 0)
        if self._confidences:
            logger.report_histogram(
                "confidence", "dist", self._confidences, xaxis="conf", yaxis="count"
            )

    def on_batch_end(self, batch) -> None:
        """Сообщает в ClearML об итогах пакетной обработки.

        Args:
            batch: Объект :class:`BatchResult` со счётчиками успешных и
                неуспешных обработок.
        """
        self.task.get_logger().report_text(
            f"batch done: success={batch.success_count}, failed={batch.failed_count}"
        )

    def finalize(self) -> None:
        """Финализирует логгер. В текущей реализации ничего не делает."""
        return

    def reset(self) -> None:
        """Сбрасывает внутренние счётчики (без отправки метрик)."""
        self._class_counts = defaultdict(int)
        self._track_ids = defaultdict(set)
        self._confidences = []
        self._frame_count = 0