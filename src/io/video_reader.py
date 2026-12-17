"""Обёртка над ``cv2.VideoCapture`` для чтения видео покадрово."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoMeta:
    """Метаданные видеофайла.

    Attributes:
        width: Ширина кадра в пикселях.
        height: Высота кадра в пикселях.
        fps: Частота кадров (если не определяется, используется 25.0).
        total_frames: Общее число кадров (по данным контейнера).
    """
    width: int
    height: int
    fps: float
    total_frames: int


class VideoReader:
    """Читает видеофайл покадрово через OpenCV.

    Поддерживает контекстный менеджер: ``with VideoReader(path) as reader:``
    автоматически открывает видео при входе и закрывает при выходе.

    Attributes:
        source: Путь к видеофайлу.
    """

    def __init__(self, source: str):
        """Инициализирует ридер.

        Args:
            source: Путь к видеофайлу.
        """
        self.source = source
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> VideoMeta:
        """Открывает видео и возвращает его метаданные.

        Returns:
            :class:`VideoMeta` с шириной, высотой, FPS и общим числом кадров.

        Raises:
            RuntimeError: Если видео не удалось открыть.
        """
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open video: {self.source}")
        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or 25.0
        total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return VideoMeta(width=width, height=height, fps=fps, total_frames=total)

    def frames(self) -> Iterator[tuple[int, np.ndarray]]:
        """Итерирует кадры видео.

        Yields:
            Кортежи ``(idx, frame)``, где ``idx`` — индекс кадра с нуля,
            ``frame`` — ``numpy.ndarray`` в формате BGR.

        Raises:
            RuntimeError: Если ридер не был открыт вызовом :meth:`open`.
        """
        if self._cap is None:
            raise RuntimeError("reader is not opened")
        idx = 0
        while True:
            ok, frame = self._cap.read()
            if not ok:
                break
            yield idx, frame
            idx += 1

    def close(self) -> None:
        """Освобождает ресурсы ``cv2.VideoCapture``."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "VideoReader":
        """Открывает видео при входе в контекстный менеджер.

        Returns:
            Экземпляр :class:`VideoReader`.
        """
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Закрывает видео при выходе из контекстного менеджера."""
        self.close()