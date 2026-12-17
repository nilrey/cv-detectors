"""Обёртка над ``cv2.VideoWriter`` для записи видео в MP4 (кодек mp4v)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class VideoWriter:
    """Пишет кадры в видеофайл MP4.

    Реализует интерфейс, совместимый с раннером: ``write``, ``finalize``,
    ``reset`` и пустые хуки ``on_video_start``/``on_frame``/``on_video_end``
    (для совместимости с унифицированным списком писателей).

    Attributes:
        path: Путь к выходному видеофайлу.
    """

    def __init__(self, path: str | Path, width: int, height: int, fps: float):
        """Инициализирует писатель и открывает выходной файл.

        Родительская директория создаётся при необходимости. Если ``fps <= 0``,
        используется 25.0.

        Args:
            path: Путь к выходному видеофайлу.
            width: Ширина кадра.
            height: Высота кадра.
            fps: Частота кадров.

        Raises:
            RuntimeError: Если OpenCV не смог открыть писатель.
        """
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = cv2.VideoWriter(
            str(self.path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps if fps > 0 else 25.0,
            (width, height),
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"cannot open writer: {self.path}")

    def write(self, frame: np.ndarray) -> None:
        """Записывает кадр в выходное видео.

        Args:
            frame: Кадр (``numpy.ndarray`` в формате BGR).
        """
        self._writer.write(frame)

    def close(self) -> None:
        """Освобождает ресурсы ``cv2.VideoWriter``."""
        self._writer.release()

    def on_video_start(self, meta) -> None:
        """Хук интерфейса писателя. В текущей реализации ничего не делает.

        Args:
            meta: Метаданные видео.
        """
        return

    def on_frame(self, frame_result, frame: np.ndarray) -> None:
        """Хук интерфейса писателя. В текущей реализации ничего не делает.

        Args:
            frame_result: Объект :class:`FrameResult`.
            frame: Кадр.
        """
        return

    def on_video_end(self) -> None:
        """Хук интерфейса писателя. В текущей реализации ничего не делает."""
        return

    def finalize(self) -> None:
        """Финализирует писатель, закрывая видеофайл (вызывает :meth:`close`)."""
        self.close()

    def reset(self) -> None:
        """Сбрасывает состояние писателя. В текущей реализации ничего не делает."""
        return