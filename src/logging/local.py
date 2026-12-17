"""Локальный логгер событий пайплайна в формате JSONL.

Пишет события в файл ``{log_dir}/{stem_видео}.jsonl`` и (опционально)
дублирует их в ``stdout``. Используется раннером для фиксации событий
жизненного цикла видео и ошибок.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


class LocalLogger:
    """Логгер событий в локальные JSONL-файлы.

    Каждое событие — отдельная JSON-строка вида
    ``{"event": "<имя>", ...данные...}``. При старте нового видео файл
    переключается на ``{stem}.jsonl`` в ``log_dir``.

    Attributes:
        name: Идентификатор логгера (``"local"``).
        log_dir: Директория для логов (создаётся при инициализации).
        echo: Если ``True``, события дополнительно выводятся в ``stdout``.
    """

    name = "local"

    def __init__(self, log_dir: str | Path = "outputs/logs", echo: bool = True):
        """Инициализирует логгер.

        Args:
            log_dir: Директория для логов. Создаётся, если не существует.
            echo: Дублировать ли события в ``stdout``.
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.echo = echo
        self._fh = None

    def _emit(self, event: str, **data: Any) -> None:
        """Записывает событие в текущий файл (если открыт) и, при ``echo``,
        в ``stdout``.

        Args:
            event: Имя события.
            **data: Дополнительные поля, добавляемые в JSON-запись.
        """
        record = {"event": event, **data}
        line = json.dumps(record, ensure_ascii=False)
        if self._fh is not None:
            self._fh.write(line + "\n")
            self._fh.flush()
        if self.echo:
            sys.stdout.write(line + "\n")

    def start_video(self, source: str) -> None:
        """Открывает новый файл лога для указанного видео.

        Предыдущий файл (если был открыт) закрывается.

        Args:
            source: Путь к видеофайлу; его stem используется как имя файла лога.
        """
        if self._fh is not None:
            self._fh.close()
        path = self.log_dir / f"{Path(source).stem}.jsonl"
        self._fh = path.open("w", encoding="utf-8")

    def event(self, name: str, **data: Any) -> None:
        """Пишет произвольное событие.

        Args:
            name: Имя события.
            **data: Дополнительные поля события.
        """
        self._emit(name, **data)

    def error(self, message: str) -> None:
        """Пишет событие ``"error"``.

        Args:
            message: Текст ошибки.
        """
        self._emit("error", message=message)

    def on_video_start(self, video_result) -> None:
        """Хук интерфейса логгера. В текущей реализации ничего не делает.

        Args:
            video_result: Объект :class:`VideoResult`.
        """
        return

    def on_frame(self, frame_result) -> None:
        """Хук интерфейса логгера. В текущей реализации ничего не делает.

        Args:
            frame_result: Объект :class:`FrameResult`.
        """
        return

    def on_video_end(self) -> None:
        """Пишет событие ``"video_end"``."""
        self._emit("video_end")

    def on_batch_end(self, batch) -> None:
        """Пишет событие ``"batch_end"`` со счётчиками успешных/неуспешных
        и числом ошибок.

        Args:
            batch: Объект :class:`BatchResult`.
        """
        self._emit(
            "batch_end",
            success=batch.success_count,
            failed=batch.failed_count,
            errors=len(batch.errors),
        )

    def finalize(self) -> None:
        """Закрывает открытый файл лога, если он есть."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def reset(self) -> None:
        """Сбрасывает состояние логгера (закрывает файл)."""
        self.finalize()