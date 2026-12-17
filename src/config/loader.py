"""Загрузчик конфигурации приложения из YAML-файла."""
from __future__ import annotations

from pathlib import Path

import yaml

from src.config.schema import AppConfig


def load_config(path: str | Path) -> AppConfig:
    """Загружает YAML-конфигурацию и валидирует её через :class:`AppConfig`.

    Args:
        path: Путь к YAML-файлу конфигурации (строка или :class:`~pathlib.Path`).

    Returns:
        Валидированный экземпляр :class:`AppConfig`. Если файл пуст или
        содержит только комментарии, используется пустой словарь, и валидация
        выполняется по обязательным полям схемы.

    Raises:
        FileNotFoundError: Если файл по указанному пути не существует.
        yaml.YAMLError: При синтаксической ошибке в YAML.
        pydantic.ValidationError: Если содержимое не соответствует схеме
            :class:`AppConfig`.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return AppConfig(**raw)