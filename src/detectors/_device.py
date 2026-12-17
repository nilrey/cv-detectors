"""Утилита выбора вычислительного устройства (CUDA/CPU)."""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def resolve_device(requested: str) -> str:
    """Разрешает запрошенное устройство с учётом доступности CUDA.

    Правила:

    - ``"auto"`` → ``"cuda"``, если CUDA доступна, иначе ``"cpu"``
      (результат логируется на уровне ``INFO``);
    - значения, начинающиеся с ``"cuda"``, при отсутствии CUDA заменяются
      на ``"cpu"`` с предупреждением в лог;
    - остальные значения возвращаются без изменений.

    Args:
        requested: Запрошенное устройство (``"auto"``, ``"cpu"``,
            ``"cuda"``, ``"cuda:0"`` и т.п.).

    Returns:
        Разрешённое имя устройства (``"cpu"``, ``"cuda"`` или исходная строка).
    """
    import torch

    if requested == "auto":
        resolved = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("device auto resolved to %s", resolved)
        return resolved
    if requested.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("cuda requested (%s) but unavailable, falling back to cpu", requested)
        return "cpu"
    return requested