"""HTTP API для запуска пайплайна обработки видео.

Модуль предоставляет FastAPI-приложение, через которое внешнее UI-приложение
запускает обработку видео открытыми CV-моделями (YOLO, RT-DETR и т.п.).

Логика запуска повторяет ``main_multy.py``: по пути к YAML-конфигурации
загружается :class:`src.config.schema.AppConfig`, формируются
:class:`src.config.schema.RuntimeParams` и асинхронно вызывается
:func:`src.pipeline.runner.run`.

Пример запроса::

    POST /run
    {
      "config": "configs/yolo11n.yaml",
      "name": "yolo11n",
      "params": {
        "source": ["data/input/video.mkv"],
        "experiment_name": "baseline"
      }
    }
"""
from __future__ import annotations

import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.config.loader import load_config
from src.config.schema import ClearMLRuntime, RuntimeParams
from src.pipeline.runner import run

#: Экземпляр FastAPI-приложения. Управление сервисом (запуск/останов)
#: осуществляется внешним UI-приложением.
app = FastAPI(title="cv-pipeline API")


class ClearMLRuntimeIn(BaseModel):
    """Входная схема параметров логирования в ClearML.

    Attributes:
        task_name: Имя задачи в ClearML. Если ``None`` — используется
            значение по умолчанию из конфигурации.
        tags: Список тегов задачи.
        enabled: Флаг включения логирования в ClearML. ``None`` — значение
            по умолчанию из конфигурации.
    """

    task_name: str | None = None
    tags: list[str] | None = None
    enabled: bool | None = None


class RuntimeParamsIn(BaseModel):
    """Входная схема рантайм-параметров запуска пайплайна.

    Повторяет :class:`src.config.schema.RuntimeParams`, но допускает
    ``None`` для необязательных полей, чтобы клиент мог переопределить
    только нужные значения.

    Attributes:
        source: Список путей к видеофайлам для обработки (внутри контейнера,
            из смонтированного volume).
        output_name: Имя выходного запуска. Если ``None`` — формируется
            как ``run_{name}``.
        run_id: Идентификатор запуска. Если ``None`` — формируется
            как ``run_{name}``.
        experiment_name: Имя эксперимента (например, ``"baseline"``).
        threshold: Порог уверенности детектора (переопределение).
        conf: Порог confidence (переопределение).
        iou: Порог IoU для NMS/ассоциации (переопределение).
        classes: Список идентификаторов классов для фильтрации детекций.
        device: Вычислительное устройство (``"cuda"``, ``"cpu"`` и т.п.).
        extra: Произвольные дополнительные параметры.
        clearml: Параметры логирования в ClearML.
        save_video: Флаг сохранения выходного видео. ``None`` — значение
            по умолчанию из конфигурации.
    """

    source: list[str]
    output_name: str | None = None
    run_id: str | None = None
    experiment_name: str | None = None
    threshold: float | None = None
    conf: float | None = None
    iou: float | None = None
    classes: list[int] | None = None
    device: str | None = None
    extra: dict = {}
    clearml: ClearMLRuntimeIn | None = None
    save_video: bool | None = None


class RunRequest(BaseModel):
    """Тело POST-запроса на запуск обработки.

    Attributes:
        config: Путь к YAML-конфигурации (например, ``"configs/yolo11n.yaml"``).
            Определяет, какая нейросеть и пайплайн будут использованы.
        params: Рантайм-параметры запуска.
        name: Опциональное имя запуска (обычно stem-имя конфига).
            Используется для формирования ``output_name`` и ``run_id``.
    """

    config: str
    params: RuntimeParamsIn
    name: str | None = None


class RunResponse(BaseModel):
    """Ответ на POST-запрос запуска обработки.

    Attributes:
        name: Имя запуска.
        success_count: Количество успешно обработанных видео.
        failed_count: Количество видео с ошибками обработки.
        errors: Список сообщений об ошибках.
        elapsed_sec: Время выполнения в секундах.
    """

    name: str
    success_count: int
    failed_count: int
    errors: list[str]
    elapsed_sec: float


@app.post("/run", response_model=RunResponse)
async def run_pipeline(req: RunRequest) -> RunResponse:
    """Запускает пайплайн обработки видео по указанной конфигурации.

    Args:
        req: Тело запроса с путём к конфигурации и рантайм-параметрами.

    Returns:
        :class:`RunResponse` со сводкой обработки: количество успешных
        и неуспешных видео, список ошибок и время выполнения.

    Raises:
        HTTPException: ``404`` — конфигурация не найдена;
            ``500`` — ошибка выполнения пайплайна.
    """
    # Проверяем существование файла конфигурации.
    cfg_path = Path(req.config)
    if not cfg_path.exists():
        raise HTTPException(status_code=404, detail=f"config not found: {req.config}")

    # Имя запуска: из запроса либо stem-имя файла конфигурации.
    name = req.name or cfg_path.stem

    # Загружаем и валидируем YAML-конфигурацию.
    config = load_config(cfg_path)

    # Преобразуем входную схему в доменные RuntimeParams.
    p = req.params
    params = RuntimeParams(
        source=p.source,
        output_name=p.output_name or f"run_{name}",
        run_id=p.run_id or f"run_{name}",
        experiment_name=p.experiment_name,
        threshold=p.threshold,
        conf=p.conf,
        iou=p.iou,
        classes=p.classes,
        device=p.device,
        extra=p.extra,
        clearml=(
            ClearMLRuntime(**p.clearml.model_dump())
            if p.clearml
            else None
        ),
        save_video=p.save_video,
    )

    # Замеряем время выполнения пайплайна.
    start = time.time()
    try:
        # run() асинхронный — await без asyncio.run (в отличие от скрипта).
        batch = await run(params, config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"pipeline error: {e}")

    return RunResponse(
        name=name,
        success_count=batch.success_count,
        failed_count=batch.failed_count,
        errors=batch.errors,
        elapsed_sec=round(time.time() - start, 2),
    )