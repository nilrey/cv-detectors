"""Pydantic-схемы конфигурации приложения и параметров запуска пайплайна.

Содержит две группы моделей:

* Конфигурационные модели (:class:`AppConfig` и вложенные в неё) — описывают
  настройки детектора, трекера, входных/выходных путей, логирования,
  отрисовки и пайплайна. Загружаются из YAML через
  :func:`src.config.loader.load_config`.
* Рантайм-параметры (:class:`RuntimeParams`, :class:`ClearMLRuntime`) —
  описывают параметры конкретного запуска (источники, идентификаторы,
  переопределения порогов, настройки ClearML).
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DetectorConfig(BaseModel):
    """Конфигурация детектора.

    Attributes:
        name: Имя (тип) детектора, например ``"yolo11n"``.
        params: Произвольные параметры детектора (например, ``weights``,
            пороги и т.п.).
    """
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class TrackerConfig(BaseModel):
    """Конфигурация трекера.

    Attributes:
        name: Имя (тип) трекера.
        params: Произвольные параметры трекера.
    """
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class InputConfig(BaseModel):
    """Конфигурация входных данных.

    Attributes:
        source: Путь к источнику (например, видеофайлу). Если ``None``,
            источник должен быть передан через :class:`RuntimeParams`.
    """
    source: str | None = None


class OutputConfig(BaseModel):
    """Конфигурация выходных директорий.

    Attributes:
        base_dir: Базовая директория для результатов запуска. Если задана,
            для каждого запуска создаётся поддиректория с временной меткой
            (``YYYYMMDD_HHMMSS``), внутри которой лежат ``video``, ``json``
            и ``logs``. Если ``None``, используются пути из ``video_dir``,
            ``json_dir`` и ``outputs/logs``.
        video_dir: Директория для выходных видео (используется, если
            ``base_dir`` равен ``None``).
        json_dir: Директория для выходных JSON/JSONL (используется, если
            ``base_dir`` равен ``None``).
    """
    base_dir: str | None = "data/output"
    video_dir: str = "outputs/video"
    json_dir: str = "outputs/json"


class ClearMLLoggingConfig(BaseModel):
    """Конфигурация логирования в ClearML (из YAML).

    Attributes:
        enabled: Включать ли логирование в ClearML.
        project_name: Имя проекта ClearML по умолчанию.
    """
    enabled: bool = False
    project_name: str = "cv-pipeline"


class LoggingConfig(BaseModel):
    """Конфигурация логирования пайплайна.

    Attributes:
        local: Включать ли локальный логгер.
        clearml: Настройки логирования в ClearML.
    """
    local: bool = True
    clearml: ClearMLLoggingConfig = Field(default_factory=ClearMLLoggingConfig)


class DrawingConfig(BaseModel):
    """Конфигурация отрисовки результатов на кадрах.

    Attributes:
        show_bbox: Рисовать ли bounding box'ы объектов.
        show_roi: Рисовать ли ROI (regions of interest), если они присутствуют.
        show_label: Рисовать ли подписи (имя класса, track_id, score).
        box_thickness: Толщина линий прямоугольников.
        font_scale: Масштаб шрифта подписей.
        colors: Цвета по умолчанию в формате RGB для ключей ``bbox``, ``roi``,
            ``label``.
        class_colors: Переопределение цвета bbox по имени класса
            (RGB-список из трёх целых).
    """
    show_bbox: bool = True
    show_roi: bool = False
    show_label: bool = True
    box_thickness: int = 1
    font_scale: float = 1.0
    colors: dict[str, list[int]] = Field(
        default_factory=lambda: {
            "bbox": [0, 255, 0],
            "roi": [255, 128, 0],
            "label": [255, 255, 255],
        }
    )
    class_colors: dict[str, list[int]] = Field(default_factory=dict)


class PipelineConfig(BaseModel):
    """Конфигурация сохранения результатов пайплайна.

    Attributes:
        save_video: Сохранять ли выходное видео.
        save_json: Сохранять ли результат в JSON.
        save_jsonl: Сохранять ли результат в JSONL (построчно).
        json_format: Формат JSON-вывода (например, ``"full"``).
    """
    save_video: bool = True
    save_json: bool = True
    save_jsonl: bool = True
    json_format: str = "full"


class AppConfig(BaseModel):
    """Корневая конфигурация приложения.

    Attributes:
        detector: Конфигурация детектора.
        tracker: Конфигурация трекера.
        classes: Список индексов классов, которые нужно обрабатывать
            (пустой список — все классы).
        input: Конфигурация входных данных.
        output: Конфигурация выходных директорий.
        logging: Конфигурация логирования.
        drawing: Конфигурация отрисовки.
        pipeline: Конфигурация сохранения результатов.
    """
    detector: DetectorConfig
    tracker: TrackerConfig
    classes: list[int] = Field(default_factory=list)
    input: InputConfig = Field(default_factory=InputConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    drawing: DrawingConfig = Field(default_factory=DrawingConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)


class ClearMLRuntime(BaseModel):
    """Рантайм-настройки ClearML для конкретного запуска.

    Attributes:
        task_name: Имя задачи ClearML. Если ``None``, формируется как
            ``{experiment_name}_{run_id}``.
        project_name: Имя проекта ClearML. Если ``None``, берётся из
            :class:`ClearMLLoggingConfig`.
        tags: Теги задачи ClearML.
        enabled: Принудительное включение/выключение ClearML для запуска.
            Если ``None``, используется значение из конфигурации логирования.
    """
    task_name: str | None = None
    project_name: str | None = None
    tags: list[str] = Field(default_factory=list)
    enabled: bool | None = None


class RuntimeParams(BaseModel):
    """Параметры конкретного запуска пайплайна.

    Attributes:
        source: Список источников (путей к видеофайлам) для обработки.
        output_name: Базовое имя выходных артефактов.
        run_id: Уникальный идентификатор запуска.
        experiment_name: Имя эксперимента (группировка запусков).
        threshold: Переопределение порога детектора (если поддерживается).
        conf: Переопределение confidence-порога детектора.
        iou: Переопределение IoU-порога детектора.
        classes: Переопределение списка классов для обработки.
        device: Переопределение устройства (например, ``"cuda:0"``).
        extra: Произвольные дополнительные параметры.
        clearml: Рантайм-настройки ClearML.
        save_video: Переопределение флага сохранения видео. Если ``None``,
            используется значение из :class:`PipelineConfig`.
    """
    source: list[str]
    output_name: str
    run_id: str
    experiment_name: str
    threshold: float | None = None
    conf: float | None = None
    iou: float | None = None
    classes: list[int] | None = None
    device: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)
    clearml: ClearMLRuntime = Field(default_factory=ClearMLRuntime)
    save_video: bool | None = None