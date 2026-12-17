"""Скрипт пакетного запуска пайплайна обработки для набора конфигураций.

Последовательно загружает конфигурации из списка ``CONFIGS``, формирует
параметры запуска и выполняет пайплайн через :func:`src.pipeline.runner.run`.
Для каждой конфигурации замеряется время выполнения и выводится сводка
с количеством успешных/неуспешных обработок и ошибок.

Запуск::

    python main_multy.py
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

from src.config.loader import load_config
from src.config.schema import ClearMLRuntime, RuntimeParams
from src.pipeline.runner import run

#: Список путей к YAML-конфигурациям, обрабатываемым последовательно.
#: Закомментированные строки — заготовки для дополнительных моделей.
CONFIGS = [
    # "configs/rtdetr_r18vd.yaml",
    "configs/yolo11n.yaml",
    # "configs/rtdetr_r34vd.yaml",
    # "configs/rtdetr_r50vd.yaml",
    # "configs/rtdetr_r50vd_coco_o365.yaml",
    # "configs/detr-resnet-50-dc5.yaml",
    # "configs/detr-resnet-50.yaml",
    # "configs/rtdetr_r101.yaml",
    # "configs/rtdetr_r101vd_coco_o365.yaml",
    # "configs/detr-resnet-101-dc5.yaml",
    # "configs/detr-resnet-101.yaml",
    # "configs/yolo12x.yaml",
]


def _build_params(name: str) -> RuntimeParams:
    """Формирует параметры запуска пайплайна для одной конфигурации.

    Args:
        name: Имя запуска (обычно stem-имя файла конфигурации). Используется
            для формирования ``output_name``, ``run_id`` и имени задачи
            в ClearML.

    Returns:
        Экземпляр :class:`RuntimeParams` с параметрами:
            - источник — видеофайл ``data/input/gostiny_dvor_001_attacked_640_lossles.mkv``;
            - ``output_name`` и ``run_id`` — ``run_{name}``;
            - ``experiment_name`` — ``"baseline"``;
            - пороги ``threshold``, ``conf``, ``iou``, ``classes``, ``device``
              не заданы (``None``);
            - ``extra`` — пустой словарь;
            - ``clearml`` — задача ``task_name=name`` с тегом ``"baseline"``;
            - ``save_video`` — ``None`` (значение по умолчанию).
    """
    return RuntimeParams(
        source=["data/input/gostiny_dvor_001_attacked_640_lossles.mkv"],
        output_name=f"run_{name}",
        run_id=f"run_{name}",
        experiment_name="baseline",
        threshold=None,
        conf=None,
        iou=None,
        classes=None,
        device=None,
        extra={},
        clearml=ClearMLRuntime(task_name=name, tags=["baseline"], enabled=None),
        save_video=None,
    )


def main() -> None:
    """Запускает пайплайн для всех конфигураций из :data:`CONFIGS`.

    Для каждой конфигурации:
        1. Извлекает имя по stem-имени файла.
        2. Печатает разделитель и заголовок ``STARTING: {name}``.
        3. Загружает конфигурацию через :func:`src.config.loader.load_config`.
        4. Формирует параметры через :func:`_build_params`.
        5. Асинхронно запускает :func:`src.pipeline.runner.run` через
           :func:`asyncio.run`.
        6. Замеряет время выполнения и печатает сводку:
           ``success_count``, ``failed_count``, ``len(errors)``, время в секундах.

    Исключения на этапе выполнения пайплайна перехватываются и выводятся
    в консоль в виде ``ERROR processing {name}: {e}``; обработка остальных
    конфигураций при этом продолжается.

    Returns:
        None
    """
    for cfg_path in CONFIGS:
        name = Path(cfg_path).stem
        print(f"\n{'='*50}")
        print(f"STARTING: {name}")

        config = load_config(cfg_path)
        params = _build_params(name)

        start_time = time.time()
        try:
            batch = asyncio.run(run(params, config))
            elapsed = time.time() - start_time
            print("result:")
            print(f"  success: {batch.success_count}")
            print(f"  failed: {batch.failed_count}")
            print(f"  errors: {len(batch.errors)}")
            print(f"  time: {elapsed:.2f}s")
        except Exception as e:
            print(f"ERROR processing {name}: {e}")


if __name__ == "__main__":
    main()