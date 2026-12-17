cv-pipeline
===========

Документация проекта обработки видео: детекция, трекинг, отрисовка
и логирование результатов.

.. toctree::
   :maxdepth: 2
   :caption: Содержание:

   api/main
   api/config
   api/pipeline
   api/io
   api/logging
   api/domain
   api/detectors
   api/trackers
   api/factories

Обзор архитектуры
-----------------

Пайплайн организован следующим образом:

1. **Конфигурация** (:mod:`src.config`) — загрузка и валидация YAML
   через Pydantic-схемы :class:`src.config.schema.AppConfig` и
   :class:`src.config.schema.RuntimeParams`.
2. **Раннер** (:mod:`src.pipeline.runner`) — оркестрация: создание
   директорий, сборка детектора и трекера через :mod:`src.factories`,
   покадровая обработка, вызов логгеров и писателей.
3. **Детекторы** (:mod:`src.detectors`) — YOLO, DETR, RT-DETR и
   каскадный детектор.
4. **Трекеры** (:mod:`src.trackers`) — IoU-трекер и BoT-SORT.
5. **Доменные модели** (:mod:`src.domain`) — :class:`Detection`,
   :class:`Track`, :class:`FrameResult`, :class:`VideoResult`,
   :class:`BatchResult`, справочники COCO.
6. **I/O** (:mod:`src.io`) — чтение/запись видео, запись JSON/JSONL.
7. **Логирование** (:mod:`src.logging`) — локальный JSONL-логгер и
   логгер ClearML.
8. **Отрисовка** (:mod:`src.pipeline.drawing`) — нанесение bbox/ROI/подписей.
9. **Точка входа** (:mod:`main_multy`) — пакетный запуск по списку конфигураций.