Пайплайн обработки видео: детекция объектов, трекинг, оценка качества относительно эталонной разметки, визуализация и логирование (включая ClearML).

# CV pipeline template

Единый шаблон для проектов детекции и трекинга на видео.

## Назначение

Унифицирует домен, детекторы, трекеры, вывод и логирование. Покрывает сценарии:
DETR + BoT-SORT, YOLO + ClearML, DeepLab + YOLO + IoU, а также каскады вида U-Net + YOLO.

## Структура

- `configs/` - yaml-конфиги (`default.yaml`, `cascade.yaml`).
- `src/config/` - pydantic-схемы и загрузчик.
- `src/domain/` - модели данных и константа COCO.
- `src/detectors/` - протокол и адаптеры (yolo, detr, cascade).
- `src/trackers/` - протокол и реализации (iou, botsort, yolo_track).
- `src/io/` - чтение/запись видео, json/jsonl.
- `src/logging/` - локальный логгер и ClearML.
- `src/pipeline/` - оркестратор `run` и отрисовка.
- `src/api/` - задел HTTP API.
- `src/factories.py` - сборка компонентов по конфигу.
- `main.py` - точка входа.
- `tests/` - smoke-тест.

## Добавить детектор

1. Создать класс в `src/detectors/<name>.py` с атрибутами `name`, `class_map` и методами `load`, `warmup`, `detect`.
2. Возвращать `DetectorOutput(detections=..., aux=...)`.
3. Зарегистрировать в `factories._build_single_detector`.

## Добавить трекер

1. Создать класс в `src/trackers/<name>.py` с методами `update(detections, frame, frame_idx)` и `reset()`.
2. Зарегистрировать в `factories.build_tracker`.


## Возможности

- **Детекция** — YOLO (ultralytics), DETR и RT-DETR (HuggingFace transformers), каскадный детектор (ROI-сегментатор + внутренний детектор).
- **Трекинг** — IoU-трекер, BoT-SORT (boxmot, с опциональным ReID), YOLO-track.
- **Пакетная обработка** — запуск пайплайна по набору конфигураций (`main_multy.py`).
- **Оценка качества** — сопоставление детекций с эталоном по IoU, метрики и отчёты, синхронизация разметки.
- **Визуализация** — отрисовка bbox/треков/ROI на кадрах, запись MP4, плеер по JSONL-результатам.
- **Логирование** — локальный JSONL-логгер и интеграция с ClearML.
- **Извлечение кадров** — экспорт всех кадров видео с опциональной записью пустых label-файлов.
- **Конфигурация** — YAML + Pydantic-схемы, рантайм-переопределения параметров.

---

## Структура проекта

```
.
├── extract_frames.py          # Извлечение кадров из видео
├── frame_parser.py            # Выбор объектов детекции на 1 кадре
├── main.py                    # Точка входа пайплайна
├── main_multy.py              # Пакетный запуск по набору конфигураций
├── make_map.py                # Вспомогательные утилиты (карта классов и пр.)
├── player.py                  # Плеер/рендер результатов по JSONL
├── player_old.py              # Предыдущая версия плеера
├── report_reference_clearml.py# Отчёт по эталону в ClearML
├── upload_sync_data.py        # Синхронизация разметки с эталоном + заливка в ClearML
├── docs/                      # Sphinx-документация
├── scripts/                   # Вспомогательные скрипты (классы, синк, отчёты)
│   ├── list_classes_resdetr.py
│   ├── list_classes_rtdetr.py
│   ├── report_clearml.py
│   └── sync_dets.py
├── src/
│   ├── factories.py           # Фабрики детекторов и трекеров
│   ├── api/                   # Задел HTTP API (schemas, app)
│   ├── config/                # Загрузчик и Pydantic-схемы конфигурации
│   ├── detectors/             # YOLO, DETR, RT-DETR, Cascade + base
│   ├── domain/                # Доменные модели (Detection, Track, FrameResult…)
│   ├── eval/                  # Загрузка эталона, матчинг по IoU, метрики, отчёты
│   ├── io/                    # VideoReader/Writer, JsonWriter
│   ├── logging/               # LocalLogger, ClearMLLogger
│   ├── pipeline/              # runner (асинхронный), drawing
│   └── trackers/              # IoU, BoT-SORT, YOLO-track
└── tests/
    └── test_smoke.py
```

---

## Установка

```bash
git clone <repo-url>
cd cv-pipeline
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Опциональные зависимости:
- `ultralytics` — для YOLO-детектора и YOLO-трекера
- `transformers` + `torch` — для DETR / RT-DETR
- `boxmot` — для BoT-SORT
- `clearml` — для логирования в ClearML

---

## Быстрый старт

### 1. Конфигурация

Создайте YAML-конфиг (см. `src/config/schema.py` — `AppConfig`):

```yaml
detector:
  name: yolo
  params:
    weights: yolov8n.pt
    conf: 0.25
tracker:
  name: iou
input:
  source: /path/to/video.mp4
output:
  dir: ./runs
```


## Запуск

```bash
pip install -r requirements.txt
python main.py
```

## Запуск выбранной модели

перечень моделей с их конфигами в папке ./configs 

запустить соответствющую модель в main.py, указав конфиг файл модели. Пример:

```bash
config_path = str(Path("configs/rtdetr_r18vd.yaml"))
```

## Синхронизация jsonl от модели с эталоном

```bash
python -m scripts.sync_dets
```

## Залить полученные синхронизированные json в ClearML
```bash
python -m scripts.report_clearml
```


```bash
python main.py --config configs/my.yaml
```

Пакетный запуск по набору конфигураций:

```bash
python main_multy.py
```

### 3. Извлечение кадров

```bash
python extract_frames.py --video /path/to/video.mp4 --out ./frames --name video1
```

### 4. Визуализация результатов

```bash
python player.py --json results.jsonl --video video.mp4 --out out.mp4
```

---

## Архитектура

Пайплайн построен вокруг абстракций `Detector` и `Tracker` (см. `src/detectors/base.py`, `src/trackers/base.py`). Фабрики (`src/factories.py`) собирают конкретные реализации по имени из конфигурации.

Поток обработки одного видео (`src/pipeline/runner.py::_process_video`):

1. `VideoReader` читает кадры покадрово.
2. `Detector.detect(frame)` → список `Detection`.
3. `Tracker.update(...)` → треки.
4. Формируется `FrameResult`.
5. Логгеры (`LocalLogger`, `ClearMLLogger`) получают события `on_frame`.
6. `JsonWriter` пишет результаты, `VideoWriter` — визуализацию.
7. По завершении — `on_video_end`, `finalize`.

Доменные модели — в `src/domain/models.py`: `Detection`, `Track`, `DetectorOutput`, `FrameResult`, `VideoResult`, `BatchResult`.

---

## Оценка качества

Модуль `src/eval` реализует сопоставление детекций с эталонной разметкой:

- `loaders.py` — загрузка эталона (`load_ref`) и итерация по детекциям (`iter_dets`).
- `match.py` — матчинг по IoU (`iou`, `match_frame`).
- `metrics.py` — агрегация метрик (`summarize`).
- `report.py` — построение отчётов (`build_track_metrics`, `build_stats`, `render_bars`).
- `sync.py` — синхронизация эталона и детекций (`sync`).

Запуск синхронизации:

```bash
python scripts/sync_dets.py ...
python upload_sync_data.py
```

Отчёт по эталону в ClearML:

```bash
python report_reference_clearml.py
```

---

## Логирование

- **LocalLogger** (`src/logging/local.py`) — пишет события пайплайна в JSONL.
- **ClearMLLogger** (`src/logging/clearml.py`) — отправляет метрики и артефакты в ClearML.

Оба реализуют единый интерфейс `Logger` (`src/logging/base.py`): `on_video_start`, `on_frame`, `on_video_end`, `on_batch_end`, `finalize`, `reset`.

---

## Документация

Sphinx-документация собирается из `docs/conf.py`:

```bash
cd docs && make html
```

---

## Тесты

```bash
pytest tests/
```

В репозитории есть базовый smoke-тест `test_iou_tracker_basic` в `tests/test_smoke.py`.

---

## Вспомогательные скрипты

| Скрипт | Назначение |
|---|---|
| `scripts/list_classes_resdetr.py` | Вывод классов ResDETR |
| `scripts/list_classes_rtdetr.py` | Вывод классов RT-DETR |
| `scripts/report_clearml.py` | Отчёт в ClearML |
| `scripts/sync_dets.py` | Синхронизация детекций с логом |
| `frame_parser.py` | Парсинг JSONL с детекциями по номеру кадра |
| `make_map.py` | Построение карты классов с исключениями |

---

## Roadmap

- [ ] Реализация HTTP API (`src/api/app.py` — пока пустой задел, схемы в `schemas.py`).
- [ ] Расширение набора метрик качества.
- [ ] Поддержка дополнительных детекторов и трекеров через фабрики.