"""Детектор YOLO (ultralytics) с поддержкой карты классов, прогрева и
отладочного сравнения чистого и состязательного кадров."""
from __future__ import annotations

import asyncio

import cv2
import numpy as np

from src.detectors._device import resolve_device
from src.domain.coco import COCO_ID_TO_NAME
from src.domain.models import Detection, DetectorOutput


class YoloDetector:
    """Детектор YOLO на основе ``ultralytics.YOLO``.

    Инференс выполняется в отдельном потоке через ``asyncio.to_thread``.
    Поддерживает переопределение ``imgsz``, фильтр целевых классов и
    преобразование входного формата (BGR/RGB, float/uint8).

    Attributes:
        name: Идентификатор детектора (``"yolo"``).
        class_map: Карта ``COCO ID -> имя класса`` (по умолчанию).
        weights: Путь/имя весов YOLO.
        device: Устройство (``"auto"``, ``"cpu"``, ``"cuda:0"`` и т.п.).
        conf: Порог confidence.
        iou: Порог IoU для NMS внутри ultralytics.
    """

    name = "yolo"
    class_map = COCO_ID_TO_NAME

    def __init__(
        self,
        weights: str,
        device: str = "auto",
        conf: float = 0.25,
        iou: float = 0.5,
        class_map: dict[int, str] | None = None,
        imgsz: int | None = None,          # None → берётся из весов (обычно 640)
        input_color: str = "bgr",          # "bgr" | "rgb" — что подаёт вызывающий код
        target_classes: set[int] | None = None,  # фильтр классов на инференсе (ускорение)
    ):
        """Инициализирует детектор.

        Args:
            weights: Путь/имя весов YOLO.
            device: Устройство (``"auto"``, ``"cpu"``, ``"cuda:0"`` и т.п.).
            conf: Порог confidence.
            iou: Порог IoU для NMS.
            class_map: Необязательная карта ``{COCO ID: целевое имя класса}``.
                Если задана, детекции классов, отсутствующих в карте,
                отбрасываются, а их имена добавляются в ``_excluded``.
                Для класса ``"car"`` принудительно выставляется ``class_id=2``.
            imgsz: Размер входного изображения. Если ``None``, берётся из
                весов (``model.overrides["imgsz"]``), иначе 640.
            input_color: Ожидаемый формат входного кадра: ``"bgr"`` или ``"rgb"``.
                Если ``"rgb"``, кадр конвертируется в BGR перед инференсом.
            target_classes: Необязательное множество ID классов для фильтрации
                на инференсе (передаётся в ``predict(classes=...)``).

        Raises:
            ValueError: Если ``input_color`` не ``"bgr"`` и не ``"rgb"``.
        """
        self.weights = weights
        self.device = device
        self.conf = conf
        self.iou = iou
        self._map = class_map
        self._excluded: set[str] = set()
        self._model = None

        self._imgsz_override = imgsz
        self._imgsz: int = 640            # фактический, выставится в load()
        self._input_color = input_color.lower()
        if self._input_color not in ("bgr", "rgb"):
            raise ValueError(f"input_color must be 'bgr' or 'rgb', got {input_color!r}")
        self._target_classes = sorted(target_classes) if target_classes else None

    # ──────────────────────────────────────────────────────────────────
    # Lifecycle
    # ──────────────────────────────────────────────────────────────────
    async def load(self) -> None:
        """Загружает модель YOLO, переносит на устройство и фиксирует ``imgsz``.

        Приоритет определения ``imgsz``: явный аргумент конструктора →
        ``model.overrides["imgsz"]`` → 640.
        """
        from ultralytics import YOLO

        self._model = await asyncio.to_thread(YOLO, self.weights)
        self.device = resolve_device(self.device)
        self._model.to(self.device)

        # Фиксируем imgsz: приоритет — явный аргумент, иначе из весов, иначе 640
        if self._imgsz_override is not None:
            self._imgsz = int(self._imgsz_override)
        else:
            self._imgsz = int(self._model.overrides.get("imgsz", 640))

    async def warmup(self) -> None:
        """Выполняет прогрев модели на пустом (чёрном) кадре размера ``imgsz``.

        Если модель не загружена, метод ничего не делает.
        """
        if self._model is None:
            return
        dummy = np.zeros((self._imgsz, self._imgsz, 3), dtype=np.uint8)
        await asyncio.to_thread(
            self._model.predict,
            dummy,
            conf=self.conf,
            iou=self.iou,
            imgsz=self._imgsz,
            device=self.device,
            verbose=False,
        )

    # ──────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────
    def _prepare_frame(self, frame: np.ndarray) -> np.ndarray:
        """Приводит кадр к формату, ожидаемому ultralytics (BGR uint8 HWC).

        - Если ``dtype`` не ``uint8``: для float-массивов предполагается
          диапазон ``[0, 1]``, выполняется масштабирование в ``[0, 255]``;
          для остальных — приведение к ``uint8``.
        - Если ``input_color == "rgb"`` и кадр 3-канальный, выполняется
          конвертация RGB -> BGR.
        - Возвращает C-непрерывный массив (``np.ascontiguousarray``).

        Args:
            frame: Входной кадр.

        Returns:
            Подготовленный кадр BGR uint8.
        """
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0.0, 1.0) if frame.dtype.kind == "f" else frame
            frame = (frame * 255.0).clip(0, 255).astype(np.uint8) \
                if frame.dtype.kind == "f" else frame.astype(np.uint8)

        if frame.ndim == 3 and frame.shape[2] == 3 and self._input_color == "rgb":
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        return np.ascontiguousarray(frame)

    # ──────────────────────────────────────────────────────────────────
    # Inference
    # ──────────────────────────────────────────────────────────────────
    async def detect(self, frame: np.ndarray, frame_idx: int) -> DetectorOutput:
        """Выполняет инференс на кадре.

        Args:
            frame: Кадр (BGR или RGB — в зависимости от ``input_color``).
            frame_idx: Индекс кадра (не используется, передан для совместимости).

        Returns:
            :class:`DetectorOutput` с детекциями.

        Raises:
            RuntimeError: Если :meth:`load` не был вызван.
        """
        if self._model is None:
            raise RuntimeError("YoloDetector.load() must be awaited before detect()")

        frame = self._prepare_frame(frame)

        predict_kwargs = dict(
            conf=self.conf,
            iou=self.iou,
            imgsz=self._imgsz,
            device=self.device,
            verbose=False,
        )
        if self._target_classes is not None:
            predict_kwargs["classes"] = self._target_classes

        results = await asyncio.to_thread(
            self._model.predict, frame, **predict_kwargs
        )

        detections: list[Detection] = []
        if not results:
            return DetectorOutput(detections=detections)

        r = results[0]
        boxes = getattr(r, "boxes", None)
        if boxes is None:
            return DetectorOutput(detections=detections)

        names = getattr(self._model, "names", None) or COCO_ID_TO_NAME
        for b in boxes:
            xyxy = b.xyxy[0].tolist()
            cls_id = int(b.cls[0].item())
            score = float(b.conf[0].item())
            native_name = names.get(cls_id, str(cls_id))

            if self._map:
                target = self._map.get(cls_id)
                if target is None:
                    self._excluded.add(native_name)
                    continue
                cls_name = target
                if cls_name == "car":
                    cls_id = 2
            else:
                cls_name = native_name

            detections.append(
                Detection(
                    bbox=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                    score=score,
                    class_id=cls_id,
                    class_name=cls_name,
                )
            )
        return DetectorOutput(detections=detections)

    # ──────────────────────────────────────────────────────────────────
    # Debug: сравнение clean vs adv на одном кадре
    # ──────────────────────────────────────────────────────────────────
    async def debug_compare(
        self,
        clean: np.ndarray,
        adv: np.ndarray,
        label: str = "",
    ) -> dict:
        """Сравнивает детекции на чистом и состязательном кадрах.

        Полезно для проверки, что состязательное возмущение сохранилось
        после кодека/ресайза.

        Args:
            clean: Чистый кадр.
            adv: Состязательный (модифицированный) кадр.
            label: Произвольная метка для результата.

        Returns:
            Словарь со статистикой:
                - ``label`` — переданная метка;
                - ``clean_boxes`` / ``adv_boxes`` — число детекций;
                - ``suppressed`` — разница ``clean_boxes - adv_boxes``;
                - ``clean_mean_conf`` / ``adv_mean_conf`` — средние confidence;
                - ``conf_drop_pct`` — процент падения среднего confidence
                  (0.0, если у чистого кадра нет детекций).
        """
        clean_out = await self.detect(clean, frame_idx=-1)
        adv_out = await self.detect(adv, frame_idx=-1)

        def _stats(out: DetectorOutput) -> tuple[int, float]:
            if not out.detections:
                return 0, 0.0
            scores = [d.score for d in out.detections]
            return len(scores), float(np.mean(scores))

        nc, mc = _stats(clean_out)
        na, ma = _stats(adv_out)
        return {
            "label": label,
            "clean_boxes": nc,
            "adv_boxes": na,
            "suppressed": nc - na,
            "clean_mean_conf": round(mc, 4),
            "adv_mean_conf": round(ma, 4),
            "conf_drop_pct": round((1 - ma / max(mc, 1e-8)) * 100, 2) if mc > 0 else 0.0,
        }