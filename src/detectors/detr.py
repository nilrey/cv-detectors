"""Детектор DETR (HuggingFace ``transformers``) с постобработкой NMS."""
from __future__ import annotations

import asyncio

import numpy as np

from src.detectors._device import resolve_device
from src.domain.coco import COCO_ID_TO_NAME
from src.domain.models import Detection, DetectorOutput


class DetrDetector:
    """Детектор DETR на основе ``DetrForObjectDetection``.

    Инференс выполняется в отдельном потоке через ``asyncio.to_thread``.
    После постобработки модели применяется NMS с ``iou_threshold=0.5``.

    Attributes:
        name: Идентификатор детектора (``"detr"``).
        class_map: Карта соответствия ``COCO ID -> имя класса`` (по умолчанию).
        weights: Имя/путь предобученных весов.
        device: Устройство (``"auto"``, ``"cpu"``, ``"cuda:0"`` и т.п.);
            после :meth:`load` заменяется на разрешённое значение.
        threshold: Порог confidence для постобработки.
    """

    name = "detr"
    class_map = COCO_ID_TO_NAME

    def __init__(
        self,
        weights: str = "facebook/detr-resnet-50",
        device: str = "auto",
        threshold: float = 0.5,
        class_map: dict[int, str] | None = None,
    ):
        """Инициализирует детектор.

        Args:
            weights: Имя/путь предобученных весов (HuggingFace hub ID или
                локальный путь).
            device: Устройство (``"auto"``, ``"cpu"``, ``"cuda:0"`` и т.п.).
            threshold: Порог confidence.
            class_map: Необязательная карта ``{COCO ID: целевое имя класса}``.
                Если задана, детекции классов, отсутствующих в карте,
                отбрасываются, а их имена добавляются в ``_excluded``.
        """
        self.weights = weights
        self.device = device
        self.threshold = threshold
        self._map = class_map
        self._excluded: set[str] = set()
        self._processor = None
        self._model = None

    async def load(self) -> None:
        """Загружает процессор и модель DETR, переносит на устройство и
        переводит в режим ``eval``."""
        from transformers import DetrForObjectDetection, DetrImageProcessor

        self.device = resolve_device(self.device)
        self._processor = DetrImageProcessor.from_pretrained(self.weights)
        self._model = DetrForObjectDetection.from_pretrained(self.weights)
        self._model.to(self.device)
        self._model.eval()

    async def warmup(self) -> None:
        """Прогрев модели. В текущей реализации ничего не делает."""
        return

    def _infer(self, frame: np.ndarray) -> DetectorOutput:
        """Синхронный инференс на одном кадре.

        Преобразует кадр BGR -> RGB, запускает модель, выполняет
        постобработку с порогом ``threshold`` и NMS (IoU 0.5).

        Args:
            frame: Кадр в формате BGR.

        Returns:
            :class:`DetectorOutput` с детекциями.
        """
        import torch
        from PIL import Image
        from torchvision.ops import nms

        image = Image.fromarray(frame[:, :, ::-1])
        inputs = self._processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs)
        target_sizes = torch.tensor([image.size[::-1]], device=self.device)
        results = self._processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=self.threshold
        )[0]

        boxes = results["boxes"]
        scores = results["scores"]
        labels = results["labels"]

        keep = nms(boxes, scores, iou_threshold=0.5)

        detections: list[Detection] = []
        for idx in keep:
            score = scores[idx]
            label = labels[idx]
            box = boxes[idx]

            cls_id = int(label.item())
            native_name = COCO_ID_TO_NAME.get(cls_id, str(cls_id))

            if self._map:
                target = self._map.get(cls_id)
                if target is None:
                    self._excluded.add(native_name)
                    continue
                cls_name = target
            else:
                cls_name = native_name

            detections.append(
                Detection(
                    bbox=tuple(float(x) for x in box.tolist()),
                    score=float(score.item()),
                    class_id=cls_id,
                    class_name=cls_name,
                )
            )
        return DetectorOutput(detections=detections)

    async def detect(self, frame: np.ndarray, frame_idx: int) -> DetectorOutput:
        """Асинхронно выполняет инференс на кадре.

        Args:
            frame: Кадр в формате BGR.
            frame_idx: Индекс кадра (не используется, передан для совместимости).

        Returns:
            :class:`DetectorOutput` с детекциями.
        """
        return await asyncio.to_thread(self._infer, frame)