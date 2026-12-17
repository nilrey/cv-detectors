"""Составной (каскадный) детектор: сегментатор ROI + внутренний детектор.

Сначала сегментатор находит области интереса (ROI) на полном кадре,
затем внутренний детектор применяется к каждому вырезанному ROI.
Координаты детекций внутреннего детектора пересчитываются в систему
координат исходного кадра.
"""
from __future__ import annotations

import numpy as np

from src.domain.models import Detection, DetectorOutput


class CascadeDetector:
    """Каскадный детектор из сегментатора и внутреннего детектора.

    Attributes:
        name: Идентификатор детектора (``"cascade"``).
        segmenter: Детектор-сегментатор, возвращающий ROI (например, детектор
            людей/объектов, задающих области поиска).
        inner: Внутренний детектор, применяемый к каждому ROI.
        roi_padding: Отступ (в пикселях), добавляемый к каждому ROI.
        min_roi_area: Минимальная площадь ROI (в пикселях²); ROI меньшей
            площади отбрасываются.
        class_map: Карта классов внутреннего детектора (``getattr(inner, "class_map", {})``).
    """

    name = "cascade"

    def __init__(
        self,
        segmenter,
        inner,
        roi_padding: int = 8,
        min_roi_area: int = 64,
    ):
        """Инициализирует каскадный детектор.

        Args:
            segmenter: Сегментатор ROI (должен поддерживать ``load``,
                ``warmup``, ``detect``).
            inner: Внутренний детектор (должен поддерживать ``load``,
                ``warmup``, ``detect``).
            roi_padding: Отступ от границ ROI в пикселях.
            min_roi_area: Минимальная площадь ROI в пикселях².
        """
        self.segmenter = segmenter
        self.inner = inner
        self.roi_padding = roi_padding
        self.min_roi_area = min_roi_area
        self.class_map = getattr(inner, "class_map", {})

    async def load(self) -> None:
        """Загружает веса сегментатора и внутреннего детектора."""
        await self.segmenter.load()
        await self.inner.load()

    async def warmup(self) -> None:
        """Выполняет прогрев сегментатора и внутреннего детектора."""
        await self.segmenter.warmup()
        await self.inner.warmup()

    async def detect(self, frame: np.ndarray, frame_idx: int) -> DetectorOutput:
        """Выполняет каскадную детекцию на кадре.

        Этапы:
            1. Запускает сегментатор на полном кадре.
            2. Для каждой детекции сегментатора вычисляет площадь; отбрасывает
               ROI меньше ``min_roi_area``.
            3. Расширяет ROI на ``roi_padding`` с обрезкой по границам кадра.
            4. Для каждого ROI вырезает кроп и запускает внутренний детектор.
            5. Пересчитывает координаты детекций внутреннего детектора в
               систему координат исходного кадра.

        Args:
            frame: Кадр в формате BGR (``numpy.ndarray``).
            frame_idx: Индекс кадра (передаётся во вложенные детекторы).

        Returns:
            :class:`DetectorOutput` с детекциями в координатах исходного кадра
            и ``aux={"rois": [...]}`` со списком использованных ROI.
        """
        seg_out = await self.segmenter.detect(frame, frame_idx)
        rois: list[tuple[float, float, float, float]] = []
        h, w = frame.shape[:2]
        for det in seg_out.detections:
            x1, y1, x2, y2 = det.bbox
            area = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))
            if area < self.min_roi_area:
                continue
            rx1 = max(0, int(x1) - self.roi_padding)
            ry1 = max(0, int(y1) - self.roi_padding)
            rx2 = min(w, int(x2) + self.roi_padding)
            ry2 = min(h, int(y2) + self.roi_padding)
            if rx2 <= rx1 or ry2 <= ry1:
                continue
            rois.append((float(rx1), float(ry1), float(rx2), float(ry2)))

        detections: list[Detection] = []
        for roi in rois:
            rx1, ry1, rx2, ry2 = (int(v) for v in roi)
            crop = frame[ry1:ry2, rx1:rx2]
            if crop.size == 0:
                continue
            inner_out = await self.inner.detect(crop, frame_idx)
            for det in inner_out.detections:
                x1, y1, x2, y2 = det.bbox
                detections.append(
                    Detection(
                        bbox=(x1 + rx1, y1 + ry1, x2 + rx1, y2 + ry1),
                        score=det.score,
                        class_id=det.class_id,
                        class_name=det.class_name,
                    )
                )
        return DetectorOutput(detections=detections, aux={"rois": rois})