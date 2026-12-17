"""Трекер BoT-SORT (на основе ``boxmot``) с опциональным ReID-энкодером."""
from __future__ import annotations

import asyncio

import numpy as np

from src.domain.models import Detection, Track


class BotSortTracker:
    """Трекер BoT-SORT.

    Реализация-обёртка над ``boxmot.create_tracker(spec="botsort", ...)``.
    Ленивая инициализация: трекер создаётся при первом вызове
    :meth:`update`. Поддерживает опциональный ReID-энкодер (параметр
    ``with_reid``), веса которого загружаются с диска.

    Attributes:
        name: Идентификатор трекера (``"botsort"``).
        params: Словарь параметров, переданных в конструктор.
    """

    name = "botsort"

    def __init__(self, **params):
        """Инициализирует трекер.

        Args:
            **params: Параметры BoT-SORT. Распознаваемые ключи алгоритма:
                ``track_high_thresh``, ``track_low_thresh``, ``new_track_thresh``,
                ``max_lost_frames``, ``match_thresh``, ``proximity_thresh``,
                ``appearance_thresh``, ``frame_rate``. Дополнительно:
                ``with_reid`` (bool, по умолчанию ``False``) и
                ``reid_weights`` (путь к весам ReID, по умолчанию
                ``weights/trackers/osnet_x0_25_msmt17.pt``).
        """
        self.params = params
        self._impl = None
        self._known: dict[int, Track] = {}

    def _build(self):
        """Создаёт реализацию трекера ``boxmot`` (синхронно).

        Если ``with_reid`` равно ``False``, создаётся трекер без ReID.
        Иначе загружается ReID-энкодер ``osnet-x0-25-msmt17`` с весами из
        ``reid_weights`` (файл должен существовать).

        Returns:
            Экземпляр трекера ``boxmot``.

        Raises:
            FileNotFoundError: Если ``with_reid=True`` и файл весов ReID
                не найден.
        """
        from boxmot import create_tracker, BotSortConfig
        from boxmot.reid import create_reid_encoder
        from pathlib import Path

        algo_keys = {
            "track_high_thresh", "track_low_thresh", "new_track_thresh",
            "max_lost_frames", "match_thresh", "proximity_thresh",
            "appearance_thresh", "frame_rate",
        }
        algo_params = {k: v for k, v in self.params.items() if k in algo_keys}
        config = BotSortConfig(**algo_params)

        with_reid = self.params.get("with_reid", False)
        if not with_reid:
            return create_tracker(spec="botsort", config=config, per_class=False)

        reid_path = Path(self.params.get("reid_weights", "weights/trackers/osnet_x0_25_msmt17.pt"))
        if not reid_path.exists():
            raise FileNotFoundError(f"ReID weights not found: {reid_path}")

        encoder = create_reid_encoder(
            "osnet-x0-25-msmt17",
            device="cpu",
            allow_download=False,
            options={"model_path": str(reid_path)},
        )

        return create_tracker(
            spec="botsort",
            config=config,
            reid=encoder,
            per_class=False,
        )

    async def _ensure(self) -> None:
        """Лениво инициализирует реализацию трекера при первом обращении."""
        if self._impl is None:
            self._impl = await asyncio.to_thread(self._build)

    def reset(self) -> None:
        """Сбрасывает состояние трекера (очищает реализацию и известные треки)."""
        self._impl = None
        self._known = {}

    async def update(
        self, detections: list[Detection], frame: np.ndarray, frame_idx: int
    ) -> list[Track]:
        """Обновляет трекер на кадре.

        Args:
            detections: Список детекций на кадре.
            frame: Кадр (передаётся в ``boxmot`` для ReID/визуальных признаков).
            frame_idx: Индекс кадра (не используется, передан для совместимости).

        Returns:
            Список :class:`Track` по активным трекам. ``class_name`` берётся
            из текущих детекций по ``class_id``, а при отсутствии — из
            последнего известного трека с тем же ``track_id``.
        """
        await self._ensure()
        if detections:
            arr = np.array(
                [[*d.bbox, d.score, float(d.class_id)] for d in detections], dtype=np.float32
            )
        else:
            arr = np.empty((0, 6), dtype=np.float32)

        det_cls_name = {d.class_id: d.class_name for d in detections}

        tracks = await asyncio.to_thread(self._impl.update, arr, frame)
        result: list[Track] = []
        for row in tracks:
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            tid = int(row[4])
            score = float(row[5]) if len(row) > 5 else 1.0
            cls_id = int(row[6]) if len(row) > 6 else 0
            prev = self._known.get(tid)
            class_name = det_cls_name.get(cls_id) or (prev.class_name if prev else str(cls_id))
            tr = Track(
                track_id=tid,
                bbox=(x1, y1, x2, y2),
                score=score,
                class_id=cls_id,
                class_name=class_name,
                is_detected=True,
            )
            self._known[tid] = tr
            result.append(tr)
        return result