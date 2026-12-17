## extract_frames.py — 
- def extract_frames(video_path: str, output_dir: str, video_name: str, write_empty_labels: bool=True, jpeg_quality: int=92) Извлекает все кадры из видео и сохраняет в структуре,
- def main() 

## frame_parser.py — Парсер JSONL-файла с детекциями/треками.
- def parse_args() 
- def load_frame_objects(path, frame_idx) Читает jsonl, возвращает список объектов для нужного frame_idx.
- def main() 

## main.py — 
- def _build_params(config_path: str) 
- def main() 

## main_multy.py — 
- def _build_params(name: str) 
- def main() 

## make_map.py — 
- def is_excluded(name, patterns) 

## player.py — 
- def load_jsonl(path: str | Path) 
- def _color(match: str) 
- def _label(o: dict) 
- def _safe_bbox(bbox, w, h) 
- def draw_objects(frame, objects, ref_ids, trk_ids, matches) 
- def draw_frame_idx(frame, idx: int) Рисует номер кадра белым шрифтом в левом нижнем углу.
- def main(json_path, video_path, output_path, ref_ids, trk_ids, matches) 
- def _out_name(matches, trk_ids) 

## report_reference_clearml.py — 
- def _load_ref(path: str | Path) 
- def _build_reference_metrics(ref: dict) 
- def main() 

## upload_sync_data.py — Cинхронизация разметки с эталоном и автоматическая заливка в ClearML
- def _run(cmd: list[str]) 
- def main() 

## scripts\__init__.py — 

## scripts\list_classes_resdetr.py — 
- def main() 

## scripts\list_classes_rtdetr.py — 
- def main() 

## scripts\report_clearml.py — 
- def main() 

## scripts\sync_dets.py — 
- def _log_path(det_path: str) 
- def _read_log_meta(log_path: Path) 
- def main() 

## src\__init__.py — 

## src\factories.py — 
- def _build_single_detector(name: str, params: dict) 
- def build_detector(config: AppConfig, params: RuntimeParams) 
- def build_tracker(config: AppConfig, params: RuntimeParams) 

## src\api\__init__.py — 

## src\api\app.py — Пустой задел HTTP API. Логика будет добавлена позже.

## src\api\schemas.py — 
- class ClearMLRequest: 
- class RuntimeRequest: 
- class VideoSummary: 
- class BatchResponse: 

## src\config\__init__.py — 

## src\config\loader.py — 
- def load_config(path: str | Path) 

## src\config\schema.py — 
- class DetectorConfig: 
- class TrackerConfig: 
- class InputConfig: 
- class OutputConfig: 
- class ClearMLLoggingConfig: 
- class LoggingConfig: 
- class DrawingConfig: 
- class PipelineConfig: 
- class AppConfig: 
- class ClearMLRuntime: 
- class RuntimeParams: 

## src\detectors\__init__.py — 

## src\detectors\_device.py — 
- def resolve_device(requested: str) Резолвит 'auto' и проверяет доступность CUDA.

## src\detectors\base.py — 
- class Detector: load, warmup, detect

## src\detectors\cascade.py — 
- class CascadeDetector: __init__, load, warmup, detect

## src\detectors\detr.py — 
- class DetrDetector: __init__, load, warmup, _infer, detect

## src\detectors\rtdetr.py — 
- class RtDetrDetector: __init__, load, warmup, _infer, detect

## src\detectors\yolo.py — 
- class YoloDetector: __init__, load, warmup, _prepare_frame, detect, debug_compare

## src\domain\__init__.py — 

## src\domain\coco.py — 

## src\domain\models.py — 
- class Detection: 
- class Track: 
- class DetectorOutput: 
- class FrameResult: 
- class VideoResult: 
- class BatchResult: 

## src\eval\__init__.py — 

## src\eval\loaders.py — 
- def _xywh_to_xyxy(b: list[float]) 
- def _xyxy(b: list[float]) 
- def load_ref(path: str | Path) 
- def iter_dets(path: str | Path) 

## src\eval\match.py — 
- def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) 
- def match_frame(frame_idx: int, dets: list[DetObj], refs: list[RefObj], iou_thr: float) 

## src\eval\metrics.py — 
- def _hist(vals: list[float]) 
- def summarize(objs: Iterable[MatchedObj]) 

## src\eval\report.py — 
- def _read_sync_rows(path) 
- def build_track_metrics(ref_path, sync_path) 
- def _read_sync(path: str | Path) 
- def _conf_idx(score: float) 
- def build_stats(sync_path: str | Path) 
- def render_bars(stats: dict, out_dir: str | Path) 

## src\eval\sync.py — 
- def _group_dets(dets: list[DetObj]) 
- def _group_refs(refs: list[RefObj]) 
- def _obj_to_dict(o) 
- def sync(ref_path: str | Path, det_path: str | Path, out_dir: str | Path) 

## src\eval\types.py — 
- class RefObj: 
- class DetObj: 
- class MatchedObj: 

## src\io\__init__.py — 

## src\io\json_writer.py — 
- def _frame_to_dict(fr: FrameResult) 
- def _video_to_dict(vr: VideoResult) 
- class JsonWriter: __init__, on_video_start, on_frame, on_video_end, finalize, reset

## src\io\video_reader.py — 
- class VideoMeta: 
- class VideoReader: __init__, open, frames, close, __enter__, __exit__

## src\io\video_writer.py — 
- class VideoWriter: __init__, write, close, on_video_start, on_frame, on_video_end, finalize, reset

## src\logging\__init__.py — 

## src\logging\base.py — 
- class Logger: on_video_start, on_frame, on_video_end, on_batch_end, finalize, reset

## src\logging\clearml.py — 
- class ClearMLLogger: __init__, on_video_start, on_frame, on_video_end, on_batch_end, finalize, reset

## src\logging\local.py — 
- class LocalLogger: __init__, _emit, start_video, event, error, on_video_start, on_frame, on_video_end, on_batch_end, finalize, reset

## src\pipeline\__init__.py — 

## src\pipeline\drawing.py — 
- def _color(cfg: DrawingConfig, key: str) 
- def _pick_color(cfg: DrawingConfig, cls_name: str) 
- def draw_frame(frame: np.ndarray, fr: FrameResult, cfg: DrawingConfig) 
- def _draw_track(frame: np.ndarray, track: Track, bbox_color: tuple[int, int, int], cfg: DrawingConfig) 

## src\pipeline\runner.py — 
- def _log(msg: str) 
- def _apply_runtime(detector, tracker, params: RuntimeParams) 
- def _make_run_dirs(config: AppConfig) 
- def _process_video(source: str, params: RuntimeParams, config: AppConfig, detector, tracker, loggers: list, video_dir: Path, json_dir: Path) 
- def run(params: RuntimeParams, config: AppConfig) 

## src\trackers\__init__.py — 

## src\trackers\base.py — 
- class Tracker: update, reset

## src\trackers\botsort.py — 
- class BotSortTracker: __init__, _build, _ensure, reset, update

## src\trackers\iou.py — 
- def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) 
- class IouTracker: __init__, reset, update

## src\trackers\yolo_track.py — 
- class YoloTrackTracker: __init__, reset, update

## tests\__init__.py — 

## tests\test_smoke.py — 
- def test_iou_tracker_basic() 
