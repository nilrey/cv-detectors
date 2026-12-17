import cv2
import os
import argparse
from pathlib import Path


def extract_frames(video_path: str,
                   output_dir: str,
                   video_name: str,
                   write_empty_labels: bool = True,
                   jpeg_quality: int = 92) -> None:
    """
    Извлекает все кадры из видео и сохраняет в структуре,
    совместимой с DATASET_ROOT в Evaluation_best_UAP.ipynb:

        <output_dir>/<video_name>/images/000000.jpg
        <output_dir>/<video_name>/labels/000000.txt   (пустые)

    :param video_path:         путь к .mp4
    :param output_dir:         корень датасета (например data/dataset)
    :param video_name:         имя папки видео (ключ в VIDEO_NAMES)
    :param write_empty_labels: создавать пустые .txt (нужно для строгих loader'ов)
    :param jpeg_quality:       качество JPEG (92 ≈ как у коллеги, ~0.5 МБ)
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Видео не найдено: {video_path}")

    img_dir = Path(output_dir) / video_name / "images"
    lbl_dir = Path(output_dir) / video_name / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    if write_empty_labels:
        lbl_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Не удалось открыть видео: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Видео       : {video_path}")
    print(f"Разрешение  : {width}x{height}")
    print(f"FPS         : {fps:.2f}")
    print(f"Всего кадров: {total_frames}")
    print(f"Куда пишем  : {img_dir}")
    if write_empty_labels:
        print(f"Пустые labels: {lbl_dir}")
    print("-" * 55)

    # фиксированно 6 цифр — как в My_Thesis_Dataset
    DIGITS = 6
    frame_idx = 0
    written = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        stem = f"{frame_idx:0{DIGITS}d}"
        out_img = img_dir / f"{stem}.jpg"
        ok = cv2.imwrite(str(out_img), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if not ok:
            print(f"[WARN] не записался {out_img}")
            frame_idx += 1
            continue

        if write_empty_labels:
            (lbl_dir / f"{stem}.txt").write_text("", encoding="utf-8")

        written += 1
        frame_idx += 1

        if frame_idx % 100 == 0:
            pct = (frame_idx / total_frames * 100) if total_frames else 0
            print(f"  {frame_idx}/{total_frames} ({pct:.1f}%)")

    cap.release()

    print("-" * 55)
    print(f"Готово: {written} кадров записано в {img_dir}")
    if write_empty_labels:
        n_lbl = len(list(lbl_dir.glob("*.txt")))
        print(f"        {n_lbl} пустых .txt в {lbl_dir}")

    # ── сохранём метаданные для Cell 1 (VIDEO_FRAME_COUNTS) ──
    import json
    meta_path = Path(output_dir) / "_video_frame_counts.json"
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    meta[video_name] = written
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"        VIDEO_FRAME_COUNTS → {meta_path}")
    print(f"        {json.dumps(meta, indent=2)}")


def main():
    parser = argparse.ArgumentParser(
        description="Извлечение кадров из видео → <video>/images/*.jpg + labels/*.txt"
    )
    VIDEO_NAME = "spb_gostiny_dvor_001"   # ← ключ, должен совпасть с VIDEO_NAMES
    parser.add_argument(
        "-v", "--video",
        default=f"data/input/{VIDEO_NAME}.mp4",
        help="Путь к видеофайлу"
    )
    parser.add_argument(
        "-o", "--output",
        default="data/dataset",       # ← корень датасета, не папка видео
        help="Корень датасета (создастся <output>/<video_name>/...)"
    )
    parser.add_argument(
        "-n", "--video-name",
        default=VIDEO_NAME,
        help="Имя папки видео (ключ в VIDEO_NAMES из Cell 1)"
    )
    parser.add_argument(
        "--no-labels", action="store_true",
        help="не создавать пустые labels/*.txt"
    )
    parser.add_argument(
        "--quality", type=int, default=92,
        help="JPEG quality (по умолчанию 92)"
    )
    args = parser.parse_args()

    extract_frames(
        args.video,
        args.output,
        args.video_name,
        write_empty_labels=not args.no_labels,
        jpeg_quality=args.quality,
    )


if __name__ == "__main__":
    main()