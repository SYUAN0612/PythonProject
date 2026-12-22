"""拼搭进度相册桌面应用入口。"""

import argparse
from pathlib import Path

from app.config import AppConfig, DEFAULT_ALBUMS_DIR, DEFAULT_MODEL_PATH
from app.gui import parse_camera_index, run_gui


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="拼搭进度相册（基于 MediaPipe + OpenCV + Tkinter）")
    parser.add_argument("--camera", type=str, default="0", help="摄像头编号（默认 0，范围 0~10）")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="hand_landmarker.task 模型路径")
    parser.add_argument("--albums-dir", type=Path, default=DEFAULT_ALBUMS_DIR, help="相册保存根目录")
    args = parser.parse_args()
    try:
        args.camera = parse_camera_index(args.camera)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main() -> None:
    args = parse_args()
    config = AppConfig(
        camera_index=args.camera,
        model_path=args.model,
        albums_dir=args.albums_dir,
    )
    run_gui(config)


if __name__ == "__main__":
    main()
