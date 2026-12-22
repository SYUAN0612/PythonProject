"""按照片编号读取相册，并将拼搭过程导出为循环播放的 GIF。"""

from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageOps

from app.session_manager import PhotoRecord


def read_album(folder: Path) -> list[PhotoRecord]:
    """兼容旧相册的 001.jpg 命名，超过 999 张也按数字排序。"""
    paths = [
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() == ".jpg" and path.stem.isdecimal()
    ]
    paths.sort(key=lambda path: (int(path.stem), path.name))
    if not paths:
        raise ValueError("请选中包含 001.jpg 等编号照片的相册文件夹。")
    photos = []
    for index, path in enumerate(paths, 1):
        captured_at = datetime.fromtimestamp(path.stat().st_mtime).strftime("%H:%M:%S")
        photos.append(PhotoRecord(index, path, captured_at))
    return photos


def _gif_frame(path: Path, size: tuple[int, int]) -> Image.Image:
    try:
        with Image.open(path) as source:
            source.draft("RGB", size)
            image = ImageOps.pad(source.convert("RGB"), size, color="#F3F1EB")
            return image.quantize(colors=256, dither=Image.Dither.NONE)
    except OSError as exc:
        raise OSError(f"无法读取 {path.name}，请检查原图。") from exc


def export_gif(photos: list[PhotoRecord], destination: Path) -> Path:
    """导出当前相册。最后一帧停留更久，写完后再替换目标文件。"""
    if len(photos) < 2:
        raise ValueError("请至少拍摄两张照片。")
    if destination.suffix.lower() != ".gif":
        raise ValueError("导出文件名应以 .gif 结尾。")
    # 长相册适当缩小画面，限制编码时保留的像素总量。
    max_pixels = 60_000_000 // len(photos)
    with Image.open(photos[0].path) as first:
        width, height = first.size
    scale = min(1, 800 / max(width, height), (max_pixels / (width * height)) ** 0.5)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    frames = (_gif_frame(photo.path, size) for photo in photos)
    with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        next(frames).save(
            temp_path,
            format="GIF",
            save_all=True,
            append_images=frames,
            loop=0,
            duration=[550] * (len(photos) - 1) + [1600],
            optimize=False,
        )
        temp_path.replace(destination)
        return destination
    finally:
        temp_path.unlink(missing_ok=True)
