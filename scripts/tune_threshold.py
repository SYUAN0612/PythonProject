"""桌面变化判断阈值调优脚本。

用法示例：
    python scripts/tune_threshold.py prev.jpg curr.jpg
    python scripts/tune_threshold.py prev.jpg curr.jpg --pixel-thresh 25 --area-ratio 0.012
"""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import AppConfig
from app.scene_change import analyze_scene_change
from app.session_manager import load_bgr_image


def main() -> None:
    cfg = AppConfig()
    parser = argparse.ArgumentParser(description="对比两张桌面照片并输出变化像素占比，辅助调优阈值")
    parser.add_argument("previous", type=Path, help="上一张已保存照片路径")
    parser.add_argument("current", type=Path, help="当前待判断照片路径")
    parser.add_argument("--pixel-thresh", type=int, default=cfg.pixel_diff_threshold, help="单像素灰度差分阈值")
    parser.add_argument("--area-ratio", type=float, default=cfg.changed_area_ratio_threshold, help="变化像素占比阈值")
    parser.add_argument("--chroma-thresh", type=int, default=cfg.chroma_diff_threshold, help="单像素色度差分阈值")
    args = parser.parse_args()

    prev = load_bgr_image(args.previous)
    curr = load_bgr_image(args.current)
    if prev is None or curr is None:
        print("错误：无法读取输入图片，请检查路径。")
        sys.exit(1)

    metrics = analyze_scene_change(
        prev,
        curr,
        pixel_diff_threshold=args.pixel_thresh,
        chroma_diff_threshold=args.chroma_thresh,
        changed_area_ratio_threshold=args.area_ratio,
    )
    verdict = "有明显变化 -> 保存 (True)" if metrics.changed else "无明显变化 -> 跳过 (False)"
    print(f"判定结果：{verdict}")
    print(f"变化像素占比：{metrics.changed_ratio * 100:.3f}% ({metrics.changed_pixels}/{metrics.total_pixels})")
    print(f"整体亮度偏移：{metrics.mean_luma_shift:+.2f}")


if __name__ == "__main__":
    main()
