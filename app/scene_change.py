"""桌面变化判断模块。

提供双方约定的核心接口：
    has_scene_changed(previous_frame, current_frame) -> bool
"""

from dataclasses import dataclass, replace
from typing import Callable, Tuple

import cv2
import numpy as np

from app.config import AppConfig

_DEFAULT_CONFIG = AppConfig()


def with_sensitivity(config: AppConfig, level: str) -> AppConfig:
    """标准档保留实际传入的配置，小件和抗干扰档只调整面积门槛。"""
    if level == "精细":
        return replace(config, changed_area_ratio_threshold=0.0012)
    if level == "稳健":
        return replace(config, changed_area_ratio_threshold=0.012)
    if level != "标准":
        raise ValueError("请选择精细、标准或稳健")
    return config


@dataclass(frozen=True)
class SceneChangeMetrics:
    """单次对比的详细指标，便于阈值调优与日志调试。"""

    changed: bool
    changed_ratio: float
    mean_luma_shift: float
    changed_pixels: int
    total_pixels: int


def _prepare_color(
    frame: np.ndarray,
    size: Tuple[int, int],
    blur_kernel_size: int,
) -> np.ndarray:
    """保留亮度与色度，避免灰度接近的两种颜色互相抵消。"""
    resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    image = cv2.cvtColor(resized, cv2.COLOR_BGR2YCrCb)
    if blur_kernel_size >= 3 and blur_kernel_size % 2 == 1:
        image = cv2.GaussianBlur(image, (blur_kernel_size, blur_kernel_size), 0)
    return image


def analyze_scene_change(
    previous_frame: np.ndarray,
    current_frame: np.ndarray,
    *,
    compare_size: Tuple[int, int] = (
        _DEFAULT_CONFIG.compare_width,
        _DEFAULT_CONFIG.compare_height,
    ),
    blur_kernel_size: int = _DEFAULT_CONFIG.blur_kernel_size,
    pixel_diff_threshold: int = _DEFAULT_CONFIG.pixel_diff_threshold,
    changed_area_ratio_threshold: float = _DEFAULT_CONFIG.changed_area_ratio_threshold,
    max_global_luma_compensation: float = _DEFAULT_CONFIG.max_global_luma_compensation,
    chroma_diff_threshold: int = _DEFAULT_CONFIG.chroma_diff_threshold,
) -> SceneChangeMetrics:
    """比较两帧 OpenCV BGR 图像并返回变化判定与统计指标。

    处理步骤：
    先以多数背景像素的亮度变化估计曝光漂移，再合并亮度和色度差异。
    开运算滤掉零散噪点，最后根据剩余变化面积判定是否保存。
    """
    if previous_frame is None or current_frame is None:
        raise ValueError("previous_frame 和 current_frame 均不能为空")

    previous = _prepare_color(previous_frame, compare_size, blur_kernel_size)
    current = _prepare_color(current_frame, compare_size, blur_kernel_size)
    delta = current.astype(np.int16) - previous.astype(np.int16)
    luma = delta[:, :, 0]
    shift = np.clip(np.median(luma), -max_global_luma_compensation, max_global_luma_compensation)
    light_changed = np.abs(luma - shift) > pixel_diff_threshold
    color_changed = np.max(np.abs(delta[:, :, 1:]), axis=2) > chroma_diff_threshold
    binary = (light_changed | color_changed).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    changed_pixels = int(np.count_nonzero(cleaned))
    total_pixels = int(cleaned.size)
    changed_ratio = changed_pixels / total_pixels if total_pixels > 0 else 0.0
    changed = changed_ratio >= changed_area_ratio_threshold

    return SceneChangeMetrics(
        changed=changed,
        changed_ratio=changed_ratio,
        mean_luma_shift=float(np.mean(luma)),
        changed_pixels=changed_pixels,
        total_pixels=total_pixels,
    )


def build_scene_change_detector(
    config: AppConfig,
) -> Callable[[np.ndarray, np.ndarray], bool]:
    """根据 AppConfig 构造桌面变化判断函数，使配置参数在主程序中生效。"""
    compare_size = (config.compare_width, config.compare_height)

    def _detector(previous_frame: np.ndarray, current_frame: np.ndarray) -> bool:
        metrics = analyze_scene_change(
            previous_frame,
            current_frame,
            compare_size=compare_size,
            blur_kernel_size=config.blur_kernel_size,
            pixel_diff_threshold=config.pixel_diff_threshold,
            changed_area_ratio_threshold=config.changed_area_ratio_threshold,
            max_global_luma_compensation=config.max_global_luma_compensation,
            chroma_diff_threshold=config.chroma_diff_threshold,
        )
        return metrics.changed

    return _detector


def has_scene_changed(previous_frame: np.ndarray, current_frame: np.ndarray) -> bool:
    """约定的桌面变化判断接口。

    参数：
        previous_frame: 上一张已保存照片对应的原始 OpenCV BGR 图像。
        current_frame: 当前待判断的原始 OpenCV BGR 图像。

    返回：
        True 表示桌面发生明显变化，应当保存；False 表示无明显变化，跳过本轮。
    """
    metrics = analyze_scene_change(previous_frame, current_frame)
    return metrics.changed
