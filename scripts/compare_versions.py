"""在固定合成样本上比较交接版和当前版。直接运行，无需摄像头。"""

from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import AppConfig
from app.scene_change import build_scene_change_detector, with_sensitivity


def original_detector(previous, current):
    """复现交接版的灰度差分、均值补偿和面积阈值，作为固定对照。"""
    def gray(frame):
        small = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)
        luma = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(luma, (5, 5), 0)

    a, b = gray(previous), gray(current)
    shift = float(np.clip(np.mean(b.astype(np.float32) - a.astype(np.float32)), -12, 12))
    corrected = np.clip(b.astype(np.float32) - shift, 0, 255).astype(np.uint8)
    diff = cv2.absdiff(a, corrected)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx((diff > 25).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    return np.count_nonzero(mask) / mask.size >= 0.012


def samples():
    desk = np.full((540, 960, 3), 210, np.uint8)

    def place(size, color, x=300):
        frame = desk.copy()
        frame[200:200 + size, x:x + size] = color
        return frame

    red = place(160, (0, 0, 255))
    for size in (32, 50, 70, 80):
        yield f"深色拼块 {size}×{size}", desk, place(size, 30), True
    yield "红色拼块 160×160", desk, red, True
    yield "黄色拼块 160×160", desk, place(160, (0, 255, 255)), True
    yield "红换绿，亮度接近", red, place(160, (0, 130, 0)), True
    yield "移动一块红色拼块", red, place(160, (0, 0, 255), 550), True
    yield "桌面保持原状", red, red.copy(), False
    rng = np.random.default_rng(42)
    noise = rng.integers(-4, 5, desk.shape, dtype=np.int16)
    yield "轻微传感器噪声", desk, (desk + noise).astype(np.uint8), False
    for shift in (8, 40):
        yield f"整体增亮 {shift}", desk, desk + shift, False
    shadow = desk.copy()
    shadow[30:250, 100:400] -= 50
    yield "局部阴影", desk, shadow, False


def main():
    detectors = {"交接版": original_detector}
    for level in ("标准", "精细", "稳健"):
        detectors[level] = build_scene_change_detector(with_sensitivity(AppConfig(), level))
    scores = dict.fromkeys(detectors, 0)
    cases = list(samples())
    print("场景", "预期", *detectors, sep="\t")
    for name, before, after, expected in cases:
        results = []
        for method, detector in detectors.items():
            result = detector(before, after)
            scores[method] += int(result == expected)
            results.append("保存" if result else "跳过")
        print(name, "保存" if expected else "跳过", *results, sep="\t")
    for name, score in scores.items():
        print(f"{name} 符合预期 {score}/{len(cases)}")


if __name__ == "__main__":
    main()
