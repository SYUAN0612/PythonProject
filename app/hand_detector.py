"""基于 MediaPipe Hand Landmarker 的手部检测封装。"""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

from app.config import MODEL_DOWNLOAD_URL

# MediaPipe 21 个手部关键点的骨架连线关系，用于预览叠加绘制
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass(frozen=True)
class HandDetectionResult:
    """单帧手部检测结果。"""

    hand_count: int
    hand_landmarks: List[List[Tuple[float, float]]]


class HandDetector:
    """MediaPipe Hand Landmarker 封装（最多检测两只手）。"""

    def __init__(
        self,
        model_path: Path,
        *,
        num_hands: int = 2,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"未找到手部检测模型文件：{model_path}\n"
                f"请从官方地址下载并放到该位置：{MODEL_DOWNLOAD_URL}"
            )

        # 使用 model_asset_buffer 读取字节流，避免 Windows 中文路径下 C++ 层打开文件失败
        model_bytes = model_path.read_bytes()
        base_options = mp_python.BaseOptions(model_asset_buffer=model_bytes)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_hand_presence_confidence=min_hand_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms: int = -1

    def detect(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> HandDetectionResult:
        """检测单帧 BGR 图像中的手部（最多返回配置上限只手）。"""
        if timestamp_ms is None:
            timestamp_ms = int(time.monotonic() * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        landmarks_list: List[List[Tuple[float, float]]] = []
        if detection.hand_landmarks:
            for hand in detection.hand_landmarks:
                landmarks_list.append([(lm.x, lm.y) for lm in hand])

        return HandDetectionResult(
            hand_count=len(landmarks_list),
            hand_landmarks=landmarks_list,
        )

    @staticmethod
    def draw_landmarks(
        frame_bgr: np.ndarray,
        result: HandDetectionResult,
    ) -> np.ndarray:
        """在副本上绘制手部关键点与骨架，绝不修改原始帧。"""
        annotated = frame_bgr.copy()
        if result.hand_count == 0:
            return annotated

        height, width = annotated.shape[:2]
        for hand in result.hand_landmarks:
            points = [
                (int(round(x * width)), int(round(y * height)))
                for x, y in hand
            ]
            for start_idx, end_idx in HAND_CONNECTIONS:
                if start_idx < len(points) and end_idx < len(points):
                    cv2.line(annotated, points[start_idx], points[end_idx], (60, 220, 120), 2)
            for pt in points:
                cv2.circle(annotated, pt, 3, (0, 165, 255), -1)
        return annotated

    def close(self) -> None:
        """释放 MediaPipe 资源。"""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
