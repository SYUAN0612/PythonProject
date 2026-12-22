"""全局默认配置与路径定义。"""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
DEFAULT_ALBUMS_DIR = PROJECT_ROOT / "albums"

MODEL_DOWNLOAD_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


@dataclass(frozen=True)
class AppConfig:
    """运行参数配置。"""

    camera_index: int = 0
    camera_width: int = 960
    camera_height: int = 540
    model_path: Path = DEFAULT_MODEL_PATH
    albums_dir: Path = DEFAULT_ALBUMS_DIR

    # MediaPipe Hand Landmarker 参数
    max_num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # 状态机计时参数（秒）
    baseline_stable_seconds: float = 1.0
    hand_leave_stable_seconds: float = 1.0
    result_banner_seconds: float = 1.8

    # 桌面变化判断参数
    compare_width: int = 320
    compare_height: int = 240
    blur_kernel_size: int = 5
    pixel_diff_threshold: int = 25
    changed_area_ratio_threshold: float = 0.0035
    max_global_luma_compensation: float = 42.0
    chroma_diff_threshold: int = 20

    # UI 刷新间隔（毫秒）
    ui_poll_interval_ms: int = 33
