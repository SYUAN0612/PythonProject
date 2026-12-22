"""拼搭进度相册核心状态机与照片会话管理。"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from typing import Callable, List, Optional

import cv2
import numpy as np

from app.scene_change import has_scene_changed

ChangeDetectorFn = Callable[[np.ndarray, np.ndarray], bool]


class SessionState(str, Enum):
    """拍摄会话运行阶段。"""

    IDLE = "idle"
    CAPTURING_BASELINE = "capturing_baseline"
    WAITING_HAND_ENTER = "waiting_hand_enter"
    WAITING_HAND_LEAVE = "waiting_hand_leave"


@dataclass(frozen=True)
class PhotoRecord:
    """已保存照片的元数据。"""

    index: int
    path: Path
    captured_at: str


@dataclass(frozen=True)
class StepResult:
    """处理单帧后返回给界面或 CLI 的状态摘要。"""

    state: SessionState
    status_text: str
    detail_text: str
    event: Optional[str] = None  # None | "saved" | "skipped" | "read_error" | "save_error"
    saved_photo: Optional[PhotoRecord] = None
    countdown_remaining: Optional[float] = None


def save_bgr_image(path: Path, frame_bgr: np.ndarray, quality: int = 95) -> bool:
    """将 BGR 图像保存为 JPG，兼容 Windows 中文路径。"""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(
            ".jpg",
            frame_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
        )
        if not ok:
            return False
        temp = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
        temp_path = Path(temp.name)
        try:
            with temp:
                temp.write(encoded.tobytes())
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
        return True
    except (OSError, cv2.error):
        return False


def load_bgr_image(path: Path) -> Optional[np.ndarray]:
    """读取本地图像为 OpenCV BGR 数组，兼容 Windows 中文路径。"""
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


class RecordingSession:
    """单次记录会话的状态机与自动编号存图控制器。"""

    def __init__(
        self,
        albums_root: Path,
        *,
        baseline_stable_seconds: float = 1.0,
        hand_leave_stable_seconds: float = 1.0,
        result_banner_seconds: float = 1.8,
        change_detector: ChangeDetectorFn = has_scene_changed,
    ) -> None:
        self.albums_root = Path(albums_root)
        self.baseline_stable_seconds = baseline_stable_seconds
        self.hand_leave_stable_seconds = hand_leave_stable_seconds
        self.result_banner_seconds = result_banner_seconds
        self.change_detector = change_detector

        self.state: SessionState = SessionState.IDLE
        self.session_dir: Optional[Path] = None
        self.photos: List[PhotoRecord] = []

        self._baseline_frame: Optional[np.ndarray] = None
        self._no_hand_since: Optional[float] = None
        self._banner_text: Optional[str] = None
        self._banner_until: float = 0.0

    def start(self, session_name: Optional[str] = None) -> Path:
        """开始新一轮记录，创建本次记录专属文件夹。"""
        self.albums_root.mkdir(parents=True, exist_ok=True)
        name = session_name or datetime.now().strftime("session_%Y%m%d_%H%M%S")
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("相册名只能包含单个目录名。")
        candidate = self.albums_root / name
        suffix = 1
        while True:
            try:
                candidate.mkdir()
                break
            except FileExistsError:
                candidate = self.albums_root / f"{name}_{suffix:02d}"
                suffix += 1
        self.session_dir = candidate
        self.photos = []
        self._baseline_frame = None
        self._no_hand_since = None
        self._banner_text = None
        self._banner_until = 0.0
        self.state = SessionState.CAPTURING_BASELINE
        return self.session_dir

    def stop(self) -> None:
        """停止记录，保留已拍照片与文件夹。"""
        self.state = SessionState.IDLE
        self._no_hand_since = None
        self._banner_text = None
        self._banner_until = 0.0

    def handle_read_failure(self, now: Optional[float] = None) -> StepResult:
        """读帧失败时取消本轮计时并提示，等待下一次有效画面重新判断。"""
        self._no_hand_since = None
        return StepResult(
            state=self.state,
            status_text="读取画面失败，已取消本轮计时",
            detail_text="正在等待摄像头恢复有效画面...",
            event="read_error",
        )

    def _save_next_photo(self, frame_bgr: np.ndarray) -> Optional[PhotoRecord]:
        """按 001.jpg、002.jpg 顺序保存照片；失败返回 None。"""
        if self.session_dir is None:
            return None
        next_index = len(self.photos) + 1
        photo_path = self.session_dir / f"{next_index:03d}.jpg"
        if not save_bgr_image(photo_path, frame_bgr):
            return None
        record = PhotoRecord(
            index=next_index,
            path=photo_path,
            captured_at=datetime.now().strftime("%H:%M:%S"),
        )
        self.photos.append(record)
        return record

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        hand_count: int,
        now: Optional[float] = None,
    ) -> StepResult:
        """推进一帧状态机逻辑。"""
        if now is None:
            now = time.monotonic()

        if self.state == SessionState.IDLE:
            return StepResult(
                state=self.state,
                status_text="已停止",
                detail_text=f"共保存 {len(self.photos)} 张照片",
            )

        # 阶段 1：开始记录 -> 连续约 1 秒无手时保存第一张底图
        if self.state == SessionState.CAPTURING_BASELINE:
            if hand_count > 0:
                self._no_hand_since = None
                return StepResult(
                    state=self.state,
                    status_text="等待手离开",
                    detail_text=f"准备拍摄底图：请先移开手（当前检测到 {hand_count} 只手）",
                )

            if self._no_hand_since is None:
                self._no_hand_since = now

            elapsed = now - self._no_hand_since
            remaining = max(0.0, self.baseline_stable_seconds - elapsed)
            if elapsed >= self.baseline_stable_seconds:
                record = self._save_next_photo(frame_bgr)
                self._no_hand_since = None
                if record is None:
                    return StepResult(
                        state=self.state,
                        status_text="保存失败，请检查磁盘权限",
                        detail_text="底图保存失败，将重新尝试",
                        event="save_error",
                    )
                self._baseline_frame = frame_bgr.copy()
                self.state = SessionState.WAITING_HAND_ENTER
                self._banner_text = "已保存"
                self._banner_until = now + self.result_banner_seconds
                return StepResult(
                    state=self.state,
                    status_text="已保存",
                    detail_text=f"已保存底图 {record.path.name}，等待手进入",
                    event="saved",
                    saved_photo=record,
                )

            return StepResult(
                state=self.state,
                status_text="准备拍摄底图",
                detail_text=f"画面无手，{remaining:.1f} 秒后保存第一张底图",
                countdown_remaining=remaining,
            )

        # 阶段 2：等待操作 -> 等到画面里检测出至少一只手才开始新一轮
        if self.state == SessionState.WAITING_HAND_ENTER:
            if hand_count >= 1:
                self.state = SessionState.WAITING_HAND_LEAVE
                self._no_hand_since = None
                self._banner_text = None
                self._banner_until = 0.0
                return StepResult(
                    state=self.state,
                    status_text="等待手离开",
                    detail_text=f"检测到 {hand_count} 只手正在操作",
                )

            if self._banner_text is not None and now < self._banner_until:
                return StepResult(
                    state=self.state,
                    status_text=self._banner_text,
                    detail_text="等待手进入开始下一轮操作",
                )

            self._banner_text = None
            return StepResult(
                state=self.state,
                status_text="等待手进入",
                detail_text=f"已记录 {len(self.photos)} 张，无人操作时持续等待",
            )

        # 阶段 3：等待手离开 -> 只要有手就继续等；最后一只手离开后计时满约 1 秒再判断
        if self.state == SessionState.WAITING_HAND_LEAVE:
            if hand_count >= 1:
                self._no_hand_since = None
                return StepResult(
                    state=self.state,
                    status_text="等待手离开",
                    detail_text=f"当前仍有 {hand_count} 只手在画面中",
                )

            if self._no_hand_since is None:
                self._no_hand_since = now

            elapsed = now - self._no_hand_since
            remaining = max(0.0, self.hand_leave_stable_seconds - elapsed)
            if elapsed < self.hand_leave_stable_seconds:
                return StepResult(
                    state=self.state,
                    status_text="等待手离开",
                    detail_text=f"手已离开，稳定倒计时 {remaining:.1f} 秒（期间返手将清零重计）",
                    countdown_remaining=remaining,
                )

            # 阶段 4：判断是否存照（每轮只判断一次）
            self._no_hand_since = None
            changed = (
                True
                if self._baseline_frame is None
                else bool(self.change_detector(self._baseline_frame, frame_bgr))
            )

            if changed:
                record = self._save_next_photo(frame_bgr)
                if record is None:
                    self.state = SessionState.WAITING_HAND_ENTER
                    return StepResult(
                        state=self.state,
                        status_text="保存失败，请检查磁盘权限",
                        detail_text="沿用上一张作为对比基准，等待手进入",
                        event="save_error",
                    )
                # 保存成功后才更新对比基准
                self._baseline_frame = frame_bgr.copy()
                self.state = SessionState.WAITING_HAND_ENTER
                self._banner_text = "已保存"
                self._banner_until = now + self.result_banner_seconds
                return StepResult(
                    state=self.state,
                    status_text="已保存",
                    detail_text=f"已保存 {record.path.name}，等待手进入",
                    event="saved",
                    saved_photo=record,
                )

            # 无明显变化：跳过本轮，继续沿用原基准
            self.state = SessionState.WAITING_HAND_ENTER
            self._banner_text = "桌面无明显变化，已跳过"
            self._banner_until = now + self.result_banner_seconds
            return StepResult(
                state=self.state,
                status_text="桌面无明显变化，已跳过",
                detail_text=f"照片数量保持 {len(self.photos)} 张，等待手进入",
                event="skipped",
            )

        return StepResult(
            state=self.state,
            status_text="未知状态",
            detail_text="",
        )
