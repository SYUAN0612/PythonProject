"""覆盖《拼搭进度相册开发任务书》联合验收项与核心模块的自动化测试。"""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from app.config import AppConfig, DEFAULT_MODEL_PATH
from app.gui import ProgressAlbumApp, parse_camera_index
from app.hand_detector import HandDetector
from app.scene_change import analyze_scene_change, build_scene_change_detector, has_scene_changed
from app.session_manager import RecordingSession, SessionState


def make_table_frame(
    seed: int = 42,
    brightness_shift: int = 0,
    rects=(),
) -> np.ndarray:
    """生成带轻微桌面纹理的模拟摄像头 BGR 画面。"""
    rng = np.random.default_rng(seed)
    base = np.full((480, 640, 3), 210, dtype=np.int16)
    noise = rng.integers(-4, 5, size=(480, 640, 3), dtype=np.int16)
    img = np.clip(base + noise + brightness_shift, 0, 255).astype(np.uint8)
    for (x1, y1, x2, y2, color) in rects:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    return img


class TestSceneChange(unittest.TestCase):
    """测试 has_scene_changed 接口对三类典型操作与光线波动的区分能力。"""

    def test_place_one_piece_triggers_change(self) -> None:
        empty = make_table_frame(seed=1)
        with_wall = make_table_frame(seed=2, rects=[(180, 180, 360, 340, (60, 110, 220))])
        self.assertTrue(has_scene_changed(empty, with_wall))

    def test_move_one_piece_triggers_change(self) -> None:
        pos_a = make_table_frame(seed=1, rects=[(120, 160, 240, 280, (50, 180, 70))])
        pos_b = make_table_frame(seed=2, rects=[(320, 160, 440, 280, (50, 180, 70))])
        self.assertTrue(has_scene_changed(pos_a, pos_b))

    def test_point_only_and_slight_lighting_change_skipped(self) -> None:
        wall = make_table_frame(seed=1, rects=[(180, 180, 360, 340, (60, 110, 220))])
        # 只指一下后撤手，桌面本身无变化，但有轻微传感器噪点和整体光线波动(+8)
        same_with_light = make_table_frame(
            seed=99,
            brightness_shift=8,
            rects=[(180, 180, 360, 340, (60, 110, 220))],
        )
        metrics = analyze_scene_change(wall, same_with_light)
        self.assertFalse(metrics.changed, f"轻微光线波动不应误判：{metrics}")
        self.assertFalse(has_scene_changed(wall, same_with_light))


class TestRecordingSessionAcceptance(unittest.TestCase):
    """覆盖任务书第二页的 5 项联合验收场景及读帧失败恢复。"""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.albums_root = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_acceptance_1_and_2_baseline_add_piece_and_point_only(self) -> None:
        """验收 1 & 2：空桌底图 -> 放彩纸新增 1 张 -> 手一直在外不变 -> 只指一下跳过。"""
        session = RecordingSession(self.albums_root)
        session_dir = session.start("demo_house")

        empty_desk = make_table_frame(seed=10)
        wall_desk = make_table_frame(seed=11, rects=[(180, 180, 380, 340, (50, 90, 210))])
        wall_same = make_table_frame(seed=12, brightness_shift=5, rects=[(180, 180, 380, 340, (50, 90, 210))])

        # 1) 连续 1 秒无手保存底图 001.jpg
        res0 = session.process_frame(empty_desk, hand_count=0, now=0.0)
        self.assertEqual(len(session.photos), 0)
        res1 = session.process_frame(empty_desk, hand_count=0, now=1.05)
        self.assertEqual(res1.event, "saved")
        self.assertEqual(res1.status_text, "已保存")
        self.assertEqual(len(session.photos), 1)
        self.assertEqual(session.photos[0].path.name, "001.jpg")
        self.assertTrue((session_dir / "001.jpg").is_file())

        # 手一直在画面外，照片数量保持不变，横幅结束后提示「等待手进入」
        res_idle = session.process_frame(empty_desk, hand_count=0, now=5.0)
        self.assertEqual(res_idle.status_text, "等待手进入")
        self.assertEqual(len(session.photos), 1)

        # 2) 放一块彩纸并撤手 -> 新增 002.jpg
        res_enter = session.process_frame(wall_desk, hand_count=1, now=6.0)
        self.assertEqual(res_enter.state, SessionState.WAITING_HAND_LEAVE)
        self.assertEqual(res_enter.status_text, "等待手离开")

        session.process_frame(wall_desk, hand_count=0, now=7.0)
        res_save2 = session.process_frame(wall_desk, hand_count=0, now=8.05)
        self.assertEqual(res_save2.event, "saved")
        self.assertEqual(res_save2.status_text, "已保存")
        self.assertEqual(len(session.photos), 2)
        self.assertEqual(session.photos[1].path.name, "002.jpg")

        # 3) 只伸手指一下，再撤手 -> 提示「桌面无明显变化，已跳过」，数量仍为 2
        session.process_frame(wall_same, hand_count=1, now=10.0)
        session.process_frame(wall_same, hand_count=0, now=10.5)
        res_skip = session.process_frame(wall_same, hand_count=0, now=11.6)
        self.assertEqual(res_skip.event, "skipped")
        self.assertEqual(res_skip.status_text, "桌面无明显变化，已跳过")
        self.assertEqual(len(session.photos), 2)

    def test_acceptance_3_and_4_two_hands_and_reenter_within_1s(self) -> None:
        """验收 3 & 4：一只手撤开另一只仍在画面继续等；撤手不足 1 秒返手则清零重计。"""
        session = RecordingSession(self.albums_root)
        session.start("multi_hand")

        empty_desk = make_table_frame(seed=1)
        changed_desk = make_table_frame(seed=2, rects=[(100, 100, 300, 300, (200, 60, 60))])

        # 拍摄底图
        session.process_frame(empty_desk, hand_count=0, now=0.0)
        session.process_frame(empty_desk, hand_count=0, now=1.1)
        self.assertEqual(len(session.photos), 1)

        # 两只手进入 -> 一只手离开（仍剩 1 只）-> 持续等待
        session.process_frame(changed_desk, hand_count=2, now=2.0)
        res_one_left = session.process_frame(changed_desk, hand_count=1, now=3.5)
        self.assertEqual(res_one_left.state, SessionState.WAITING_HAND_LEAVE)
        self.assertEqual(len(session.photos), 1)

        # 最后一只手离开，但 0.6 秒后再次伸手 -> 清零重计
        session.process_frame(changed_desk, hand_count=0, now=4.0)
        session.process_frame(changed_desk, hand_count=0, now=4.6)
        self.assertEqual(len(session.photos), 1)
        session.process_frame(changed_desk, hand_count=1, now=4.7)

        # 再次撤手后仅过 0.8 秒 -> 仍不应触发判断
        session.process_frame(changed_desk, hand_count=0, now=5.0)
        session.process_frame(changed_desk, hand_count=0, now=5.8)
        self.assertEqual(len(session.photos), 1)

        # 满 1 秒后触发判断并保存 002.jpg
        res_saved = session.process_frame(changed_desk, hand_count=0, now=6.05)
        self.assertEqual(res_saved.event, "saved")
        self.assertEqual(len(session.photos), 2)
        self.assertEqual(session.photos[1].path.name, "002.jpg")

    def test_acceptance_5_stop_and_read_failure_reset(self) -> None:
        """验收 5 & 异常流程：读帧失败取消本轮计时；停止后不再生成新照片且保留文件。"""
        session = RecordingSession(self.albums_root)
        session_dir = session.start("stop_test")

        empty_desk = make_table_frame(seed=1)
        changed_desk = make_table_frame(seed=2, rects=[(200, 120, 420, 320, (40, 160, 220))])

        # 拍底图
        session.process_frame(empty_desk, hand_count=0, now=0.0)
        session.process_frame(empty_desk, hand_count=0, now=1.1)
        self.assertEqual(len(session.photos), 1)

        # 手进入后离开 0.7 秒，发生读帧失败 -> 取消本轮计时
        session.process_frame(changed_desk, hand_count=1, now=2.0)
        session.process_frame(changed_desk, hand_count=0, now=3.0)
        session.process_frame(changed_desk, hand_count=0, now=3.7)
        err = session.handle_read_failure(now=3.8)
        self.assertEqual(err.event, "read_error")

        # 恢复后 0.5 秒不应立即拍照（因为计时已清零）
        session.process_frame(changed_desk, hand_count=0, now=4.0)
        session.process_frame(changed_desk, hand_count=0, now=4.5)
        self.assertEqual(len(session.photos), 1)

        # 重新计满 1 秒后拍照
        res = session.process_frame(changed_desk, hand_count=0, now=5.05)
        self.assertEqual(res.event, "saved")
        self.assertEqual(len(session.photos), 2)

        # 停止后不再生成新照片，且目录中的照片编号与相册一致
        session.stop()
        session.process_frame(empty_desk, hand_count=1, now=6.0)
        session.process_frame(empty_desk, hand_count=0, now=7.5)
        self.assertEqual(len(session.photos), 2)
        saved_files = sorted(p.name for p in session_dir.glob("*.jpg"))
        self.assertEqual(saved_files, ["001.jpg", "002.jpg"])


class TestMediaPipeHandDetector(unittest.TestCase):
    """验证 MediaPipe Hand Landmarker 模型加载与空画面推理（0 只手）。"""

    def test_load_model_and_detect_zero_hands(self) -> None:
        self.assertTrue(DEFAULT_MODEL_PATH.is_file(), f"缺少模型文件：{DEFAULT_MODEL_PATH}")
        empty_desk = make_table_frame(seed=7)
        with HandDetector(DEFAULT_MODEL_PATH, num_hands=2) as detector:
            result = detector.detect(empty_desk, timestamp_ms=100)
            self.assertEqual(result.hand_count, 0)


class TestConfigAndValidation(unittest.TestCase):
    """验证 AppConfig 变化参数接入、摄像头编号校验及相册目录异常处理。"""

    def test_config_thresholds_wired_into_detector(self) -> None:
        empty = make_table_frame(seed=1)
        small_piece = make_table_frame(seed=2, rects=[(200, 200, 320, 300, (60, 110, 220))])

        sensitive_cfg = AppConfig(changed_area_ratio_threshold=0.005)
        strict_cfg = AppConfig(changed_area_ratio_threshold=0.50)

        self.assertTrue(build_scene_change_detector(sensitive_cfg)(empty, small_piece))
        self.assertFalse(build_scene_change_detector(strict_cfg)(empty, small_piece))

    def test_camera_index_validation(self) -> None:
        self.assertEqual(parse_camera_index("0"), 0)
        self.assertEqual(parse_camera_index(" 2 "), 2)
        for bad in ("", "   ", "-1", "abc", "1.5", "99"):
            with self.assertRaises(ValueError):
                parse_camera_index(bad)

    def test_gui_rejects_invalid_camera_index_without_crashing(self) -> None:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        try:
            app = ProgressAlbumApp(root)
            app._camera_index_var.set("abc")
            with mock.patch("app.gui.messagebox.showerror") as mock_err:
                app.start_recording()
                self.assertFalse(app._is_recording)
                self.assertEqual(app._status_var.get(), "摄像头编号输入无效")
                mock_err.assert_called_once()
        finally:
            app._on_close()

    def test_gui_handles_album_dir_creation_failure_and_releases_resources(self) -> None:
        import tkinter as tk

        with tempfile.TemporaryDirectory() as tmp:
            # 用一个普通文件充当 albums_dir，触发 mkdir OSError
            blocker_file = Path(tmp) / "not_a_dir"
            blocker_file.write_text("occupied", encoding="utf-8")

            root = tk.Tk()
            root.withdraw()
            fake_cap = mock.MagicMock()
            fake_detector = mock.MagicMock()
            try:
                cfg = AppConfig(albums_dir=blocker_file)
                app = ProgressAlbumApp(root, config=cfg)
                with (
                    mock.patch("app.gui.open_camera", return_value=fake_cap),
                    mock.patch("app.gui.HandDetector", return_value=fake_detector),
                    mock.patch("app.gui.messagebox.showerror") as mock_err,
                ):
                    app.start_recording()
                    self.assertFalse(app._is_recording)
                    fake_cap.release.assert_called_once()
                    app._model_close_job.result(timeout=3)
                    fake_detector.close.assert_called_once()
                    mock_err.assert_called_once()
            finally:
                app._on_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
