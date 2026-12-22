"""小件与颜色回归、相册读写及中断恢复。使用模拟摄像头和隐藏窗口。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from app.album import export_gif, read_album
from app.config import AppConfig
from app.gui import ProgressAlbumApp
from app.hand_detector import HandDetectionResult
from app.scene_change import build_scene_change_detector, has_scene_changed, with_sensitivity
from app.session_manager import RecordingSession, save_bgr_image


class ChangeTests(unittest.TestCase):
    def setUp(self):
        self.base = np.full((540, 960, 3), 210, np.uint8)

    def test_equal_luma_different_color(self):
        red, green = self.base.copy(), self.base.copy()
        red[200:360, 300:460] = (0, 0, 255)
        green[200:360, 300:460] = (0, 130, 0)
        self.assertTrue(has_scene_changed(red, green))

    def test_yellow_on_light_table(self):
        yellow = self.base.copy()
        yellow[200:360, 300:460] = (0, 255, 255)
        self.assertTrue(has_scene_changed(self.base, yellow))

    def test_exposure_compensation_preserves_small_piece(self):
        light = self.base + 40
        self.assertFalse(has_scene_changed(self.base, light))
        light[200:250, 300:350] = 30
        self.assertTrue(has_scene_changed(self.base, light))

    def test_sensitivity_levels(self):
        for level, expected in (("精细", [True, True]), ("标准", [False, True]), ("稳健", [False, False])):
            detector = build_scene_change_detector(with_sensitivity(AppConfig(), level))
            results = []
            for side in (32, 50):
                item = self.base.copy()
                item[200:200 + side, 300:300 + side] = 30
                results.append(detector(self.base, item))
            self.assertEqual(results, expected)


class AlbumTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name) / "测试相册"
        self.frame = np.full((180, 320, 3), 200, np.uint8)
        for number, level in ((1000, 210), (2, 80), (10, 130)):
            self.assertTrue(save_bgr_image(self.folder / f"{number:03d}.jpg", np.full_like(self.frame, level)))
        self.photos = read_album(self.folder)

    def test_numeric_order_and_gif(self):
        self.assertEqual([photo.path.stem for photo in self.photos], ["002", "010", "1000"])
        target = self.folder / "作品.gif"
        export_gif(self.photos, target)
        with Image.open(target) as image:
            self.assertEqual(image.n_frames, 3)
            self.assertEqual(image.info["loop"], 0)
            for i, gray in enumerate([80, 130, 210]):
                image.seek(i)
                self.assertEqual(image.convert("RGB").getpixel((10, 10)), (gray, gray, gray))
            self.assertEqual(image.info["duration"], 1600)

    def test_failed_export_keeps_previous_file(self):
        target = self.folder / "作品.gif"
        target.write_bytes(b"previous")
        self.photos[-1].path.unlink()
        with self.assertRaises(OSError):
            export_gif(self.photos, target)
        self.assertEqual(target.read_bytes(), b"previous")
        self.assertFalse(list(self.folder.glob("*.tmp")))

    def test_single_frame_rejected(self):
        with self.assertRaises(ValueError):
            export_gif(self.photos[:1], self.folder / "不能导出.gif")

    def test_failed_photo_write_does_not_update_reference(self):
        session = RecordingSession(self.folder, baseline_stable_seconds=0, hand_leave_stable_seconds=0)
        session.start()
        session.process_frame(self.frame, 0)
        changed = self.frame.copy()
        changed[15:100, 30:90] = 0
        session.process_frame(changed, 1)
        with patch("app.session_manager.save_bgr_image", return_value=False):
            self.assertEqual(session.process_frame(changed, 0).event, "save_error")
        session.process_frame(changed, 1)
        self.assertEqual(session.process_frame(changed, 0).saved_photo.path.name, "002.jpg")

    def test_review_and_export_controls(self):
        root = tk.Tk()
        root.withdraw()
        app = ProgressAlbumApp(root)
        self.addCleanup(app._on_close)
        app.load_album(self.folder)
        self.assertEqual(app._selected_photo_idx, 0)
        self.assertEqual(str(app._export_btn.cget("state")), "normal")
        app._next_btn.invoke()
        self.assertEqual(app._selected_photo_idx, 1)
        with self.assertRaises(ValueError):
            app.load_album(self.folder.parent)
        self.assertEqual(app._selected_photo_idx, 1)

    def test_model_failure_and_retry(self):
        root = tk.Tk()
        root.withdraw()
        app = ProgressAlbumApp(root, AppConfig(albums_dir=self.folder, baseline_stable_seconds=0))
        self.addCleanup(app._on_close)
        with (
            patch("app.gui.open_camera") as camera,
            patch("app.gui.HandDetector") as detector,
            patch("app.gui.messagebox.showerror") as error,
        ):
            camera.return_value.read.return_value = (True, self.frame)
            detector.return_value.detect.side_effect = RuntimeError("模拟推理异常")
            app.start_recording()
            self.assertFalse(app._is_recording)
            self.assertIsNone(app._after_id)
            camera.return_value.release.assert_called_once()
            app._model_close_job.result(timeout=3)
            detector.return_value.close.assert_called_once()
            error.assert_called_once()
            detector.return_value.detect.side_effect = None
            detector.return_value.detect.return_value = HandDetectionResult(0, [])
            app._show_landmarks_var.set(False)
            app.start_recording()
            self.assertTrue(app._is_recording)
            self.assertEqual(len(app._session.photos), 1)
            app.stop_recording()


if __name__ == "__main__":
    unittest.main()
