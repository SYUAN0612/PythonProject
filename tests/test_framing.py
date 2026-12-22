"""取景范围、预览与相机交接的离线测试。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from app.config import AppConfig
from app.framing import capture_area, image_point, mark_area
from app.gui import ProgressAlbumApp
from app.hand_detector import HandDetectionResult
from app.session_manager import load_bgr_image


class TestFraming(unittest.TestCase):
    def test_margins_and_clamping(self):
        canvas, image = (1000, 600), (800, 600)
        self.assertIsNone(image_point(40, 80, canvas, image))
        self.assertEqual(image_point(500, 300, canvas, image), (.5, .5))
        self.assertEqual(image_point(980, -10, canvas, image, clamp=True), (1., 0.))
        self.assertIsNone(image_point(130, 10, (640, 600), (640, 480)))

    def test_reverse_drag_and_clean_capture(self):
        frame = np.full((480, 640, 3), 200, np.uint8)
        rect = (.8, .8, .2, .2)
        self.assertIs(capture_area(frame, None), frame)
        self.assertFalse(np.array_equal(frame, mark_area(frame, rect, grid=True)))
        cropped = capture_area(frame, rect)
        self.assertEqual(cropped.shape, (288, 384, 3))
        self.assertTrue(np.all(cropped == 200))
        self.assertTrue(np.all(frame == 200))


class TestCameraHandover(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = tk.Tk()
        self.root.withdraw()
        self.out = Path(self.tmp.name) / "记录"
        self.app = ProgressAlbumApp(self.root, AppConfig(albums_dir=self.out))
        self.addCleanup(self.app._on_close)
        camera = patch("app.gui.open_camera")
        self.open_camera = camera.start()
        self.addCleanup(camera.stop)
        self.cam = self.open_camera.return_value
        self.blank = np.full((480, 640, 3), 195, np.uint8)
        self.cam.read.return_value = True, self.blank
        self.app._adjust_btn.invoke()
        self.view = self.app._framing
        # 隐藏窗口时给取景区域指定尺寸，模拟左右有留白的 4:3 摄像头。
        self.view.screen.winfo_width = lambda: 1000
        self.view.screen.winfo_height = lambda: 600
        self.root.update_idletasks()

    def test_preview_cancel_does_not_start_session(self):
        self.assertFalse(self.out.exists())
        photo = weakref.ref(self.view.photo)
        self.view.cancel()
        self.assertIsNone(photo())
        self.cam.release.assert_called_once()
        self.assertIsNone(self.app._framing)
        self.assertFalse(self.out.exists())
        self.assertFalse(self.app._is_recording)

    @patch("app.gui.messagebox.showerror")
    @patch("app.gui.HandDetector")
    def test_preview_image_released_on_tk_thread_before_detection(self, detector, error):
        # 保留取景窗口引用，模拟控件尚未被循环垃圾回收的情况。
        # 直接验证释放时机，避免在测试进程中真的让模型和 Tk 相互等待。
        view = self.view
        view._begin(SimpleNamespace(x=300, y=150))
        view._end(SimpleNamespace(x=700, y=450))
        events = []
        ui_thread = get_ident()
        image_name = str(view.photo)
        preview = weakref.ref(view.photo, lambda _: events.append(("release", get_ident())))

        def detect(frame):
            events.append("detect")
            return HandDetectionResult(0, [])

        self.app._show_landmarks_var.set(False)
        detector.return_value.detect.side_effect = detect
        view.confirm.invoke()
        error.assert_not_called()
        self.assertIsNone(preview())
        self.assertNotIn(image_name, self.root.tk.call("image", "names"))
        self.assertEqual(events, [("release", ui_thread), "detect"])
        self.assertTrue(self.app._is_recording)
        self.cam.release.assert_not_called()

    def test_bad_read_disables_confirmation_and_recovers(self):
        for valid in (False, True):
            self.cam.read.return_value = valid, self.blank if valid else None
            self.view.after_cancel(self.view.timer)
            self.view._poll()
            self.assertEqual(str(self.view.confirm["state"]), "normal" if valid else "disabled")
        self.assertFalse(self.out.exists())

    def test_small_drag_preserves_box_and_reset(self):
        f = self.view
        f._begin(SimpleNamespace(x=700, y=450))
        f._end(SimpleNamespace(x=300, y=150))
        before = f.rect
        self.assertIsNotNone(before)
        f._begin(SimpleNamespace(x=600, y=300))
        f._end(SimpleNamespace(x=608, y=301))
        self.assertEqual(before, f.rect)
        f.restore.invoke()
        self.assertIsNone(f.rect)

    @patch("app.gui.messagebox.showerror")
    @patch("app.gui.HandDetector")
    def test_capture_only_inside_selection(self, detector, error):
        app, f = self.app, self.view
        f._begin(SimpleNamespace(x=300, y=150))
        f._end(SimpleNamespace(x=700, y=450))
        app._show_landmarks_var.set(False)
        model = detector.return_value
        model.detect.return_value.hand_count = 0
        with patch("app.session_manager.time.monotonic", return_value=0):
            f.confirm.invoke()
        self.open_camera.assert_called_once()
        self.cam.release.assert_not_called()
        outside = self.blank.copy()
        outside[10:100, 10:100] = 0
        inside = outside.copy()
        inside[200:300, 220:300] = 0
        for frame, t, hands in [(self.blank, 1.1, 0), (outside, 2, 1), (outside, 3, 0),
                                (outside, 4.2, 0), (inside, 5, 1), (inside, 6, 0), (inside, 7.2, 0)]:
            self.root.after_cancel(app._after_id)
            self.cam.read.return_value = True, frame
            model.detect.return_value.hand_count = hands
            with patch("app.session_manager.time.monotonic", return_value=t):
                app._poll_frame()
            self.assertEqual(model.detect.call_args.args[0].shape, (480, 640, 3))
        app.stop_recording()
        self.cam.release.assert_called_once()
        error.assert_not_called()
        self.assertEqual(app._skipped, 1)
        self.assertEqual(len(app._session.photos), 2)
        first, last = [load_bgr_image(item.path) for item in app._session.photos]
        self.assertEqual(first.shape, (240, 320, 3))
        self.assertTrue(np.all(first == 195))
        self.assertLess(last[120, 100, 0], 5)


if __name__ == "__main__":
    unittest.main()
