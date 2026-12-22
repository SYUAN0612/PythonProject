"""验证停止操作不等待模型析构，且相机、相册与定时器按轮次独立。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
import tkinter as tk
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from app.config import AppConfig
from app.gui import ProgressAlbumApp
from app.hand_detector import HandDetectionResult


class TestStopRecording(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = tk.Tk()
        self.root.withdraw()
        config = AppConfig(albums_dir=Path(folder.name), baseline_stable_seconds=0)
        self.app = ProgressAlbumApp(self.root, config)
        self.addCleanup(self.app._on_close)
        self.app._show_landmarks_var.set(False)
        self.camera = self.enterContext(patch("app.gui.open_camera"))
        self.model = self.enterContext(patch("app.gui.HandDetector"))
        self.error = self.enterContext(patch("app.gui.messagebox.showerror"))
        self.image = np.full((160, 240, 3), 180, np.uint8)
        self.camera.return_value.read.return_value = True, self.image
        self.model.return_value.detect.return_value = HandDetectionResult(0, [])

    def test_stopping_reuses_model_but_not_camera_or_album(self):
        app = self.app
        dirs = set()
        for n in range(3):
            cap = MagicMock()
            cap.read.return_value = True, self.image
            self.camera.return_value = cap
            app._start_btn.invoke()
            timer = app._after_id
            self.assertIsNotNone(timer)
            app._stop_btn.invoke()
            app.stop_recording()
            self.root.update()
            cap.release.assert_called_once()
            self.assertIsNone(app._cap)
            self.assertIsNone(app._after_id)
            self.assertNotIn(timer, self.root.tk.call("after", "info"))
            self.assertFalse(app._is_recording)
            self.assertEqual(app._selected_photo_idx, 0)
            self.assertEqual(str(app._start_btn["state"]), "normal")
            self.assertEqual(len(app._session.photos), 1)
            dirs.add(app._session.session_dir)
            self.assertEqual(len(dirs), n + 1)
            self.model.return_value.close.assert_not_called()
        self.model.assert_called_once()
        self.assertEqual(self.camera.call_count, 3)
        self.assertTrue(all((p / "001.jpg").exists() for p in dirs))
        self.error.assert_not_called()
        app._on_close()
        app._model_close_job.result(timeout=3)
        self.model.return_value.close.assert_called_once()

    def test_stop_before_first_photo_can_retry(self):
        app = self.app
        self.model.return_value.detect.return_value = HandDetectionResult(1, [])
        app.start_recording()
        app.stop_recording()
        self.assertFalse(app._session.photos)
        self.assertEqual(str(app._export_btn["state"]), "disabled")
        self.model.return_value.detect.return_value = HandDetectionResult(0, [])
        app.start_recording()
        self.assertEqual(len(app._session.photos), 1)
        app.stop_recording()
        self.error.assert_not_called()

    def test_cleanup_runs_off_ui_thread_even_when_closing_while_recording(self):
        app = self.app
        ui_thread = get_ident()
        gate, entered = Event(), Event()
        close_threads = []

        def slow_close():
            close_threads.append(get_ident())
            entered.set()
            gate.wait(2)

        self.model.return_value.close.side_effect = slow_close
        app.start_recording()
        try:
            app._on_close()
            self.assertTrue(entered.wait(1))
            self.assertNotEqual(close_threads, [ui_thread])
            self.assertFalse(app._model_close_job.done())
            self.camera.return_value.release.assert_called_once()
        finally:
            gate.set()
        app._model_close_job.result(timeout=3)
        self.model.return_value.close.assert_called_once()

    def test_faulty_model_is_discarded_before_retry(self):
        failed, next_model = MagicMock(), MagicMock()
        failed.detect.side_effect = RuntimeError("检测异常")
        next_model.detect.return_value = HandDetectionResult(0, [])
        self.model.side_effect = (failed, next_model)
        self.app.start_recording()
        self.app._model_close_job.result(timeout=3)
        failed.close.assert_called_once()
        self.error.assert_called_once()
        self.app.start_recording()
        self.assertIs(self.app._detector, next_model)
        self.assertTrue(self.app._is_recording)
        self.app.stop_recording()
        next_model.close.assert_not_called()


if __name__ == "__main__":
    unittest.main()
