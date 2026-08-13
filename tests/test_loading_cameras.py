from __future__ import annotations

import ast
import importlib.util
import os
import time
import unittest
from pathlib import Path

import numpy as np

if importlib.util.find_spec("PyQt6") is None:
    raise unittest.SkipTest("PyQt6 is not installed in this build environment")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication

from diamondlev.gui.loading_tab import LoadingTab
from diamondlev.hardware.cameras import (
    BACKENDS,
    CameraBackend,
    CameraCaptureThread,
    CameraSettings,
)


ROOT = Path(__file__).resolve().parents[1]
MAIN_PATH = ROOT / "src" / "diamondlev" / "gui" / "main_window.py"


class FastFakeCamera(CameraBackend):
    backend_name = "Test"

    @classmethod
    def discover(cls):
        return []

    def open(self, device_id, settings):
        self.closed = False

    def read(self):
        time.sleep(0.001)
        return np.zeros((16, 24), dtype=np.uint8)

    def apply_settings(self, settings):
        pass

    def close(self):
        self.closed = True


class LoadingCameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_optional_vendor_backends_are_registered(self) -> None:
        self.assertIn("OpenCV / UVC", BACKENDS)
        self.assertIn("Ximea xiAPI", BACKENDS)
        self.assertIn("Basler pypylon", BACKENDS)

    def test_capture_uses_one_frame_mailbox(self) -> None:
        worker = CameraCaptureThread(
            "OpenCV / UVC",
            "0",
            CameraSettings(),
            backend_factory=FastFakeCamera,
        )
        worker.start()
        time.sleep(0.04)
        frame, sequence = worker.take_latest()
        worker.request_stop()
        self.assertTrue(worker.wait(1000))
        health = worker.health()
        self.assertIsNotNone(frame)
        self.assertGreater(sequence, 1)
        self.assertGreater(health["dropped"], 0)
        self.assertEqual(frame.shape, (16, 24))

    def test_loading_tab_has_two_views_and_clean_shutdown(self) -> None:
        settings = QSettings(
            QSettings.Format.IniFormat,
            QSettings.Scope.UserScope,
            "DiamondLevTest",
            "Loading",
        )
        settings.clear()
        tab = LoadingTab(settings)
        self.assertEqual(set(tab.views), {"camera_1", "camera_2"})
        self.assertEqual(tab.display_timer.interval(), 66)
        tab.shutdown()
        self.assertFalse(tab.display_timer.isActive())
        tab.deleteLater()

    def test_main_close_stops_cameras_before_hardware_shutdown(self) -> None:
        tree = ast.parse(MAIN_PATH.read_text(encoding="utf-8"))
        main_class = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "DiamondLevMainWindow"
        )
        close_event = next(
            node
            for node in main_class.body
            if isinstance(node, ast.FunctionDef) and node.name == "closeEvent"
        )
        calls = [
            (node.func.attr, node.lineno)
            for node in ast.walk(close_event)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        ]
        camera_shutdown = next(line for name, line in calls if name == "shutdown")
        safe_shutdown = max(line for name, line in calls if name == "_safe_hardware_shutdown")
        self.assertLess(camera_shutdown, safe_shutdown)


if __name__ == "__main__":
    unittest.main()
