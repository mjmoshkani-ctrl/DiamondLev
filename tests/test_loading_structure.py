from __future__ import annotations

import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CAMERAS = ROOT / "src" / "diamondlev" / "hardware" / "cameras.py"
LOADING = ROOT / "src" / "diamondlev" / "gui" / "loading_tab.py"
MAIN = ROOT / "src" / "diamondlev" / "gui" / "main_window.py"


class LoadingStructureTests(unittest.TestCase):
    def test_vendor_sdks_are_lazy_and_backends_are_independent(self) -> None:
        source = CAMERAS.read_text(encoding="utf-8")
        tree = ast.parse(source)
        top_level_imports = {
            alias.name
            for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in node.names
        }
        self.assertNotIn("cv2", top_level_imports)
        self.assertNotIn("ximea", top_level_imports)
        self.assertNotIn("pypylon", top_level_imports)
        for class_name in ("OpenCvBackend", "XimeaBackend", "BaslerBackend"):
            self.assertTrue(
                any(isinstance(node, ast.ClassDef) and node.name == class_name for node in tree.body)
            )

    def test_camera_capture_is_a_one_frame_mailbox(self) -> None:
        source = CAMERAS.read_text(encoding="utf-8")
        self.assertIn("self._latest_frame", source)
        self.assertNotIn("deque", source)
        self.assertIn("self._dropped_mailbox_frames", source)

    def test_loading_tab_has_two_views_and_capped_display_timer(self) -> None:
        source = LOADING.read_text(encoding="utf-8")
        self.assertIn('"camera_1": CameraView', source)
        self.assertIn('"camera_2": CameraView', source)
        self.assertIn("self.display_timer.setInterval(66)", source)
        self.assertIn("Save Both Snapshots...", source)
        self.assertIn("Crop to display ROI", source)

    def test_main_window_builds_and_shuts_down_loading_workspace(self) -> None:
        source = MAIN.read_text(encoding="utf-8")
        self.assertIn("self._build_loading_tab()", source)
        self.assertIn('self.tabs.addTab(self.loading_tab, "Loading")', source)
        self.assertIn("self.loading_tab.shutdown()", source)


if __name__ == "__main__":
    unittest.main()
