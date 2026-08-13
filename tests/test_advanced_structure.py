from __future__ import annotations

import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ADVANCED_PATH = ROOT / "src" / "diamondlev" / "gui" / "advanced_tab.py"
GUI_PATH = ROOT / "src" / "diamondlev" / "gui" / "main_window.py"


class AdvancedStructureTests(unittest.TestCase):
    def test_all_advanced_operation_groups_are_present(self) -> None:
        source = ADVANCED_PATH.read_text(encoding="utf-8")
        for category in (
            "Calibration", "Analysis", "Excitation", "Feedback", "Diagnostics"
        ):
            self.assertIn(f'"{category}"', source)
        for operation in (
            "XY response matrix", "Detector offsets", "Displacement scale",
            "Noise-equivalent displacement", "Spectrogram",
            "Resonance tracker", "Ringdown", "Cross-spectrum and coherence",
            "Event recorder", "Sine burst", "Frequency sweep", "Chirp",
            "Multitone", "Arbitrary waveform", "Single-mode damping",
            "Phase optimization", "Closed-loop comparison", "RP oscilloscope",
            "Signal generator", "Analog and digital I/O", "Stream continuity",
            "Loopback test",
        ):
            self.assertIn(f'"{operation}"', source)

    def test_expensive_features_are_bounded(self) -> None:
        source = ADVANCED_PATH.read_text(encoding="utf-8")
        self.assertIn("MAX_ADVANCED_SAMPLES", source)
        self.assertIn("MAX_SPECTROGRAM_COLUMNS", source)
        self.assertIn("MAX_SPECTROGRAM_BINS", source)
        self.assertIn("MAX_TRACK_POINTS", source)
        self.assertIn("while self._sample_count > limit", source)

    def test_main_window_uses_single_frame_analysis_mailbox(self) -> None:
        source = GUI_PATH.read_text(encoding="utf-8")
        self.assertIn("self._advanced_frame_pending", source)
        self.assertIn("self._advanced_dropped_frames += 1", source)
        self.assertIn("self.advanced_frame_requested.emit(packet)", source)

    def test_fpga_only_modes_are_capability_gated(self) -> None:
        source = ADVANCED_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source)
        unavailable = next(
            node for node in tree.body
            if (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name)
                    and target.id == "UNAVAILABLE_REASON"
                    for target in node.targets
                )
            )
            or (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "UNAVAILABLE_REASON"
            )
        )
        keys = {
            key.value
            for key in unavailable.value.keys
            if isinstance(key, ast.Constant)
        }
        self.assertEqual(
            keys, {"Multitone", "Arbitrary waveform", "Single-mode damping"}
        )

    def test_advanced_threads_stop_before_final_safe_shutdown(self) -> None:
        tree = ast.parse(GUI_PATH.read_text(encoding="utf-8"))
        main_class = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "DiamondLevMainWindow"
        )
        close_event = next(
            node for node in main_class.body
            if isinstance(node, ast.FunctionDef) and node.name == "closeEvent"
        )
        safe_lines = [
            node.lineno for node in ast.walk(close_event)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_safe_hardware_shutdown"
        ]
        wait_lines = [
            node.lineno for node in ast.walk(close_event)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "wait"
        ]
        self.assertTrue(safe_lines and wait_lines)
        self.assertGreater(max(safe_lines), max(wait_lines))


if __name__ == "__main__":
    unittest.main()
