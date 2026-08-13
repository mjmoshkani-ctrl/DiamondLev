from __future__ import annotations

import ast
import unittest
from pathlib import Path


GUI_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "diamondlev"
    / "gui"
    / "main_window.py"
)
ACQUISITION_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "diamondlev"
    / "hardware"
    / "acquisition.py"
)


class GuiStartupStructureTests(unittest.TestCase):
    def test_modulation_controls_live_in_laser_panel_not_a_tab(self) -> None:
        source = GUI_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source)
        main_class = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "DiamondLevMainWindow"
        )
        method_names = {
            node.name for node in main_class.body if isinstance(node, ast.FunctionDef)
        }

        self.assertIn("_build_laser_modulation_controls", method_names)
        self.assertNotIn("_build_laser_modulation_tab", method_names)
        self.assertIn('QPushButton("Modulation Settings...")', source)
        self.assertNotIn('self.tabs.addTab(tab, "Laser Modulation")', source)

    def test_close_waits_for_command_workers_before_safe_shutdown(self) -> None:
        tree = ast.parse(GUI_PATH.read_text(encoding="utf-8"))
        main_class = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "DiamondLevMainWindow"
        )
        close_event = next(
            node
            for node in main_class.body
            if isinstance(node, ast.FunctionDef) and node.name == "closeEvent"
        )
        calls = [
            (node.func.attr, node.lineno)
            for node in ast.walk(close_event)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
        ]
        safe_line = max(
            line for name, line in calls if name == "_safe_hardware_shutdown"
        )
        command_wait_lines = [
            node.lineno
            for node in ast.walk(close_event)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "wait"
        ]
        self.assertTrue(command_wait_lines)
        self.assertGreater(safe_line, max(command_wait_lines))

    def test_preferences_exist_before_loading_and_threads_start_after_ui(self) -> None:
        tree = ast.parse(GUI_PATH.read_text(encoding="utf-8"))
        main_class = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "DiamondLevMainWindow"
        )
        init = next(
            node
            for node in main_class.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )

        settings_line = next(
            node.lineno
            for node in ast.walk(init)
            if isinstance(node, ast.Attribute)
            and node.attr == "user_settings"
            and isinstance(node.ctx, ast.Store)
        )
        calls = {
            node.func.attr: node.lineno
            for node in ast.walk(init)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr
            in {
                "_load_user_preferences",
                "_build_ui",
                "_setup_background_workers",
            }
        }

        self.assertLess(settings_line, calls["_load_user_preferences"])
        self.assertLess(calls["_load_user_preferences"], calls["_build_ui"])
        self.assertLess(calls["_build_ui"], calls["_setup_background_workers"])

    def test_live_spectrum_does_not_read_hardware_again(self) -> None:
        tree = ast.parse(GUI_PATH.read_text(encoding="utf-8"))
        worker = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "LiveSpectrumWorker"
        )
        process_frame = next(
            node
            for node in worker.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "process_frame"
        )
        called_attributes = {
            node.func.attr
            for node in ast.walk(process_frame)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
        }
        self.assertNotIn("read_live_fft", called_attributes)
        self.assertIn("_frame_psd", called_attributes)
        self.assertIn("_append_live_samples", called_attributes)

        append_line = next(
            node.lineno
            for node in ast.walk(process_frame)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_append_live_samples"
        )
        update_gate_line = next(
            node.lineno
            for node in ast.walk(process_frame)
            if isinstance(node, ast.If)
            and any(
                isinstance(child, ast.Attribute)
                and child.attr == "last_update_s"
                for child in ast.walk(node.test)
            )
        )
        self.assertLess(append_line, update_gate_line)

    def test_slow_monitor_packets_do_not_copy_history(self) -> None:
        tree = ast.parse(ACQUISITION_PATH.read_text(encoding="utf-8"))
        worker = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "SlowMonitorWorker"
        )
        run = next(
            node
            for node in worker.body
            if isinstance(node, ast.FunctionDef) and node.name == "run"
        )
        packet_keys = {
            key.value
            for node in ast.walk(run)
            if isinstance(node, ast.Dict)
            for key in node.keys
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        }
        self.assertNotIn("buffer", packet_keys)

    def test_long_spectrum_uses_psd_and_has_click_analysis(self) -> None:
        tree = ast.parse(GUI_PATH.read_text(encoding="utf-8"))
        main_class = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "DiamondLevMainWindow"
        )
        worker = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "SpectrumProcessingWorker"
        )
        compute = next(
            node
            for node in worker.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_compute_result"
        )
        called_names = {
            node.func.id
            for node in ast.walk(compute)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
        }
        method_names = {
            node.name for node in main_class.body if isinstance(node, ast.FunctionDef)
        }

        self.assertIn("compute_psd", called_names)
        self.assertNotIn("compute_fft", called_names)
        self.assertIn("_analyze_clicked_psd_peak", method_names)


if __name__ == "__main__":
    unittest.main()
