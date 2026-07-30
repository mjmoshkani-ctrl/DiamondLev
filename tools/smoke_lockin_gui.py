from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("DIAMONDLEV_PORT", "2223")
os.environ.setdefault("DIAMONDLEV_BIND_HOST", "169.254.107.17")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PyQt6.QtCore import QTimer  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from diamondlev.gui.main_window import DiamondLevMainWindow  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", choices=("in1", "in2"), default="in1")
    parser.add_argument(
        "--output", choices=("off", "out1", "out2", "both"), default="off"
    )
    args = parser.parse_args()
    app = QApplication([])
    window = DiamondLevMainWindow()
    state = {"attempts": 0, "started": False}

    def wait_for_connection() -> None:
        state["attempts"] += 1
        if window.rp is not None and window.rp.is_connected:
            window.start_acquisition()
            QTimer.singleShot(750, start_lockin)
            return
        if state["attempts"] >= 30:
            print(f"CONNECT_FAIL {window.status_bar.text()}")
            window.close()
            app.quit()
            return
        QTimer.singleShot(200, wait_for_connection)

    def start_lockin() -> None:
        window.lockin_input_box.setCurrentIndex(
            window.lockin_input_box.findData(args.input)
        )
        window.lockin_output_box.setCurrentIndex(
            window.lockin_output_box.findData(args.output)
        )
        window.lockin_frequency_box.setValue(1000.0)
        window.lockin_bandwidth_box.setValue(100.0)
        window.apply_lockin_settings()
        state["started"] = True
        QTimer.singleShot(2500, finish)

    def finish() -> None:
        print(
            "LOCKIN_GUI",
            window.lockin_tab.r_value_label.text(),
            window.lockin_tab.phase_value_label.text(),
            f"points={len(window.lockin_tab._time_s)}",
            window.lockin_status_label.text(),
        )
        window.stop_lockin()
        window.stop_acquisition()
        QTimer.singleShot(300, window.close)
        QTimer.singleShot(500, app.quit)

    QTimer.singleShot(100, wait_for_connection)
    app.exec()
    return 0 if state["started"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
