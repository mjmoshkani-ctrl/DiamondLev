from __future__ import annotations

import os
import sys
from pathlib import Path


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PyQt6.QtCore import QTimer  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from diamondlev.gui.main_window import DiamondLevMainWindow  # noqa: E402


def main() -> int:
    app = QApplication([])
    window = DiamondLevMainWindow()
    state = {"attempts": 0, "started": False}

    def wait_for_connection() -> None:
        state["attempts"] += 1
        if window.rp is not None and window.rp.is_connected:
            window.start_acquisition()
            spectrum_index = next(
                index
                for index in range(window.tabs.count())
                if window.tabs.tabText(index) == "Spectrum"
            )
            window.tabs.setCurrentIndex(spectrum_index)
            window.live_fft_preset_box.setCurrentText("Fast")
            window.live_fft_check.setChecked(True)
            state["started"] = True
            QTimer.singleShot(3500, finish)
            return
        if state["attempts"] >= 30:
            print(f"CONNECT_FAIL {window.status_bar.text()}")
            window.close()
            app.quit()
            return
        QTimer.singleShot(200, wait_for_connection)

    def finish() -> None:
        print(
            "LIVE_FFT_GUI",
            window.live_fft_summary_label.text(),
            window.fft_resolution_value.text(),
            window.fft_record_value.text(),
        )
        window.live_fft_check.setChecked(False)
        window.stop_acquisition()
        QTimer.singleShot(300, window.close)
        QTimer.singleShot(500, app.quit)

    QTimer.singleShot(100, wait_for_connection)
    app.exec()
    return 0 if state["started"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
