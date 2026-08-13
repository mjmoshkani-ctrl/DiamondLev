from __future__ import annotations

import time
from collections import deque

import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QDoubleSpinBox,
    QDialog,
    QGridLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)


class LockInTab(QWidget):
    """Lock-In controls only.

    Hardware ownership, connection handling, command routing, and worker
    lifecycle remain in DiamondLevMainWindow.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._t0 = time.monotonic()
        self._time_s: deque[float] = deque(maxlen=2_000)
        self._r_v: deque[float] = deque(maxlen=2_000)
        self._phase_deg: deque[float] = deque(maxlen=2_000)
        self._valid_phase_time_s: deque[float] = deque(maxlen=200)
        self._unwrapped_phase_deg: deque[float] = deque(maxlen=200)

        layout = QVBoxLayout(self)
        settings_panel = self._build_panel()
        self.settings_dialog = QDialog(self)
        self.settings_dialog.setWindowTitle("Lock-In Settings")
        self.settings_dialog.setMinimumWidth(500)
        settings_layout = QVBoxLayout(self.settings_dialog)
        settings_layout.addWidget(settings_panel)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.settings_dialog.close)
        settings_layout.addWidget(close_btn)
        layout.addWidget(self._build_compact_panel())
        layout.addWidget(self._build_readout_panel())

        self.r_plot = pg.PlotWidget()
        self.r_plot.setLabel("bottom", "Time", units="s")
        self.r_plot.setLabel("left", "Magnitude R", units="V")
        self.r_plot.showGrid(x=True, y=True, alpha=0.25)
        self.r_curve = self.r_plot.plot(pen=pg.mkPen("#2388ff", width=2.0))
        layout.addWidget(self.r_plot, stretch=1)

        self.phase_plot = pg.PlotWidget()
        self.phase_plot.setLabel("bottom", "Time", units="s")
        self.phase_plot.setLabel("left", "Phase", units="deg")
        self.phase_plot.setYRange(-180.0, 180.0, padding=0.02)
        self.phase_plot.showGrid(x=True, y=True, alpha=0.25)
        self.phase_curve = self.phase_plot.plot(pen=pg.mkPen("#ff8a16", width=2.0))
        layout.addWidget(self.phase_plot, stretch=1)

    def _build_panel(self) -> QGroupBox:
        box = QGroupBox("Native Lock-In (FPGA-timed)")
        layout = QGridLayout(box)

        self.module_box = QComboBox()
        self.module_box.addItems(["iq0", "iq1", "iq2"])
        self.module_box.setEnabled(False)
        self.module_box.setToolTip(
            "Reserved for a future FPGA lock-in bitstream. Current demodulation "
            "runs in the native server using FPGA sample timing."
        )

        self.input_box = QComboBox()
        self.input_box.addItem("In1", "in1")
        self.input_box.addItem("In2", "in2")

        self.frequency_box = QDoubleSpinBox()
        self.frequency_box.setRange(0.1, 62.5e6)
        self.frequency_box.setValue(1000.0)
        self.frequency_box.setSuffix(" Hz")
        self.frequency_box.setDecimals(6)
        self.frequency_box.setSingleStep(0.001)
        self.frequency_box.setButtonSymbols(
            QAbstractSpinBox.ButtonSymbols.NoButtons
        )

        self.bandwidth_box = QDoubleSpinBox()
        self.bandwidth_box.setRange(0.001, 10e6)
        self.bandwidth_box.setValue(100.0)
        self.bandwidth_box.setSuffix(" Hz")
        self.bandwidth_box.setDecimals(1)
        self.bandwidth_box.setButtonSymbols(
            QAbstractSpinBox.ButtonSymbols.NoButtons
        )

        self.phase_box = QDoubleSpinBox()
        self.phase_box.setRange(-180.0, 180.0)
        self.phase_box.setValue(0.0)
        self.phase_box.setSuffix(" deg")
        self.phase_box.setDecimals(2)
        self.phase_box.setButtonSymbols(
            QAbstractSpinBox.ButtonSymbols.NoButtons
        )

        self.gain_box = QDoubleSpinBox()
        self.gain_box.setRange(-1e6, 1e6)
        self.gain_box.setValue(1.0)
        self.gain_box.setDecimals(3)
        self.gain_box.setButtonSymbols(
            QAbstractSpinBox.ButtonSymbols.NoButtons
        )

        self.preset_box = QComboBox()
        self.preset_box.addItems(["Fast", "Balanced", "Precision"])
        self.preset_box.setCurrentText("Balanced")

        self.cycles_box = QDoubleSpinBox()
        self.cycles_box.setRange(1.0, 1000.0)
        self.cycles_box.setDecimals(1)
        self.cycles_box.setValue(10.0)
        self.cycles_box.setSuffix(" cycles")
        self.cycles_box.setButtonSymbols(
            QAbstractSpinBox.ButtonSymbols.NoButtons
        )

        self.update_box = QDoubleSpinBox()
        self.update_box.setRange(0.05, 5.0)
        self.update_box.setDecimals(2)
        self.update_box.setValue(0.20)
        self.update_box.setSuffix(" s")
        self.update_box.setButtonSymbols(
            QAbstractSpinBox.ButtonSymbols.NoButtons
        )
        self.preset_box.currentTextChanged.connect(self._apply_preset)

        self.minimum_r_box = QDoubleSpinBox()
        self.minimum_r_box.setRange(0.0, 10.0)
        self.minimum_r_box.setDecimals(6)
        self.minimum_r_box.setValue(0.000001)
        self.minimum_r_box.setSuffix(" V")
        self.minimum_r_box.setToolTip(
            "Below this magnitude phase is undefined and is hidden."
        )
        self.minimum_r_box.setButtonSymbols(
            QAbstractSpinBox.ButtonSymbols.NoButtons
        )

        self.output_box = QComboBox()
        for label, value in (
            ("Off", "off"),
            ("OUT1", "out1"),
        ):
            self.output_box.addItem(label, value)

        self.signal_box = QComboBox()
        for label, value in (
            ("Quadrature", "quadrature"),
            ("Output direct", "output_direct"),
            ("PFD", "pfd"),
            ("Off", "off"),
        ):
            self.signal_box.addItem(label, value)
        self.signal_box.setEnabled(False)
        self.signal_box.setToolTip(
            "Output routing is reserved for a future FPGA lock-in bitstream."
        )

        self.apply_btn = QPushButton("Apply Lock-In")
        self.apply_btn.setObjectName("startButton")

        self.stop_btn = QPushButton("Stop Lock-In")
        self.stop_btn.setObjectName("stopButton")
        self.stop_btn.setEnabled(False)

        self.sync_btn = QPushButton("Sync From Modulation")

        self.status_label = QLabel("Stopped — native ARM DSP, FPGA sample timing")
        self.status_label.setObjectName("mutedLabel")

        layout.addWidget(QLabel("Module"), 0, 0)
        layout.addWidget(self.module_box, 0, 1)
        layout.addWidget(QLabel("Input"), 1, 0)
        layout.addWidget(self.input_box, 1, 1)
        layout.addWidget(QLabel("Frequency"), 2, 0)
        layout.addWidget(self.frequency_box, 2, 1)
        layout.addWidget(QLabel("Bandwidth"), 3, 0)
        layout.addWidget(self.bandwidth_box, 3, 1)
        layout.addWidget(QLabel("Phase"), 4, 0)
        layout.addWidget(self.phase_box, 4, 1)
        layout.addWidget(QLabel("Gain"), 5, 0)
        layout.addWidget(self.gain_box, 5, 1)
        layout.addWidget(QLabel("Phase valid above R"), 6, 0)
        layout.addWidget(self.minimum_r_box, 6, 1)
        layout.addWidget(QLabel("Output signal (reserved)"), 7, 0)
        layout.addWidget(self.signal_box, 7, 1)
        layout.addWidget(QLabel("Timing reference"), 8, 0)
        layout.addWidget(self.output_box, 8, 1)
        layout.addWidget(self.sync_btn, 9, 0, 1, 2)
        layout.addWidget(self.apply_btn, 10, 0)
        layout.addWidget(self.stop_btn, 10, 1)
        layout.addWidget(self.status_label, 11, 0, 1, 2)
        layout.addWidget(QLabel("Speed / precision"), 12, 0)
        layout.addWidget(self.preset_box, 12, 1)
        layout.addWidget(QLabel("Integration"), 13, 0)
        layout.addWidget(self.cycles_box, 13, 1)
        layout.addWidget(QLabel("Plot update"), 14, 0)
        layout.addWidget(self.update_box, 14, 1)

        return box

    def _build_compact_panel(self) -> QGroupBox:
        box = QGroupBox("Native Lock-In (FPGA-timed)")
        layout = QGridLayout(box)
        self.settings_btn = QPushButton("Lock-In Settings...")
        self.settings_btn.clicked.connect(self.settings_dialog.show)
        layout.addWidget(self.settings_btn, 0, 0, 1, 2)
        layout.addWidget(self.sync_btn, 1, 0, 1, 2)
        layout.addWidget(self.apply_btn, 2, 0)
        layout.addWidget(self.stop_btn, 2, 1)
        layout.addWidget(self.status_label, 3, 0, 1, 2)
        self._apply_preset("Balanced")
        return box

    def _apply_preset(self, name: str) -> None:
        presets = {
            "Fast": (2.0, 50.0, 0.10),
            "Balanced": (10.0, 10.0, 0.20),
            "Precision": (50.0, 1.0, 0.50),
        }
        cycles, bandwidth_hz, update_s = presets.get(
            name, presets["Balanced"]
        )
        self.cycles_box.setValue(cycles)
        self.bandwidth_box.setValue(bandwidth_hz)
        self.update_box.setValue(update_s)

    def _build_readout_panel(self) -> QGroupBox:
        box = QGroupBox("Lock-In Readout")
        row = QHBoxLayout(box)
        self.r_value_label = QLabel("R: --- V")
        self.phase_value_label = QLabel("Phase: --- deg")
        self.x_value_label = QLabel("X: --- V")
        self.y_value_label = QLabel("Y: --- V")
        self.frequency_error_label = QLabel("Frequency offset: --- Hz")
        self.timing_value_label = QLabel("Timing: ---")
        for label in (
            self.r_value_label,
            self.phase_value_label,
            self.x_value_label,
            self.y_value_label,
            self.frequency_error_label,
            self.timing_value_label,
        ):
            label.setObjectName("sideValue")
            row.addWidget(label)
        row.addStretch()
        return box

    def clear_measurements(self) -> None:
        self._t0 = time.monotonic()
        self._time_s.clear()
        self._r_v.clear()
        self._phase_deg.clear()
        self._valid_phase_time_s.clear()
        self._unwrapped_phase_deg.clear()
        self.r_curve.setData([], [])
        self.phase_curve.setData([], [])
        self.r_value_label.setText("R: --- V")
        self.phase_value_label.setText("Phase: --- deg")
        self.x_value_label.setText("X: --- V")
        self.y_value_label.setText("Y: --- V")
        self.frequency_error_label.setText("Frequency offset: --- Hz")
        self.timing_value_label.setText("Timing: ---")

    def append_measurement(self, measurement: dict[str, float]) -> None:
        timestamp = float(measurement.get("timestamp", time.monotonic()))
        r_value = float(measurement.get("r", np.nan))
        phase = float(measurement.get("phase_deg", np.nan))
        x_value = float(measurement.get("x", np.nan))
        y_value = float(measurement.get("y", np.nan))
        if not np.isfinite(r_value):
            return

        elapsed_s = timestamp - self._t0
        self._time_s.append(elapsed_s)
        self._r_v.append(r_value)
        phase_valid = (
            np.isfinite(phase) and r_value >= float(self.minimum_r_box.value())
        )
        wrapped_phase = ((phase + 180.0) % 360.0) - 180.0
        previous_wrapped = self._phase_deg[-1] if self._phase_deg else np.nan
        self._phase_deg.append(wrapped_phase if phase_valid else np.nan)
        if phase_valid:
            if self._unwrapped_phase_deg:
                if not np.isfinite(previous_wrapped):
                    previous_wrapped = (
                        (self._unwrapped_phase_deg[-1] + 180.0) % 360.0
                    ) - 180.0
                delta = (
                    (wrapped_phase - previous_wrapped + 180.0) % 360.0
                ) - 180.0
                unwrapped = self._unwrapped_phase_deg[-1] + delta
            else:
                unwrapped = wrapped_phase
            self._valid_phase_time_s.append(elapsed_s)
            self._unwrapped_phase_deg.append(unwrapped)
        self.r_curve.setData(list(self._time_s), list(self._r_v))
        self.phase_curve.setData(list(self._time_s), list(self._phase_deg))
        self.r_value_label.setText(f"R: {r_value:.6g} V")
        self.phase_value_label.setText(
            f"Phase: {wrapped_phase:.3f} deg"
            if phase_valid else "Phase: low signal"
        )
        self.x_value_label.setText(f"X: {x_value:.6g} V")
        self.y_value_label.setText(f"Y: {y_value:.6g} V")
        if len(self._valid_phase_time_s) >= 8:
            fit_count = min(50, len(self._valid_phase_time_s))
            fit_t = np.asarray(list(self._valid_phase_time_s)[-fit_count:])
            fit_phase = np.asarray(list(self._unwrapped_phase_deg)[-fit_count:])
            fit_t = fit_t - fit_t[0]
            if fit_t[-1] >= 2.0:
                slope_deg_s = float(np.polyfit(fit_t, fit_phase, 1)[0])
                self.frequency_error_label.setText(
                    f"Frequency offset: {slope_deg_s / 360.0:+.6g} Hz"
                )
        if bool(measurement.get("asg_coherent", False)):
            timing_text = "FPGA clock + ASG"
        elif bool(measurement.get("fpga_sample_timed", False)):
            timing_text = "FPGA sample clock"
        else:
            timing_text = "legacy server"
        self.timing_value_label.setText(f"Timing: {timing_text}")
