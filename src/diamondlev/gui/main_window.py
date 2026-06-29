from __future__ import annotations

import time
from collections import deque
from typing import Any

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QThread
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from diamondlev.analysis.fft import compute_fft, find_peak
from diamondlev.hardware.acquisition import AcquisitionSettings, AcquisitionWorker
from diamondlev.hardware.redpitaya import DEFAULT_HOST, RedPitaya


class DiamondLevMainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("DiamondLev Red Pitaya Control")
        self.resize(1450, 900)

        self.rp: RedPitaya | None = None
        self.worker: AcquisitionWorker | None = None
        self.thread: QThread | None = None

        self.latest_ch1 = np.array([], dtype=float)
        self.latest_ch2 = np.array([], dtype=float)
        self.latest_ain = np.nan
        self.latest_fs = np.nan
        self.laser_on = False

        self.t0 = time.time()
        self.ain_time: deque[float] = deque(maxlen=5000)
        self.ain_values: deque[float] = deque(maxlen=5000)
        self.ch1_rms_time: deque[float] = deque(maxlen=5000)
        self.ch1_rms_values: deque[float] = deque(maxlen=5000)
        self.ch2_rms_values: deque[float] = deque(maxlen=5000)

        self._build_ui()
        self._apply_style()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        self.status_bar = QLabel("Disconnected | Laser OFF")
        self.status_bar.setObjectName("statusBar")
        root.addWidget(self.status_bar)

        top = QHBoxLayout()
        root.addLayout(top)
        top.addWidget(self._build_connection_box())
        top.addWidget(self._build_acquisition_box())
        top.addWidget(self._build_laser_box())

        self.tabs = QTabWidget()
        root.addWidget(self.tabs)
        self._build_live_tab()
        self._build_spectrum_tab()
        self._build_measurement_tab()
        self._build_settings_tab()

    def _build_connection_box(self) -> QGroupBox:
        box = QGroupBox("Connection")
        layout = QGridLayout(box)

        self.ip_box = QLineEdit(DEFAULT_HOST)
        self.connect_btn = QPushButton("Connect")
        self.disconnect_btn = QPushButton("Disconnect")
        self.connect_btn.clicked.connect(self.connect_rp)
        self.disconnect_btn.clicked.connect(self.disconnect_rp)

        layout.addWidget(QLabel("IP"), 0, 0)
        layout.addWidget(self.ip_box, 0, 1)
        layout.addWidget(self.connect_btn, 1, 0)
        layout.addWidget(self.disconnect_btn, 1, 1)
        return box

    def _build_acquisition_box(self) -> QGroupBox:
        box = QGroupBox("Acquisition")
        layout = QGridLayout(box)

        self.dec_box = QSpinBox()
        self.dec_box.setRange(1, 65536)
        self.dec_box.setValue(8192)

        self.update_box = QDoubleSpinBox()
        self.update_box.setRange(0.05, 20.0)
        self.update_box.setValue(0.5)
        self.update_box.setSuffix(" s")

        self.ch1_check = QCheckBox("IN1 detector X")
        self.ch1_check.setChecked(True)
        self.ch2_check = QCheckBox("IN2 detector Y")
        self.ch2_check.setChecked(True)
        self.ain_check = QCheckBox("AIN monitor PD")
        self.ain_check.setChecked(True)

        self.ain_select = QSpinBox()
        self.ain_select.setRange(0, 3)
        self.ain_select.setValue(0)

        self.start_btn = QPushButton("Start Live")
        self.stop_btn = QPushButton("Stop Live")
        self.start_btn.clicked.connect(self.start_acquisition)
        self.stop_btn.clicked.connect(self.stop_acquisition)

        layout.addWidget(QLabel("Decimation"), 0, 0)
        layout.addWidget(self.dec_box, 0, 1)
        layout.addWidget(QLabel("Update"), 1, 0)
        layout.addWidget(self.update_box, 1, 1)
        layout.addWidget(self.ch1_check, 2, 0)
        layout.addWidget(self.ch2_check, 2, 1)
        layout.addWidget(self.ain_check, 3, 0)
        layout.addWidget(self.ain_select, 3, 1)
        layout.addWidget(self.start_btn, 4, 0)
        layout.addWidget(self.stop_btn, 4, 1)
        return box

    def _build_laser_box(self) -> QGroupBox:
        box = QGroupBox("Laser Control")
        layout = QGridLayout(box)

        self.dio_pin_box = QComboBox()
        self.dio_pin_box.addItems(["DIO0_P", "DIO1_P", "DIO2_P", "DIO3_P"])
        self.laser_on_btn = QPushButton("LASER ON")
        self.laser_off_btn = QPushButton("LASER OFF")
        self.laser_on_btn.setObjectName("laserOn")
        self.laser_off_btn.setObjectName("laserOff")
        self.laser_on_btn.clicked.connect(self.laser_enable)
        self.laser_off_btn.clicked.connect(self.laser_disable)

        self.ain_label = QLabel("Monitor PD: --- V")

        layout.addWidget(QLabel("EN pin"), 0, 0)
        layout.addWidget(self.dio_pin_box, 0, 1)
        layout.addWidget(self.laser_on_btn, 1, 0)
        layout.addWidget(self.laser_off_btn, 1, 1)
        layout.addWidget(self.ain_label, 2, 0, 1, 2)
        return box

    def _build_live_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.numeric_label = QLabel(
            "IN1 mean/RMS: --- | IN2 mean/RMS: --- | AIN: --- | update: ---"
        )
        layout.addWidget(self.numeric_label)

        plots = QHBoxLayout()
        layout.addLayout(plots)

        self.scope_plot = pg.PlotWidget(title="Fast detector waveforms")
        self.scope_plot.setLabel("left", "Voltage", units="V")
        self.scope_plot.setLabel("bottom", "Sample")
        self.scope_plot.addLegend()
        self.ch1_curve = self.scope_plot.plot(
            pen=pg.mkPen("#00bfff", width=2), name="IN1"
        )
        self.ch2_curve = self.scope_plot.plot(
            pen=pg.mkPen("#ff9f1c", width=2), name="IN2"
        )
        plots.addWidget(self.scope_plot, stretch=2)

        self.xy_plot = pg.PlotWidget(title="Detector phase-space / XY")
        self.xy_plot.setLabel("bottom", "IN1", units="V")
        self.xy_plot.setLabel("left", "IN2", units="V")
        self.xy_curve = self.xy_plot.plot(
            pen=None,
            symbol="o",
            symbolSize=4,
            symbolBrush="#ffffff",
        )
        plots.addWidget(self.xy_plot, stretch=1)

        self.trend_plot = pg.PlotWidget(title="Monitor PD and RMS trends")
        self.trend_plot.setLabel("bottom", "Time", units="s")
        self.trend_plot.setLabel("left", "Signal")
        self.trend_plot.addLegend()
        self.ain_curve = self.trend_plot.plot(
            pen=pg.mkPen("#00ff66", width=2), name="Monitor PD AIN"
        )
        self.rms1_curve = self.trend_plot.plot(
            pen=pg.mkPen("#00bfff", width=1), name="IN1 RMS"
        )
        self.rms2_curve = self.trend_plot.plot(
            pen=pg.mkPen("#ff9f1c", width=1), name="IN2 RMS"
        )
        layout.addWidget(self.trend_plot)
        self.tabs.addTab(tab, "Live")

    def _build_spectrum_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        ctrl = QHBoxLayout()
        self.fft_min_box = QSpinBox()
        self.fft_min_box.setRange(0, 100000)
        self.fft_min_box.setValue(1)
        self.fft_min_box.setSuffix(" Hz")
        self.fft_max_box = QSpinBox()
        self.fft_max_box.setRange(1, 1000000)
        self.fft_max_box.setValue(200)
        self.fft_max_box.setSuffix(" Hz")
        self.log_fft_check = QCheckBox("Log amplitude")
        self.log_fft_check.setChecked(True)

        ctrl.addWidget(QLabel("Min"))
        ctrl.addWidget(self.fft_min_box)
        ctrl.addWidget(QLabel("Max"))
        ctrl.addWidget(self.fft_max_box)
        ctrl.addWidget(self.log_fft_check)
        ctrl.addStretch()
        layout.addLayout(ctrl)

        self.fft_plot = pg.PlotWidget(title="Live FFT / resonance finder")
        self.fft_plot.setLabel("bottom", "Frequency", units="Hz")
        self.fft_plot.setLabel("left", "Amplitude")
        self.fft_plot.addLegend()
        self.fft1_curve = self.fft_plot.plot(
            pen=pg.mkPen("#00bfff", width=2), name="IN1 FFT"
        )
        self.fft2_curve = self.fft_plot.plot(
            pen=pg.mkPen("#ff9f1c", width=2), name="IN2 FFT"
        )
        layout.addWidget(self.fft_plot)

        self.peak_label = QLabel("Peaks: ---")
        layout.addWidget(self.peak_label)
        self.tabs.addTab(tab, "Spectrum")

    def _build_measurement_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        title = QLabel("Measurement workflows will go here.")
        title.setStyleSheet("font-size: 20px; font-weight: bold;")
        layout.addWidget(title)
        layout.addWidget(
            QLabel(
                "Reserved for PSD recording, resonance tracking, Lorentzian fitting, "
                "calibration, lock-in, and feedback cooling."
            )
        )
        layout.addStretch()
        self.tabs.addTab(tab, "Measurement")

    def _build_settings_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(
            QLabel(
                "Recommended first settings:\n"
                "Decimation 8192 -> fs ~= 15.26 kHz, good for quick tests.\n"
                "Decimation 65536 -> fs ~= 1.91 kHz, better resolution for 10-100 Hz resonances.\n\n"
                "Laser EN wiring:\n"
                "Red Pitaya DIO0_P -> DRV200 EN\n"
                "Red Pitaya GND -> DRV200/SPS101 GND\n\n"
                "Detector wiring:\n"
                "P010 #1 OUT -> Red Pitaya IN1\n"
                "P010 #2 OUT -> Red Pitaya IN2\n"
                "Laser monitor PD circuit -> Red Pitaya AIN0"
            )
        )
        layout.addStretch()
        self.tabs.addTab(tab, "Settings")

    def _apply_style(self) -> None:
        pg.setConfigOptions(antialias=True)
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #151719;
                color: #eaeaea;
                font-size: 13px;
            }
            QGroupBox {
                border: 1px solid #444;
                border-radius: 8px;
                margin-top: 10px;
                padding: 8px;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
            }
            QPushButton {
                background-color: #2c3136;
                color: white;
                border: 1px solid #555;
                border-radius: 6px;
                padding: 6px;
            }
            QPushButton:hover {
                background-color: #3c444c;
            }
            QPushButton#laserOn {
                background-color: #145c32;
                font-weight: bold;
            }
            QPushButton#laserOff {
                background-color: #7a1f1f;
                font-weight: bold;
            }
            QLabel#statusBar {
                background-color: #20252b;
                border: 1px solid #444;
                padding: 8px;
                font-weight: bold;
            }
            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
                background-color: #20252b;
                color: white;
                border: 1px solid #555;
                border-radius: 4px;
                padding: 3px;
            }
            QTabWidget::pane {
                border: 1px solid #444;
            }
            QTabBar::tab {
                background: #22272e;
                color: white;
                padding: 8px 14px;
            }
            QTabBar::tab:selected {
                background: #3a414a;
            }
        """
        )

    def connect_rp(self) -> None:
        try:
            self.rp = RedPitaya(self.ip_box.text().strip())
            self.rp.connect()
            ident = "Connected"
            try:
                ident = self.rp.identify()
            except Exception:
                pass

            pin = self.dio_pin_box.currentText()
            self.rp.configure_dio_output(pin)
            self.rp.set_dio(pin, False)
            self.laser_on = False
            self.status_bar.setText(
                f"Connected to {self.ip_box.text().strip()} | {ident} | Laser OFF"
            )
        except Exception as exc:
            if self.rp:
                self.rp.close()
            self.rp = None
            self.status_bar.setText(f"Connection failed: {exc}")

    def disconnect_rp(self) -> None:
        self.stop_acquisition()
        if self.rp:
            try:
                self.laser_disable(confirm=False)
            except Exception:
                pass
            self.rp.close()
        self.rp = None
        self.status_bar.setText("Disconnected | Laser OFF")

    def start_acquisition(self) -> None:
        if self.rp is None or not self.rp.is_connected:
            QMessageBox.warning(self, "No Red Pitaya", "Connect to Red Pitaya first.")
            return

        self.stop_acquisition()
        settings = AcquisitionSettings(
            decimation=self.dec_box.value(),
            update_s=self.update_box.value(),
            read_ch1=self.ch1_check.isChecked(),
            read_ch2=self.ch2_check.isChecked(),
            read_ain=self.ain_check.isChecked(),
            ain_index=self.ain_select.value(),
        )
        self.worker = AcquisitionWorker(self.rp, settings)
        self.thread = QThread(self)
        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)
        self.worker.data_ready.connect(self.handle_data)
        self.worker.status.connect(self.status_bar.setText)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.finished.connect(self._clear_acquisition_thread)

        self.thread.start()
        self.status_bar.setText("Live acquisition running")

    def stop_acquisition(self) -> None:
        if self.worker:
            self.worker.stop()
        if self.thread:
            if not self.thread.wait(1500):
                self.thread.quit()
                self.thread.wait(1000)
        self.worker = None
        self.thread = None

    def _clear_acquisition_thread(self) -> None:
        self.worker = None
        self.thread = None

    def laser_enable(self) -> None:
        if self.rp is None or not self.rp.is_connected:
            QMessageBox.warning(self, "No Red Pitaya", "Connect first.")
            return

        reply = QMessageBox.question(
            self,
            "Enable laser?",
            "Enable DRV200 laser output via Red Pitaya DIO?\n\n"
            "Make sure fiber is connected and laser safety is in place.",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        pin = self.dio_pin_box.currentText()
        self.rp.configure_dio_output(pin)
        self.rp.set_dio(pin, True)
        self.laser_on = True
        self.status_bar.setText(f"Connected | Laser ON via {pin}")

    def laser_disable(self, confirm: bool = False) -> None:
        if self.rp is None or not self.rp.is_connected:
            return
        if confirm:
            reply = QMessageBox.question(self, "Disable laser?", "Disable laser output?")
            if reply != QMessageBox.StandardButton.Yes:
                return
        pin = self.dio_pin_box.currentText()
        self.rp.configure_dio_output(pin)
        self.rp.set_dio(pin, False)
        self.laser_on = False
        self.status_bar.setText(f"Connected | Laser OFF via {pin}")

    def handle_data(self, packet: dict[str, Any]) -> None:
        self.latest_ch1 = packet["ch1"]
        self.latest_ch2 = packet["ch2"]
        self.latest_ain = packet["ain"]
        self.latest_fs = packet["fs"]

        now = time.time() - self.t0
        ch1_mean = self._mean(self.latest_ch1)
        ch2_mean = self._mean(self.latest_ch2)
        ch1_rms = self._rms(self.latest_ch1)
        ch2_rms = self._rms(self.latest_ch2)

        self.numeric_label.setText(
            f"IN1 mean/RMS: {ch1_mean:.6g} / {ch1_rms:.6g} V | "
            f"IN2 mean/RMS: {ch2_mean:.6g} / {ch2_rms:.6g} V | "
            f"AIN{self.ain_select.value()}: {self.latest_ain:.6g} V | "
            f"fs: {self.latest_fs:.1f} Hz | acq: {packet['dt_acq']:.3f} s"
        )
        self.ain_label.setText(f"Monitor PD: {self.latest_ain:.6f} V")

        if np.isfinite(self.latest_ain):
            self.ain_time.append(now)
            self.ain_values.append(float(self.latest_ain))
        self.ch1_rms_time.append(now)
        self.ch1_rms_values.append(ch1_rms)
        self.ch2_rms_values.append(ch2_rms)

        self._update_live_plots()
        self._update_fft_plot()

    def _update_live_plots(self) -> None:
        self.ch1_curve.setData(self.latest_ch1 if self.latest_ch1.size else [])
        self.ch2_curve.setData(self.latest_ch2 if self.latest_ch2.size else [])

        if self.latest_ch1.size and self.latest_ch2.size:
            n = min(self.latest_ch1.size, self.latest_ch2.size)
            step = max(1, n // 1500)
            self.xy_curve.setData(self.latest_ch1[:n:step], self.latest_ch2[:n:step])
        else:
            self.xy_curve.setData([])

        self.ain_curve.setData(list(self.ain_time), list(self.ain_values))
        self.rms1_curve.setData(list(self.ch1_rms_time), list(self.ch1_rms_values))
        self.rms2_curve.setData(list(self.ch1_rms_time), list(self.ch2_rms_values))

    def _update_fft_plot(self) -> None:
        fmin = self.fft_min_box.value()
        fmax = self.fft_max_box.value()
        messages: list[str] = []

        messages.extend(self._plot_fft(self.latest_ch1, self.fft1_curve, "IN1", fmin, fmax))
        messages.extend(self._plot_fft(self.latest_ch2, self.fft2_curve, "IN2", fmin, fmax))

        n = max(self.latest_ch1.size, self.latest_ch2.size, 1)
        df = self.latest_fs / n if np.isfinite(self.latest_fs) else np.nan
        messages.append(f"df ~= {df:.3f} Hz")
        self.peak_label.setText(" | ".join(messages))

    def _plot_fft(
        self,
        y: np.ndarray,
        curve: pg.PlotDataItem,
        label: str,
        fmin: float,
        fmax: float,
    ) -> list[str]:
        if y.size <= 8 or not np.isfinite(self.latest_fs):
            curve.setData([])
            return []

        f, amp = compute_fft(y, self.latest_fs)
        mask = (f >= fmin) & (f <= fmax)
        if self.log_fft_check.isChecked():
            yplot = 20 * np.log10(amp[mask] + 1e-18)
        else:
            yplot = amp[mask]
        curve.setData(f[mask], yplot)

        peak = find_peak(f, amp, fmin, fmax)
        if peak is None:
            return []
        peak_f, _peak_amp = peak
        return [f"{label} peak {peak_f:.2f} Hz"]

    @staticmethod
    def _mean(x: np.ndarray) -> float:
        return float(np.mean(x)) if x.size else np.nan

    @staticmethod
    def _rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(x**2))) if x.size else np.nan

    def closeEvent(self, event: Any) -> None:
        self.stop_acquisition()
        if self.rp:
            try:
                self.laser_disable(confirm=False)
            except Exception:
                pass
            self.rp.close()
        event.accept()
