from __future__ import annotations

import math
import time
from collections import deque
from threading import Event
from typing import Any

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from scipy.signal import coherence, csd, hilbert, welch

from diamondlev.fpga import NativeFpgaBackend


MAX_ADVANCED_SAMPLES = 2_000_000
MAX_SPECTROGRAM_COLUMNS = 600
MAX_SPECTROGRAM_BINS = 4096
MAX_TRACK_POINTS = 10_000


OPERATIONS: dict[str, tuple[str, ...]] = {
    "Calibration": (
        "XY response matrix",
        "Detector offsets",
        "Displacement scale",
        "Noise-equivalent displacement",
    ),
    "Analysis": (
        "Spectrogram",
        "Resonance tracker",
        "Ringdown",
        "Cross-spectrum and coherence",
        "Event recorder",
    ),
    "Excitation": (
        "Sine burst",
        "Frequency sweep",
        "Chirp",
        "Multitone",
        "Arbitrary waveform",
    ),
    "Feedback": (
        "Single-mode damping",
        "Phase optimization",
        "Closed-loop comparison",
    ),
    "Diagnostics": (
        "RP oscilloscope",
        "Signal generator",
        "Analog and digital I/O",
        "Stream continuity",
        "Loopback test",
    ),
}


FIELD_SPECS: dict[str, tuple[str, str, float | int | str, float, float]] = {
    "duration_s": ("Duration", "float", 10.0, 0.1, 3600.0),
    "history_s": ("History", "float", 30.0, 1.0, 3600.0),
    "fft_length": ("FFT length", "int", 4096, 256, 262144),
    "update_hz": ("Analysis update", "float", 2.0, 0.1, 20.0),
    "frequency_hz": ("Frequency", "float", 100.0, 0.001, 62500000.0),
    "start_hz": ("Start frequency", "float", 10.0, 0.001, 62500000.0),
    "stop_hz": ("Stop frequency", "float", 1000.0, 0.001, 62500000.0),
    "span_hz": ("Tracking span", "float", 20.0, 0.1, 1000000.0),
    "steps": ("Steps", "int", 50, 2, 2000),
    "dwell_s": ("Dwell per step", "float", 0.1, 0.01, 60.0),
    "amplitude_v": ("Amplitude", "float", 0.1, 0.0, 1.0),
    "offset_v": ("Offset", "float", 0.0, -1.0, 1.0),
    "phase_deg": ("Phase", "float", 0.0, -180.0, 180.0),
    "dx_um": ("X displacement", "float", 1.0, 0.001, 10000.0),
    "dy_um": ("Y displacement", "float", 1.0, 0.001, 10000.0),
    "sensitivity_v_per_um": ("Sensitivity", "float", 0.001, 1e-12, 1000.0),
    "threshold_v": ("Trigger threshold", "float", 0.01, 0.0, 20.0),
    "pretrigger_s": ("Pre-trigger", "float", 5.0, 0.1, 120.0),
    "posttrigger_s": ("Post-trigger", "float", 5.0, 0.1, 120.0),
    "output": ("Output", "choice", "out2", 0.0, 0.0),
    "waveform": ("Waveform", "choice", "sin", 0.0, 0.0),
    "sweep_scale": ("Sweep scale", "choice", "linear", 0.0, 0.0),
    "dio_pin": ("Digital pin", "choice", "DIO2_P", 0.0, 0.0),
    "dio_state": ("Digital state", "choice", "0", 0.0, 0.0),
    "ain_channel": ("Analog input", "choice", "AIN0", 0.0, 0.0),
}


OPERATION_FIELDS: dict[str, tuple[str, ...]] = {
    "XY response matrix": ("dx_um", "dy_um", "history_s"),
    "Detector offsets": ("duration_s",),
    "Displacement scale": ("sensitivity_v_per_um", "history_s"),
    "Noise-equivalent displacement": ("sensitivity_v_per_um", "fft_length"),
    "Spectrogram": ("fft_length", "history_s", "update_hz"),
    "Resonance tracker": ("frequency_hz", "span_hz", "fft_length", "history_s", "update_hz"),
    "Ringdown": ("frequency_hz", "duration_s", "amplitude_v", "output"),
    "Cross-spectrum and coherence": ("fft_length", "update_hz"),
    "Event recorder": ("threshold_v", "pretrigger_s", "posttrigger_s"),
    "Sine burst": ("frequency_hz", "amplitude_v", "offset_v", "phase_deg", "duration_s", "output"),
    "Frequency sweep": ("start_hz", "stop_hz", "steps", "dwell_s", "amplitude_v", "sweep_scale", "output"),
    "Chirp": ("start_hz", "stop_hz", "steps", "duration_s", "amplitude_v", "sweep_scale", "output"),
    "Multitone": ("amplitude_v", "output"),
    "Arbitrary waveform": ("amplitude_v", "output"),
    "Single-mode damping": ("frequency_hz", "span_hz", "amplitude_v", "phase_deg", "output"),
    "Phase optimization": ("frequency_hz", "amplitude_v", "steps", "dwell_s", "output"),
    "Closed-loop comparison": ("frequency_hz", "span_hz", "fft_length", "duration_s"),
    "RP oscilloscope": ("history_s",),
    "Signal generator": ("waveform", "frequency_hz", "amplitude_v", "offset_v", "phase_deg", "output"),
    "Analog and digital I/O": ("ain_channel", "dio_pin", "dio_state"),
    "Stream continuity": ("duration_s",),
    "Loopback test": ("frequency_hz", "amplitude_v", "duration_s", "output"),
}


UNAVAILABLE_REASON = {
    "Multitone": "Requires simultaneous FPGA/AWG waveform synthesis; the current server supports one waveform per output.",
    "Arbitrary waveform": "Requires a bounded waveform-upload protocol and board-side AWG support.",
    "Single-mode damping": "Requires deterministic FPGA feedback. PC/network feedback is intentionally blocked for safety.",
}


class AdvancedTab(QWidget):
    operation_changed = pyqtSignal(object)
    start_requested = pyqtSignal(object)
    stop_requested = pyqtSignal()
    capture_requested = pyqtSignal(str)
    save_requested = pyqtSignal()
    stop_all_requested = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self._fields: dict[str, QWidget] = {}
        self._last_result: dict[str, Any] = {}
        self._build_ui()
        self._category_changed(self.category_box.currentText())

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        toolbar = QFrame()
        toolbar.setObjectName("plotPanel")
        bar = QHBoxLayout(toolbar)
        self.category_box = QComboBox()
        self.category_box.addItems(OPERATIONS)
        self.operation_box = QComboBox()
        self.input_box = QComboBox()
        self.input_box.addItems(["In1", "In2", "Calibrated X", "Calibrated Y", "In1 - In2"])
        self.plot_mode_box = QComboBox()
        self.plot_mode_box.addItems(["Auto", "Time", "PSD", "Spectrogram", "XY", "Bode", "Phase space"])
        self.arm_check = QCheckBox("Arm outputs")
        self.start_btn = QPushButton("Start")
        self.start_btn.setObjectName("startButton")
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("stopButton")
        self.stop_all_btn = QPushButton("STOP ALL OUTPUTS")
        self.stop_all_btn.setObjectName("stopButton")
        for label, widget in (
            ("Category", self.category_box),
            ("Operation", self.operation_box),
            ("Input", self.input_box),
            ("Plot", self.plot_mode_box),
        ):
            bar.addWidget(QLabel(label))
            bar.addWidget(widget)
        bar.addWidget(self.arm_check)
        bar.addWidget(self.start_btn)
        bar.addWidget(self.stop_btn)
        bar.addWidget(self.stop_all_btn)
        root.addWidget(toolbar)

        body = QHBoxLayout()
        settings_frame = QFrame()
        settings_frame.setObjectName("rightPanel")
        settings_frame.setFixedWidth(330)
        settings_layout = QVBoxLayout(settings_frame)
        settings_layout.addWidget(QLabel("Operation settings"))
        self.form_host = QWidget()
        self.form = QFormLayout(self.form_host)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.form_host)
        settings_layout.addWidget(scroll, stretch=1)
        self.capture_box = QComboBox()
        self.capture_box.addItems(["center", "+x", "-x", "+y", "-y", "before", "after"])
        self.capture_btn = QPushButton("Capture point")
        self.save_btn = QPushButton("Save result...")
        settings_layout.addWidget(self.capture_box)
        settings_layout.addWidget(self.capture_btn)
        settings_layout.addWidget(self.save_btn)
        self.operation_status = QLabel("Idle")
        self.operation_status.setWordWrap(True)
        self.operation_status.setObjectName("mutedLabel")
        settings_layout.addWidget(self.operation_status)
        body.addWidget(settings_frame)

        plot_frame = QFrame()
        plot_frame.setObjectName("plotPanel")
        plot_layout = QVBoxLayout(plot_frame)
        self.graphics = pg.GraphicsLayoutWidget()
        self.plot_top = self.graphics.addPlot(row=0, col=0)
        self.plot_bottom = self.graphics.addPlot(row=1, col=0)
        self.plot_top.showGrid(x=True, y=True, alpha=0.2)
        self.plot_bottom.showGrid(x=True, y=True, alpha=0.2)
        self.curve_1 = self.plot_top.plot(pen=pg.mkPen("#2388ff", width=1.4))
        self.curve_2 = self.plot_top.plot(pen=pg.mkPen("#ff8a16", width=1.4))
        self.curve_3 = self.plot_bottom.plot(pen=pg.mkPen("#2bd46f", width=1.4))
        self.curve_4 = self.plot_bottom.plot(pen=pg.mkPen("#d7e36f", width=1.4))
        self.image_item = pg.ImageItem()
        self.plot_top.addItem(self.image_item)
        self.image_item.hide()
        plot_layout.addWidget(self.graphics)
        self.result_label = QLabel("No result")
        self.result_label.setWordWrap(True)
        plot_layout.addWidget(self.result_label)
        body.addWidget(plot_frame, stretch=1)
        root.addLayout(body, stretch=1)

        health = QGroupBox("GUI and stream health")
        health_grid = QGridLayout(health)
        self.health_labels: dict[str, QLabel] = {}
        for column, key in enumerate(("latency", "queue", "dropped", "memory", "buffer", "resources")):
            health_grid.addWidget(QLabel(key.replace("_", " ").title()), 0, column)
            value = QLabel("---")
            self.health_labels[key] = value
            health_grid.addWidget(value, 1, column)
        root.addWidget(health)

        self.category_box.currentTextChanged.connect(self._category_changed)
        self.operation_box.currentTextChanged.connect(self._operation_changed)
        self.plot_mode_box.currentTextChanged.connect(
            lambda _text: self.show_result(self._last_result)
            if self._last_result else None
        )
        self.start_btn.clicked.connect(self._start)
        self.stop_btn.clicked.connect(self.stop_requested.emit)
        self.stop_all_btn.clicked.connect(self.stop_all_requested.emit)
        self.capture_btn.clicked.connect(lambda: self.capture_requested.emit(self.capture_box.currentText()))
        self.save_btn.clicked.connect(self.save_requested.emit)

    def _category_changed(self, category: str) -> None:
        self.operation_box.blockSignals(True)
        self.operation_box.clear()
        self.operation_box.addItems(OPERATIONS.get(category, ()))
        self.operation_box.blockSignals(False)
        self._operation_changed(self.operation_box.currentText())

    def _clear_form(self) -> None:
        while self.form.rowCount():
            self.form.removeRow(0)
        self._fields.clear()

    def _operation_changed(self, operation: str) -> None:
        self._clear_form()
        for key in OPERATION_FIELDS.get(operation, ()):
            label, kind, default, minimum, maximum = FIELD_SPECS[key]
            if kind == "int":
                widget: QWidget = QSpinBox()
                widget.setRange(int(minimum), int(maximum))
                widget.setValue(int(default))
            elif kind == "float":
                widget = QDoubleSpinBox()
                widget.setDecimals(6)
                widget.setRange(float(minimum), float(maximum))
                widget.setValue(float(default))
            else:
                widget = QComboBox()
                choices = {
                    "output": ("out1", "out2"),
                    "waveform": ("sin", "square", "dc"),
                    "sweep_scale": ("linear", "log"),
                    "dio_pin": tuple(f"DIO{i}_P" for i in range(8)),
                    "dio_state": ("0", "1"),
                    "ain_channel": tuple(f"AIN{i}" for i in range(4)),
                }[key]
                widget.addItems(choices)
                widget.setCurrentText(str(default))
            self._fields[key] = widget
            self.form.addRow(label, widget)
        reason = UNAVAILABLE_REASON.get(operation)
        self.start_btn.setEnabled(reason is None)
        self.arm_check.setVisible(operation in OPERATIONS["Excitation"] or operation in OPERATIONS["Feedback"] or operation in ("Signal generator", "Loopback test"))
        self.capture_box.setVisible(operation in ("XY response matrix", "Closed-loop comparison"))
        self.capture_btn.setVisible(operation in ("XY response matrix", "Closed-loop comparison"))
        self.operation_status.setText(reason or "Ready")
        payload = self.settings()
        self.operation_changed.emit(payload)

    def settings(self) -> dict[str, Any]:
        values: dict[str, Any] = {
            "category": self.category_box.currentText(),
            "operation": self.operation_box.currentText(),
            "input": self.input_box.currentText(),
            "plot_mode": self.plot_mode_box.currentText(),
            "armed": self.arm_check.isChecked(),
        }
        for key, widget in self._fields.items():
            if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                values[key] = widget.value()
            elif isinstance(widget, QComboBox):
                values[key] = widget.currentText()
        return values

    def _start(self) -> None:
        settings = self.settings()
        if (settings["category"] in ("Excitation", "Feedback") or settings["operation"] in ("Signal generator", "Loopback test")) and not settings["armed"]:
            self.operation_status.setText("Tick Arm outputs before starting this operation.")
            return
        self.start_requested.emit(settings)

    def set_running(self, running: bool, message: str = "") -> None:
        self.start_btn.setEnabled(not running and self.operation_box.currentText() not in UNAVAILABLE_REASON)
        self.stop_btn.setEnabled(running)
        self.category_box.setEnabled(not running)
        self.operation_box.setEnabled(not running)
        self.input_box.setEnabled(not running)
        self.arm_check.setEnabled(not running)
        for widget in self._fields.values():
            widget.setEnabled(not running)
        self.operation_status.setText(message or ("Running" if running else "Idle"))

    def update_health(self, health: dict[str, str]) -> None:
        for key, value in health.items():
            if key in self.health_labels:
                self.health_labels[key].setText(value)

    def show_result(self, result: dict[str, Any]) -> None:
        self._last_result = result
        kind = str(result.get("kind", "time"))
        requested = self.plot_mode_box.currentText()
        if requested in ("XY", "Phase space"):
            first = np.asarray(result.get("y1", result.get("x", [])), dtype=float)
            second = np.asarray(result.get("y2", result.get("y", [])), dtype=float)
            count = min(first.size, second.size)
            if count:
                result = dict(result)
                result["x"] = first[:count]
                result["y"] = second[:count]
                kind = "xy"
        elif requested == "Time":
            kind = "time"
        elif requested in ("PSD", "Bode"):
            kind = "psd" if requested == "PSD" else "bode"
        elif requested == "Spectrogram" and "image" in result:
            kind = "spectrogram"
        self.image_item.hide()
        self.curve_1.setData([], [])
        self.curve_2.setData([], [])
        self.curve_3.setData([], [])
        self.curve_4.setData([], [])
        if kind == "spectrogram":
            image = np.asarray(result.get("image", []), dtype=float)
            if image.size:
                self.image_item.setImage(image.T, autoLevels=True)
                self.image_item.show()
            self.curve_3.setData(result.get("frequency", []), result.get("current_psd", []))
            self.plot_top.setLabel("bottom", "Time bins")
            self.plot_top.setLabel("left", "Frequency bins")
            self.plot_bottom.setLabel("bottom", "Frequency", units="Hz")
            self.plot_bottom.setLabel("left", "PSD", units="V²/Hz")
        elif kind in ("psd", "coherence", "bode"):
            x = result.get("x", [])
            self.curve_1.setData(x, result.get("y1", []))
            self.curve_2.setData(x, result.get("y2", []))
            self.curve_3.setData(x, result.get("y3", []))
            self.curve_4.setData(x, result.get("y4", []))
            axis_label = str(result.get("x_label", "Frequency"))
            axis_units = str(result.get("x_units", "Hz"))
            self.plot_top.setLabel("bottom", axis_label, units=axis_units)
        elif kind == "xy":
            self.curve_1.setData(result.get("x", []), result.get("y", []))
            self.plot_top.setLabel("bottom", "X")
            self.plot_top.setLabel("left", "Y")
        else:
            x = result.get("x", [])
            self.curve_1.setData(x, result.get("y1", []))
            self.curve_2.setData(x, result.get("y2", []))
            self.curve_3.setData(x, result.get("y3", []))
            self.curve_4.setData(x, result.get("y4", []))
            self.plot_top.setLabel("bottom", "Time", units="s")
        self.result_label.setText(str(result.get("summary", "Updated")))


class AdvancedProcessor(QObject):
    result_ready = pyqtSignal(object)
    status = pyqtSignal(str)
    frame_processed = pyqtSignal(float, int)

    def __init__(self) -> None:
        super().__init__()
        self.settings: dict[str, Any] = {}
        self.operation = ""
        self.running = False
        self._chunks1: deque[np.ndarray] = deque()
        self._chunks2: deque[np.ndarray] = deque()
        self._sample_count = 0
        self._fs = 1.0
        self._last_compute = 0.0
        self._spectrogram: deque[np.ndarray] = deque(maxlen=MAX_SPECTROGRAM_COLUMNS)
        self._track_t: deque[float] = deque(maxlen=MAX_TRACK_POINTS)
        self._track_f: deque[float] = deque(maxlen=MAX_TRACK_POINTS)
        self._track_a: deque[float] = deque(maxlen=MAX_TRACK_POINTS)
        self._captures: dict[str, tuple[float, float]] = {}
        self._capture_spectra: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._start_time = 0.0
        self._event_triggered = False
        self._event_trigger_time = 0.0
        self._offset_n = 0
        self._offset_mean = np.zeros(2)
        self._offset_m2 = np.zeros(2)
        self._last_end_index: int | None = None
        self._missing_samples = 0

    @pyqtSlot(object)
    def configure(self, settings: object) -> None:
        self.settings = dict(settings)
        operation = str(self.settings.get("operation", ""))
        if operation != self.operation:
            self.operation = operation
            self._reset_buffers()

    @pyqtSlot(object)
    def start(self, settings: object) -> None:
        self.configure(settings)
        self.running = True
        self._start_time = time.monotonic()
        self._reset_buffers(keep_captures=self.operation == "XY response matrix")
        self.status.emit(f"{self.operation} running")

    @pyqtSlot()
    def stop(self) -> None:
        self.running = False
        self.status.emit(f"{self.operation} stopped")

    @pyqtSlot(str)
    def capture(self, label: str) -> None:
        if self.operation == "Closed-loop comparison":
            f, p1, p2 = self._welch_pair()
            if not f.size:
                self.status.emit("Not enough samples for PSD capture")
                return
            self._capture_spectra[str(label)] = (f.copy(), p1.copy(), p2.copy())
            self.status.emit(f"Captured {label} PSD")
            if "before" in self._capture_spectra and "after" in self._capture_spectra:
                fb, b1, b2 = self._capture_spectra["before"]
                fa, a1, a2 = self._capture_spectra["after"]
                count = min(fb.size, fa.size, b1.size, a1.size, b2.size, a2.size)
                ratio1 = float(np.sum(a1[:count]) / max(np.sum(b1[:count]), np.finfo(float).tiny))
                ratio2 = float(np.sum(a2[:count]) / max(np.sum(b2[:count]), np.finfo(float).tiny))
                self.result_ready.emit({
                    "kind": "psd", "x": fb[:count],
                    "y1": b1[:count], "y2": a1[:count],
                    "y3": b2[:count], "y4": a2[:count],
                    "summary": f"Closed/open integrated PSD ratio: In1={ratio1:.4g}, In2={ratio2:.4g}",
                })
            return
        if not self._chunks1 or not self._chunks2:
            self.status.emit("No detector frame available for capture")
            return
        x = float(np.mean(self._chunks1[-1]))
        y = float(np.mean(self._chunks2[-1]))
        self._captures[str(label)] = (x, y)
        self.status.emit(f"Captured {label}: In1={x:.6g} V, In2={y:.6g} V")
        if self.operation == "XY response matrix":
            self._emit_xy_calibration()

    def _reset_buffers(self, keep_captures: bool = False) -> None:
        self._chunks1.clear()
        self._chunks2.clear()
        self._sample_count = 0
        self._spectrogram.clear()
        self._track_t.clear()
        self._track_f.clear()
        self._track_a.clear()
        self._event_triggered = False
        self._offset_n = 0
        self._offset_mean[:] = 0.0
        self._offset_m2[:] = 0.0
        self._last_end_index = None
        self._missing_samples = 0
        if not keep_captures:
            self._captures.clear()
            self._capture_spectra.clear()

    @pyqtSlot(object)
    def process_frame(self, packet: object) -> None:
        started = time.perf_counter()
        data = dict(packet)
        ch1 = np.asarray(data.get("ch1", []), dtype=float)
        ch2 = np.asarray(data.get("ch2", []), dtype=float)
        self._fs = max(float(data.get("fs", 1.0)), 1.0)
        if ch1.size or ch2.size:
            self._append_bounded(ch1, ch2)
        self._update_continuity(data, max(ch1.size, ch2.size))
        if self.running:
            try:
                self._process_operation(ch1, ch2)
            except Exception as exc:
                self.status.emit(f"Advanced analysis error: {exc}")
        self.frame_processed.emit((time.perf_counter() - started) * 1000.0, self._sample_count)

    def _append_bounded(self, ch1: np.ndarray, ch2: np.ndarray) -> None:
        if ch1.size:
            self._chunks1.append(ch1.copy())
        if ch2.size:
            self._chunks2.append(ch2.copy())
        self._sample_count += max(ch1.size, ch2.size)
        requested_s = max(
            float(self.settings.get("history_s", 30.0)),
            float(self.settings.get("pretrigger_s", 0.0)) + float(self.settings.get("posttrigger_s", 0.0)),
            float(self.settings.get("duration_s", 0.0)),
        )
        limit = min(MAX_ADVANCED_SAMPLES, max(4096, int(requested_s * self._fs)))
        while self._sample_count > limit and self._chunks1:
            removed = self._chunks1.popleft().size
            if self._chunks2:
                self._chunks2.popleft()
            self._sample_count -= removed

    @staticmethod
    def _tail(chunks: deque[np.ndarray], count: int) -> np.ndarray:
        if not chunks or count <= 0:
            return np.array([], dtype=float)
        values = np.concatenate(tuple(chunks))
        return values[-count:]

    def _selected(self, ch1: np.ndarray, ch2: np.ndarray) -> np.ndarray:
        source = str(self.settings.get("input", "In1"))
        if source in ("In2", "Calibrated Y"):
            return ch2
        if source == "In1 - In2":
            count = min(ch1.size, ch2.size)
            return ch1[:count] - ch2[:count]
        return ch1

    def _ready(self) -> bool:
        rate = max(float(self.settings.get("update_hz", 2.0)), 0.1)
        now = time.monotonic()
        if now - self._last_compute < 1.0 / rate:
            return False
        self._last_compute = now
        return True

    def _process_operation(self, ch1: np.ndarray, ch2: np.ndarray) -> None:
        op = self.operation
        if op == "Detector offsets":
            self._process_offsets(ch1, ch2)
        elif op == "XY response matrix":
            if self._ready():
                self._emit_xy_calibration()
        elif op in ("Displacement scale", "RP oscilloscope"):
            self._emit_time_trace(op == "Displacement scale")
        elif op == "Noise-equivalent displacement":
            self._emit_ned()
        elif op == "Spectrogram":
            self._emit_spectrogram()
        elif op == "Resonance tracker":
            self._emit_tracker()
        elif op == "Ringdown":
            self._emit_ringdown()
        elif op == "Cross-spectrum and coherence":
            self._emit_cross_spectrum()
        elif op == "Event recorder":
            self._process_event(ch1, ch2)
        elif op == "Stream continuity":
            if self._ready():
                self._emit_continuity()
        elif op in ("Loopback test", "Phase optimization"):
            self._emit_loopback()
        elif op == "Closed-loop comparison":
            self._emit_cross_spectrum()
        elif self._ready():
            self._emit_time_trace(False)

    def _process_offsets(self, ch1: np.ndarray, ch2: np.ndarray) -> None:
        count = min(ch1.size, ch2.size)
        if count == 0:
            return
        batch = np.column_stack((ch1[:count], ch2[:count]))
        batch_n = batch.shape[0]
        batch_mean = batch.mean(axis=0)
        batch_m2 = ((batch - batch_mean) ** 2).sum(axis=0)
        if self._offset_n == 0:
            self._offset_n = batch_n
            self._offset_mean = batch_mean
            self._offset_m2 = batch_m2
        else:
            total = self._offset_n + batch_n
            delta = batch_mean - self._offset_mean
            self._offset_m2 += batch_m2 + delta * delta * self._offset_n * batch_n / total
            self._offset_mean += delta * batch_n / total
            self._offset_n = total
        if self._ready():
            std = np.sqrt(self._offset_m2 / max(self._offset_n - 1, 1))
            self.result_ready.emit({
                "kind": "time", "x": [0, 1],
                "y1": [self._offset_mean[0], self._offset_mean[0]],
                "y2": [self._offset_mean[1], self._offset_mean[1]],
                "summary": f"Offsets: In1={self._offset_mean[0]:.6g}±{std[0]:.3g} V; In2={self._offset_mean[1]:.6g}±{std[1]:.3g} V; N={self._offset_n}",
            })

    def _emit_xy_calibration(self) -> None:
        required = ("center", "+x", "-x", "+y", "-y")
        if not all(key in self._captures for key in required):
            missing = ", ".join(key for key in required if key not in self._captures)
            self.result_ready.emit({"kind": "xy", "summary": f"Capture remaining points: {missing}"})
            return
        dx = max(float(self.settings.get("dx_um", 1.0)), 1e-12)
        dy = max(float(self.settings.get("dy_um", 1.0)), 1e-12)
        px, mx = np.array(self._captures["+x"]), np.array(self._captures["-x"])
        py, my = np.array(self._captures["+y"]), np.array(self._captures["-y"])
        matrix = np.column_stack(((px - mx) / (2 * dx), (py - my) / (2 * dy)))
        condition = float(np.linalg.cond(matrix))
        determinant = float(np.linalg.det(matrix))
        points = np.array([self._captures[key] for key in required])
        self.result_ready.emit({
            "kind": "xy", "x": points[:, 0], "y": points[:, 1],
            "matrix": matrix.tolist(),
            "summary": f"M=[[{matrix[0,0]:.4g}, {matrix[0,1]:.4g}], [{matrix[1,0]:.4g}, {matrix[1,1]:.4g}]] V/µm; det={determinant:.4g}; condition={condition:.3g}",
        })

    def _emit_time_trace(self, calibrated: bool) -> None:
        if not self._ready():
            return
        count = min(self._sample_count, 20000)
        a = self._tail(self._chunks1, count)
        b = self._tail(self._chunks2, count)
        if not a.size:
            return
        scale = 1.0
        units = "V"
        if calibrated:
            scale = 1.0 / max(float(self.settings.get("sensitivity_v_per_um", 1.0)), 1e-12)
            units = "µm"
        t = np.arange(a.size, dtype=float) / self._fs
        self.result_ready.emit({"kind": "time", "x": t, "y1": a * scale, "y2": b[:a.size] * scale, "summary": f"{a.size} points at {self._fs:.6g} Sa/s ({units})"})

    def _welch_pair(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nfft = int(self.settings.get("fft_length", 4096))
        count = min(self._sample_count, max(nfft, 2 * nfft))
        a = self._tail(self._chunks1, count)
        b = self._tail(self._chunks2, count)
        nperseg = min(nfft, a.size, b.size)
        if nperseg < 64:
            return np.array([]), np.array([]), np.array([])
        f, p1 = welch(a, fs=self._fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, detrend="constant", scaling="density")
        _, p2 = welch(b, fs=self._fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, detrend="constant", scaling="density")
        return f, p1, p2

    def _emit_ned(self) -> None:
        if not self._ready():
            return
        f, p1, p2 = self._welch_pair()
        if not f.size:
            return
        sensitivity = max(float(self.settings.get("sensitivity_v_per_um", 1.0)), 1e-12)
        asd1 = np.sqrt(np.maximum(p1, 0)) / sensitivity
        asd2 = np.sqrt(np.maximum(p2, 0)) / sensitivity
        median = float(np.median(asd1[1:])) if asd1.size > 1 else float("nan")
        self.result_ready.emit({"kind": "psd", "x": f, "y1": asd1, "y2": asd2, "summary": f"Median In1 noise-equivalent displacement: {median * 1000:.4g} nm/√Hz"})

    def _emit_spectrogram(self) -> None:
        if not self._ready():
            return
        f, p1, _ = self._welch_pair()
        if not f.size:
            return
        if f.size > MAX_SPECTROGRAM_BINS:
            indices = np.linspace(
                0, f.size - 1, MAX_SPECTROGRAM_BINS, dtype=int
            )
            f = f[indices]
            p1 = p1[indices]
        self._spectrogram.append(10.0 * np.log10(np.maximum(p1, np.finfo(float).tiny)))
        image = np.vstack(tuple(self._spectrogram))
        self.result_ready.emit({"kind": "spectrogram", "image": image, "frequency": f, "current_psd": p1, "summary": f"Spectrogram: {len(self._spectrogram)}/{MAX_SPECTROGRAM_COLUMNS} bounded columns"})

    def _emit_tracker(self) -> None:
        if not self._ready():
            return
        f, p1, _ = self._welch_pair()
        if not f.size:
            return
        center = float(self.settings.get("frequency_hz", 100.0))
        half = float(self.settings.get("span_hz", 20.0)) / 2.0
        mask = (f >= center - half) & (f <= center + half)
        if not np.any(mask):
            return
        indices = np.flatnonzero(mask)
        idx = int(indices[np.argmax(p1[mask])])
        peak_f = float(f[idx])
        peak_a = float(p1[idx])
        self._track_t.append(time.monotonic() - self._start_time)
        self._track_f.append(peak_f)
        self._track_a.append(peak_a)
        self.result_ready.emit({"kind": "time", "x": np.asarray(self._track_t), "y1": np.asarray(self._track_f), "y3": np.asarray(self._track_a), "summary": f"Tracked resonance: {peak_f:.6g} Hz; PSD={peak_a:.4g} V²/Hz"})

    def _emit_ringdown(self) -> None:
        duration = float(self.settings.get("duration_s", 10.0))
        if time.monotonic() - self._start_time < duration or not self._ready():
            return
        count = min(self._sample_count, int(duration * self._fs), MAX_ADVANCED_SAMPLES)
        a = self._tail(self._chunks1, count)
        if a.size < 128:
            return
        envelope = np.abs(hilbert(a - np.mean(a)))
        smooth = max(1, int(self._fs / max(float(self.settings.get("frequency_hz", 100.0)), 1.0)))
        if smooth > 1:
            envelope = np.convolve(envelope, np.ones(smooth) / smooth, mode="same")
        t = np.arange(a.size) / self._fs
        mask = (envelope > np.percentile(envelope, 10)) & np.isfinite(envelope)
        slope, intercept = np.polyfit(t[mask], np.log(np.maximum(envelope[mask], np.finfo(float).tiny)), 1)
        tau = -1.0 / slope if slope < 0 else float("inf")
        f0 = float(self.settings.get("frequency_hz", 100.0))
        q = math.pi * f0 * tau
        fit = np.exp(intercept + slope * t)
        self.result_ready.emit({"kind": "time", "x": t, "y1": a, "y3": envelope, "y4": fit, "summary": f"Amplitude decay τ={tau:.6g} s; Q=πf₀τ={q:.6g}"})
        self.running = False

    def _emit_cross_spectrum(self) -> None:
        if not self._ready():
            return
        nfft = int(self.settings.get("fft_length", 4096))
        count = min(self._sample_count, max(nfft, 2 * nfft))
        a, b = self._tail(self._chunks1, count), self._tail(self._chunks2, count)
        nperseg = min(nfft, a.size, b.size)
        if nperseg < 64:
            return
        f, coh = coherence(a, b, fs=self._fs, nperseg=nperseg, noverlap=nperseg // 2)
        _, cross = csd(a, b, fs=self._fs, nperseg=nperseg, noverlap=nperseg // 2)
        self.result_ready.emit({"kind": "coherence", "x": f, "y1": np.abs(cross), "y3": coh, "y4": np.angle(cross, deg=True), "summary": f"Cross-spectrum/coherence from {nperseg}-point Welch segments"})

    def _process_event(self, ch1: np.ndarray, ch2: np.ndarray) -> None:
        selected = self._selected(ch1, ch2)
        threshold = float(self.settings.get("threshold_v", 0.01))
        now = time.monotonic()
        if not self._event_triggered and selected.size and np.max(np.abs(selected)) >= threshold:
            self._event_triggered = True
            self._event_trigger_time = now
            self.status.emit(f"Event triggered at {np.max(np.abs(selected)):.4g} V")
        post = float(self.settings.get("posttrigger_s", 5.0))
        if self._event_triggered and now - self._event_trigger_time >= post:
            count = min(self._sample_count, MAX_ADVANCED_SAMPLES)
            a, b = self._tail(self._chunks1, count), self._tail(self._chunks2, count)
            t = np.arange(a.size) / self._fs - post
            self.result_ready.emit({"kind": "time", "x": t, "y1": a, "y2": b[:a.size], "event_data": {"fs": self._fs, "ch1": a, "ch2": b[:a.size]}, "summary": f"Event record complete: {a.size} samples, pre/post history bounded to {MAX_ADVANCED_SAMPLES} samples"})
            self.running = False

    def _update_continuity(self, packet: dict[str, Any], frame_count: int) -> None:
        end = packet.get("end_sample_index")
        if end is None:
            end = packet.get("sample_index")
        try:
            current = int(end)
        except (TypeError, ValueError):
            return
        if self._last_end_index is not None and frame_count > 0:
            expected = self._last_end_index + frame_count
            if current > expected:
                self._missing_samples += current - expected
        self._last_end_index = current

    def _emit_continuity(self) -> None:
        elapsed = max(time.monotonic() - self._start_time, 1e-9)
        self.result_ready.emit({"kind": "time", "x": [0, elapsed], "y1": [self._missing_samples, self._missing_samples], "summary": f"Stream continuity: {self._missing_samples} missing samples detected in {elapsed:.3f} s"})

    def _emit_loopback(self) -> None:
        if not self._ready():
            return
        frequency = float(self.settings.get("frequency_hz", 100.0))
        duration = min(float(self.settings.get("duration_s", 2.0)), 10.0)
        count = min(self._sample_count, int(duration * self._fs))
        a = self._tail(self._chunks1, count)
        b = self._tail(self._chunks2, count)
        if min(a.size, b.size) < 64:
            return
        t = np.arange(min(a.size, b.size)) / self._fs
        ref = np.exp(-2j * np.pi * frequency * t)
        z1 = 2.0 * np.mean(a[:t.size] * ref)
        z2 = 2.0 * np.mean(b[:t.size] * ref)
        gain = abs(z2) / max(abs(z1), np.finfo(float).tiny)
        phase = np.angle(z2 / z1, deg=True) if abs(z1) else float("nan")
        self.result_ready.emit({"kind": "time", "x": t[-20000:], "y1": a[-20000:], "y2": b[-20000:], "summary": f"Loopback at {frequency:.6g} Hz: gain In2/In1={gain:.6g}, phase={phase:.3f}°"})


class AdvancedSaveWorker(QObject):
    finished = pyqtSignal(bool, str)

    @pyqtSlot(object)
    def save(self, payload: object) -> None:
        data = dict(payload)
        filename = str(data.pop("filename"))
        try:
            np.savez_compressed(filename, **data)
            self.finished.emit(True, f"Saved Advanced result: {filename}")
        except Exception as exc:
            self.finished.emit(False, f"Advanced save failed: {exc}")


class AdvancedHardwareWorker(QObject):
    progress = pyqtSignal(object)
    finished = pyqtSignal(bool, str)

    def __init__(self) -> None:
        super().__init__()
        self._stop_event = Event()
        self._active_output = "out2"

    def request_stop(self) -> None:
        self._stop_event.set()

    @pyqtSlot(object)
    def run_operation(self, payload: object) -> None:
        settings = dict(payload)
        operation = str(settings.get("operation", ""))
        backend: NativeFpgaBackend | None = None
        self._stop_event.clear()
        output = str(settings.get("output", "out2"))
        self._active_output = output
        stop_after = operation not in ("Signal generator", "Analog and digital I/O")
        try:
            backend = NativeFpgaBackend(
                host=str(settings["host"]),
                port=int(settings["port"]),
                timeout_s=3.0,
            )
            backend.connect()
            if operation in ("Sine burst", "Loopback test", "Ringdown"):
                backend.configure_asg(
                    module="asg0" if output == "out1" else "asg1",
                    waveform="sin",
                    frequency_hz=float(settings.get("frequency_hz", 100.0)),
                    amplitude_v=float(settings.get("amplitude_v", 0.1)),
                    offset_v=float(settings.get("offset_v", 0.0)),
                    output_direct=output,
                    start_phase_deg=float(settings.get("phase_deg", 0.0)),
                )
                duration = float(settings.get("duration_s", 1.0))
                if operation == "Ringdown":
                    duration = min(duration * 0.25, 5.0)
                self.progress.emit({"operation": operation, "fraction": 0.0, "message": f"{operation} excitation running"})
                self._stop_event.wait(max(duration, 0.01))
                backend.stop_asg(module="asg0" if output == "out1" else "asg1", output_direct=output)
                stop_after = False
                self.finished.emit(True, f"{operation} excitation complete; output stopped")
                return
            if operation in ("Frequency sweep", "Chirp"):
                start = max(float(settings.get("start_hz", 10.0)), 0.001)
                stop = max(float(settings.get("stop_hz", 1000.0)), 0.001)
                steps = max(int(settings.get("steps", 50)), 2)
                if str(settings.get("sweep_scale", "linear")) == "log":
                    frequencies = np.geomspace(start, stop, steps)
                else:
                    frequencies = np.linspace(start, stop, steps)
                dwell = float(settings.get("dwell_s", 0.1))
                if operation == "Chirp":
                    dwell = float(settings.get("duration_s", 10.0)) / steps
                for index, frequency in enumerate(frequencies):
                    if self._stop_event.is_set():
                        break
                    backend.configure_asg(
                        module="asg0" if output == "out1" else "asg1",
                        waveform="sin",
                        frequency_hz=float(frequency),
                        amplitude_v=float(settings.get("amplitude_v", 0.1)),
                        output_direct=output,
                    )
                    self._stop_event.wait(max(dwell, 0.01))
                    self.progress.emit({"operation": operation, "fraction": (index + 1) / steps, "frequency_hz": float(frequency), "message": f"{frequency:.6g} Hz ({index + 1}/{steps})"})
                backend.stop_asg(module="asg0" if output == "out1" else "asg1", output_direct=output)
                stop_after = False
                self.finished.emit(True, f"{operation} {'stopped' if self._stop_event.is_set() else 'complete'}; output stopped")
                return
            if operation == "Phase optimization":
                steps = max(int(settings.get("steps", 36)), 2)
                for index, phase in enumerate(np.linspace(-180.0, 180.0, steps, endpoint=False)):
                    if self._stop_event.is_set():
                        break
                    backend.configure_asg(
                        module="asg0" if output == "out1" else "asg1",
                        waveform="sin",
                        frequency_hz=float(settings.get("frequency_hz", 100.0)),
                        amplitude_v=float(settings.get("amplitude_v", 0.1)),
                        output_direct=output,
                        start_phase_deg=float(phase),
                    )
                    self._stop_event.wait(max(float(settings.get("dwell_s", 0.1)), 0.01))
                    self.progress.emit({"operation": operation, "fraction": (index + 1) / steps, "phase_deg": float(phase), "message": f"Phase {phase:.1f}° ({index + 1}/{steps})"})
                backend.stop_asg(module="asg0" if output == "out1" else "asg1", output_direct=output)
                stop_after = False
                self.finished.emit(True, "Phase scan complete; output stopped")
                return
            if operation == "Signal generator":
                backend.configure_asg(
                    module="asg0" if output == "out1" else "asg1",
                    waveform=str(settings.get("waveform", "sin")),
                    frequency_hz=float(settings.get("frequency_hz", 100.0)),
                    amplitude_v=float(settings.get("amplitude_v", 0.1)),
                    offset_v=float(settings.get("offset_v", 0.0)),
                    output_direct=output,
                    start_phase_deg=float(settings.get("phase_deg", 0.0)),
                )
                self.finished.emit(True, f"Signal generator running on {output}; use Stop to disable it")
                return
            if operation == "Analog and digital I/O":
                channel_name = str(settings.get("ain_channel", "AIN0"))
                pin = str(settings.get("dio_pin", "DIO2_P"))
                state = str(settings.get("dio_state", "0")) == "1"
                backend.set_dio(pin, state)
                value = backend.read_slow(int(channel_name.removeprefix("AIN")))
                self.progress.emit({"operation": operation, "fraction": 1.0, "ain": value, "message": f"{channel_name}={value:.6g} V; {pin}={int(state)}"})
                self.finished.emit(True, f"I/O operation complete: {channel_name}={value:.6g} V")
                return
            self.finished.emit(True, f"{operation} uses acquisition analysis only")
        except Exception as exc:
            self.finished.emit(False, f"{operation} failed: {exc}")
        finally:
            if backend is not None:
                if stop_after:
                    try:
                        backend.stop_asg(module="asg0" if output == "out1" else "asg1", output_direct=output)
                    except Exception:
                        pass
                backend.close()

    @pyqtSlot(object)
    def stop_output(self, payload: object) -> None:
        settings = dict(payload)
        backend: NativeFpgaBackend | None = None
        try:
            output = str(settings.get("output", self._active_output))
            backend = NativeFpgaBackend(
                host=str(settings["host"]),
                port=int(settings["port"]),
                timeout_s=3.0,
            )
            backend.connect()
            backend.stop_asg(module="asg0" if output == "out1" else "asg1", output_direct=output)
            self.finished.emit(True, f"{output} stopped")
        except Exception as exc:
            self.finished.emit(False, f"Output stop failed: {exc}")
        finally:
            if backend is not None:
                backend.close()
