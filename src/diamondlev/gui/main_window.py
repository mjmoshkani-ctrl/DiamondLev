from __future__ import annotations

import csv
import logging
import os
import time
from collections import deque
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QObject, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QDial,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QAbstractSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from diamondlev import APP_VERSION
from diamondlev.analysis.fft import compute_fft, find_peak
from diamondlev.fpga import NativeFpgaBackend, NativeFpgaError
from diamondlev.fpga.registers import DEFAULT_MONITOR_PORT
from diamondlev.hardware.acquisition import AcquisitionSettings, AcquisitionWorker, SlowMonitorWorker
from diamondlev.gui.lockin_tab import LockInTab


LASER_ENABLE_PIN = "DIO1_P"
MAX_TIME_PLOT_SAMPLES = 20000
MAX_PHASE_POINTS = 5000
MAX_FFT_SAMPLES = 262_144
MAX_LIVE_FFT_SAMPLES = 32_768
ACQUISITION_STALL_S = 5.0
MAX_TREND_POINTS = 20000
MAX_LIVE_ROLLING_POINTS = 50000
LASER_POWER_MW_PER_V = 2.50 / 0.460
LIVE_PLOT_UPDATE_INTERVAL_S = 1.0 / 30.0
MONITOR_PLOT_UPDATE_INTERVAL_S = 1.0 / 15.0


logger = logging.getLogger("diamondlev")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


class SteppedScopeDial(QWidget):
    currentIndexChanged = pyqtSignal(int)

    def __init__(
        self,
        title: str,
        items: list[tuple[str, float]],
        current_text: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._items = list(items)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(2)

        title_label = QLabel(title)
        title_label.setObjectName("scopeDialTitle")
        title_label.setAlignment(pg.QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title_label)

        self.dial = QDial()
        self.dial.setObjectName("scopeDial")
        self.dial.setNotchesVisible(True)
        self.dial.setWrapping(False)
        self.dial.setRange(0, max(0, len(self._items) - 1))
        self.dial.setMinimumSize(82, 82)
        self.dial.setMaximumSize(104, 104)
        layout.addWidget(
            self.dial,
            alignment=pg.QtCore.Qt.AlignmentFlag.AlignHCenter,
        )

        self.value_label = QLabel()
        self.value_label.setObjectName("scopeDialValue")
        self.value_label.setAlignment(pg.QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.value_label)

        self.dial.valueChanged.connect(self._dial_changed)
        self.setCurrentText(current_text)

    def _dial_changed(self, index: int) -> None:
        self._update_label()
        self.currentIndexChanged.emit(index)

    def _update_label(self) -> None:
        if self._items:
            self.value_label.setText(self._items[self.dial.value()][0])
        else:
            self.value_label.setText("---")

    def currentData(self) -> float | None:
        return self._items[self.dial.value()][1] if self._items else None

    def currentText(self) -> str:
        return self._items[self.dial.value()][0] if self._items else ""

    def setCurrentText(self, text: str) -> None:
        for index, (label, _value) in enumerate(self._items):
            if label == text:
                self.setCurrentIndex(index)
                return
        self._update_label()

    def setCurrentIndex(self, index: int) -> None:
        if not self._items:
            return
        self.dial.setValue(max(0, min(int(index), self.count() - 1)))
        self._update_label()

    def count(self) -> int:
        return len(self._items)

    def itemData(self, index: int) -> float | None:
        if 0 <= index < len(self._items):
            return self._items[index][1]
        return None


class ContinuousScopeDial(QWidget):
    valueChanged = pyqtSignal(float)

    def __init__(
        self,
        title: str,
        minimum: float,
        maximum: float,
        value: float = 0.0,
        decimals: int = 2,
        suffix: str = "",
        steps: int = 400,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._minimum = float(minimum)
        self._maximum = float(maximum)
        self._decimals = int(decimals)
        self._suffix = str(suffix)
        self._steps = max(20, int(steps))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(2)

        title_label = QLabel(title)
        title_label.setObjectName("scopeDialTitle")
        title_label.setAlignment(pg.QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title_label)

        self.dial = QDial()
        self.dial.setObjectName("scopeDial")
        self.dial.setNotchesVisible(True)
        self.dial.setWrapping(False)
        self.dial.setRange(0, self._steps)
        self.dial.setMinimumSize(82, 82)
        self.dial.setMaximumSize(104, 104)
        layout.addWidget(
            self.dial,
            alignment=pg.QtCore.Qt.AlignmentFlag.AlignHCenter,
        )

        self.value_label = QLabel()
        self.value_label.setObjectName("scopeDialValue")
        self.value_label.setAlignment(pg.QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.value_label)

        self.dial.valueChanged.connect(self._dial_changed)
        self.setValue(value)

    def _position_to_value(self, position: int) -> float:
        fraction = float(position) / float(self._steps)
        return self._minimum + fraction * (self._maximum - self._minimum)

    def _value_to_position(self, value: float) -> int:
        fraction = (float(value) - self._minimum) / (
            self._maximum - self._minimum
        )
        return int(round(max(0.0, min(1.0, fraction)) * self._steps))

    def _dial_changed(self, position: int) -> None:
        value = self._position_to_value(position)
        self._update_label(value)
        self.valueChanged.emit(value)

    def _update_label(self, value: float | None = None) -> None:
        if value is None:
            value = self.value()
        self.value_label.setText(
            f"{value:.{self._decimals}f}{self._suffix}"
        )

    def value(self) -> float:
        return self._position_to_value(self.dial.value())

    def setValue(self, value: float) -> None:
        self.dial.setValue(self._value_to_position(value))
        self._update_label()


class RedPitayaStartupWorker(QObject):
    """Connect to the DiamondLev native server.

    This worker intentionally does not use SCPI.  It validates the native
    server with PING/IDN and returns a connected NativeFpgaBackend object.
    """

    status = pyqtSignal(str)
    finished = pyqtSignal(bool, str, object)

    def __init__(
        self,
        host: str,
        username: str | None = None,
        password: str | None = None,
        key_filename: str | None = None,
        command: str = "",
        scpi_port: int = DEFAULT_MONITOR_PORT,
        timeout_s: float = 8.0,
    ) -> None:
        super().__init__()
        self.host = host
        self.port = scpi_port if scpi_port != 5000 else DEFAULT_MONITOR_PORT
        self.timeout_s = timeout_s

    @pyqtSlot()
    def run(self) -> None:
        backend: NativeFpgaBackend | None = None
        try:
            self.status.emit("Checking native server...")
            backend = NativeFpgaBackend(
                host=self.host,
                port=self.port,
                timeout_s=max(1.0, min(3.0, self.timeout_s)),
            )
            backend.connect()
            ident = backend.identify()
            try:
                ain0 = backend.read_slow(0)
                self.status.emit(f"Native server ready | AIN0 {ain0:.4g} V")
            except Exception:
                logger.exception("native AIN0 probe failed")
                self.status.emit("Native server ready | AIN0 unavailable")
            self.finished.emit(True, f"Native connected | {ident}", backend)
        except Exception as exc:
            logger.exception("native server connect failed")
            if backend is not None:
                backend.close()
            self.finished.emit(
                False,
                f"Native server not reachable on {self.host}:{self.port}: {exc}",
                None,
            )


class CsvLogWorker(QObject):
    status = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.csv_file: Any | None = None
        self.csv_writer: Any | None = None

    @pyqtSlot(str)
    def start(self, filename: str) -> None:
        try:
            self.stop()
            self.csv_file = open(filename, "w", newline="", encoding="utf-8")
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow(
                [
                    "record_type",
                    "time",
                    "in1_mean_V",
                    "in1_rms_V",
                    "in2_mean_V",
                    "in2_rms_V",
                    "monitor_pd_voltage_V",
                    "laser_power_mW",
                    "sample_rate_Hz",
                    "laser_state",
                    "monitor_sample_index",
                    "monitor_request_duration_s",
                ]
            )
            self.status.emit(f"Logging to {filename}")
            logger.info("logging start filename=%s", filename)
        except Exception as exc:
            self.error.emit(f"Logging error: {exc}")
            logger.exception("logging start failed")

    @pyqtSlot(object)
    def write_row(self, row: object) -> None:
        if self.csv_writer is None:
            return
        t0 = time.perf_counter()
        try:
            self.csv_writer.writerow(row)
            if self.csv_file:
                self.csv_file.flush()
            logger.debug("logging write %.3f ms", (time.perf_counter() - t0) * 1000.0)
        except Exception as exc:
            self.error.emit(f"Logging write error: {exc}")
            logger.exception("logging write failed")

    @pyqtSlot()
    def stop(self) -> None:
        if self.csv_file:
            try:
                self.csv_file.close()
            except Exception:
                logger.exception("logging close failed")
        self.csv_file = None
        self.csv_writer = None
        self.status.emit("Not logging")
        logger.info("logging stop")


class SpectrumProcessingWorker(QObject):
    result_ready = pyqtSignal(object)
    status = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.duration_s = 10
        self.averaging = False
        self.average_count = 4
        self.window = "hann"
        self.fmin = 1.0
        self.fmax = 200.0
        self.log_amplitude = True
        self.latest_fs = np.nan

        # These buffers contain reconstructed, non-overlapping samples.
        self.ch1_chunks: deque[np.ndarray] = deque()
        self.ch2_chunks: deque[np.ndarray] = deque()
        self.avg_amps_ch1: deque[np.ndarray] = deque(maxlen=4)
        self.avg_amps_ch2: deque[np.ndarray] = deque(maxlen=4)

        self.collected_samples = 0
        self.collection_complete = False
        self.record_stride = 1
        self.armed = False

        # Packet timing used to estimate how many genuinely new samples are
        # present at the tail of each newest-chunk stream frame.
        self._last_packet_timestamp: float | None = None
        self._last_stream_end_sample_index: int | None = None
        self._first_packet = True
        self._duplicate_samples_discarded = 0
        self._gap_events = 0

    @pyqtSlot(object)
    def update_settings(self, settings: object) -> None:
        try:
            data = dict(settings)
            previous_duration = self.duration_s
            self.duration_s = int(data["duration_s"])
            self.averaging = bool(data["averaging"])
            self.average_count = max(1, int(data["average_count"]))
            self.window = str(data["window"])
            self.fmin = float(data["fmin"])
            self.fmax = float(data["fmax"])
            self.log_amplitude = bool(data["log_amplitude"])
            self.avg_amps_ch1 = deque(
                self.avg_amps_ch1, maxlen=self.average_count
            )
            self.avg_amps_ch2 = deque(
                self.avg_amps_ch2, maxlen=self.average_count
            )
            if self.duration_s != previous_duration:
                self._reset_collection()
                self._emit_clear()
            elif self.collection_complete:
                self._emit_completed_fft()
            logger.info(
                "spectrum settings duration=%s averaging=%s avg_count=%s "
                "window=%s span=%s-%s",
                self.duration_s,
                self.averaging,
                self.average_count,
                self.window,
                self.fmin,
                self.fmax,
            )
        except Exception as exc:
            self.error.emit(f"Spectrum settings error: {exc}")
            logger.exception("spectrum settings failed")

    @pyqtSlot()
    def clear(self) -> None:
        self._reset_collection()
        self._emit_clear()
        logger.info("spectrum clear")

    @pyqtSlot()
    def start_collection(self) -> None:
        self._reset_collection()
        self.armed = True
        self.result_ready.emit(
            {
                "clear": False,
                "progress": 0,
                "elapsed_s": 0.0,
                "duration_s": self.duration_s,
                "progress_only": True,
                "messages": [
                    f"Collecting {self._format_seconds(self.duration_s)} "
                    "contiguous record"
                ],
            }
        )
        logger.info("spectrum collection start duration=%s", self.duration_s)

    def _reset_collection(self) -> None:
        self.ch1_chunks.clear()
        self.ch2_chunks.clear()
        self.avg_amps_ch1.clear()
        self.avg_amps_ch2.clear()
        self.collected_samples = 0
        self.collection_complete = False
        self.record_stride = 1
        self.armed = False
        self._last_packet_timestamp = None
        self._last_stream_end_sample_index = None
        self._first_packet = True
        self._duplicate_samples_discarded = 0
        self._gap_events = 0

    def _emit_clear(self) -> None:
        self.result_ready.emit(
            {
                "clear": True,
                "progress": 0,
                "elapsed_s": 0.0,
                "duration_s": self.duration_s,
                "messages": ["Peaks: ---"],
            }
        )

    @pyqtSlot(object)
    def process_frame(self, packet: object) -> None:
        t0 = time.perf_counter()
        try:
            if not self.armed or self.collection_complete:
                return

            data = dict(packet)
            ch1 = np.asarray(
                data.get("ch1", np.array([], dtype=float)), dtype=float
            )
            ch2 = np.asarray(
                data.get("ch2", np.array([], dtype=float)), dtype=float
            )
            fs = float(data.get("fs", np.nan))
            timestamp = float(data.get("timestamp", time.time()))
            if not np.isfinite(fs) or fs <= 0:
                return

            self.latest_fs = fs
            frame_length = max(ch1.size, ch2.size)
            if frame_length <= 0:
                return

            new_count, gap_detected = self._new_sample_count(
                data=data,
                timestamp=timestamp,
                fs=fs,
                frame_length=frame_length,
            )
            if new_count <= 0:
                return
            if gap_detected:
                self.ch1_chunks.clear()
                self.ch2_chunks.clear()
                self.collected_samples = 0

            if ch1.size:
                self.ch1_chunks.append(ch1[-min(new_count, ch1.size):].copy())
            if ch2.size:
                self.ch2_chunks.append(ch2[-min(new_count, ch2.size):].copy())

            self.collected_samples += new_count
            if self._elapsed_s(fs) < self.duration_s:
                self._emit_progress_only()
                return

            self.collection_complete = True
            self.armed = False
            result = self._compute_result_from_collection(fs)
            logger.debug(
                "fft time %.3f ms", (time.perf_counter() - t0) * 1000.0
            )
            self.result_ready.emit(result)
        except Exception as exc:
            self.error.emit(f"Spectrum worker error: {exc}")
            logger.exception("spectrum worker failed")

    def _new_sample_count(
        self,
        data: dict[str, Any],
        timestamp: float,
        fs: float,
        frame_length: int,
    ) -> tuple[int, bool]:
        end_sample_index = data.get("stream_end_sample_index")
        if end_sample_index is not None:
            try:
                end_index = int(end_sample_index)
            except (TypeError, ValueError):
                end_index = None
            if end_index is not None:
                previous_end = self._last_stream_end_sample_index
                self._last_stream_end_sample_index = end_index
                self._last_packet_timestamp = timestamp
                if self._first_packet or previous_end is None:
                    self._first_packet = False
                    return frame_length, False

                estimated_new = end_index - previous_end
                if estimated_new <= 0:
                    self._duplicate_samples_discarded += frame_length
                    return 0, False
                if estimated_new < frame_length:
                    self._duplicate_samples_discarded += frame_length - estimated_new
                    return estimated_new, False
                if estimated_new > frame_length:
                    self._gap_events += 1
                    return frame_length, True
                return frame_length, False

        if self._first_packet or self._last_packet_timestamp is None:
            self._first_packet = False
            self._last_packet_timestamp = timestamp
            return frame_length, False

        dt = timestamp - self._last_packet_timestamp
        self._last_packet_timestamp = timestamp

        if not np.isfinite(dt) or dt <= 0:
            return 0, False

        estimated_new = max(1, int(round(dt * fs)))

        if estimated_new < frame_length:
            self._duplicate_samples_discarded += frame_length - estimated_new
            return estimated_new, False

        if estimated_new > frame_length:
            # The stream API cannot recover samples older than the current
            # newest frame. Mark the gap, but never duplicate the packet.
            self._gap_events += 1
            return frame_length, True

        return frame_length, False

    def _emit_completed_fft(self) -> None:
        if not np.isfinite(self.latest_fs) or self.latest_fs <= 0:
            return
        self.result_ready.emit(
            self._compute_result_from_collection(self.latest_fs)
        )

    def _compute_result_from_collection(self, fs: float) -> dict[str, Any]:
        ch1_source = self._array_from_chunks(self.ch1_chunks)
        ch2_source = self._array_from_chunks(self.ch2_chunks)

        # Trim exactly to the requested duration.
        target = max(1, int(round(self.duration_s * fs)))
        if ch1_source.size > target:
            ch1_source = ch1_source[:target]
        if ch2_source.size > target:
            ch2_source = ch2_source[:target]

        max_source = max(ch1_source.size, ch2_source.size, 1)
        stride = max(1, int(np.ceil(max_source / MAX_FFT_SAMPLES)))
        self.record_stride = stride

        if stride > 1:
            ch1_source = self._filtered_decimate(ch1_source, stride)
            ch2_source = self._filtered_decimate(ch2_source, stride)

        fft_fs = fs / stride
        result = self._compute_result(ch1_source, ch2_source, fft_fs)
        result["progress"] = 100
        result["elapsed_s"] = self.duration_s
        result["complete"] = True
        result["fft_df_hz"] = (
            fft_fs / max(ch1_source.size, ch2_source.size, 1)
        )

        messages = list(result.get("messages", []))
        if stride > 1:
            messages.append(f"Filtered record decimation x{stride}")
        if self._duplicate_samples_discarded:
            messages.append(
                f"Removed {self._duplicate_samples_discarded} overlapping samples"
            )
        if self._gap_events:
            messages.append(f"Stream gaps detected: {self._gap_events}")
        result["messages"] = messages
        return result

    @staticmethod
    def _filtered_decimate(values: np.ndarray, stride: int) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        if stride <= 1 or arr.size == 0:
            return arr

        # Boxcar low-pass followed by integer downsampling. This is much safer
        # than arr[::stride] and is sufficient for the small integer factors
        # used by these long records.
        usable = (arr.size // stride) * stride
        if usable <= 0:
            return arr
        return arr[:usable].reshape(-1, stride).mean(axis=1)

    def _compute_result(
        self,
        ch1: np.ndarray,
        ch2: np.ndarray,
        fs: float,
    ) -> dict[str, Any]:
        messages: list[str] = []
        result: dict[str, Any] = {
            "clear": False,
            "f1": np.array([], dtype=float),
            "y1": np.array([], dtype=float),
            "f2": np.array([], dtype=float),
            "y2": np.array([], dtype=float),
            "progress": self._progress(),
            "elapsed_s": self._elapsed_s(self.latest_fs),
            "duration_s": self.duration_s,
        }

        if ch1.size > 8:
            f, amp = compute_fft(ch1, fs, window=self.window)
            if self.averaging:
                amp = self._average("In1", amp)
            f_plot, y_plot = self._plot_arrays(f, amp)
            result["f1"] = f_plot
            result["y1"] = y_plot
            peak = find_peak(f, amp, self.fmin, self.fmax)
            if peak:
                messages.append(f"In1 peak {peak[0]:.3f} Hz")

        if ch2.size > 8:
            f, amp = compute_fft(ch2, fs, window=self.window)
            if self.averaging:
                amp = self._average("In2", amp)
            f_plot, y_plot = self._plot_arrays(f, amp)
            result["f2"] = f_plot
            result["y2"] = y_plot
            peak = find_peak(f, amp, self.fmin, self.fmax)
            if peak:
                messages.append(f"In2 peak {peak[0]:.3f} Hz")

        n = max(ch1.size, ch2.size, 1)
        messages.append(f"FFT length {self._format_seconds(self.duration_s)}")
        messages.append(f"df = {fs / n:.5g} Hz")
        result["messages"] = messages
        return result

    def _plot_arrays(
        self,
        f: np.ndarray,
        amp: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        mask = (f >= self.fmin) & (f <= self.fmax)
        f_plot = f[mask]
        y_plot = (
            20 * np.log10(amp[mask] + 1e-18)
            if self.log_amplitude
            else amp[mask]
        )

        # Peak-preserving display reduction. Each output point represents the
        # strongest spectral bin in its block instead of every nth bin.
        if f_plot.size > 8192:
            block = int(np.ceil(f_plot.size / 8192))
            usable = (f_plot.size // block) * block
            if usable > 0:
                f_blocks = f_plot[:usable].reshape(-1, block)
                y_blocks = y_plot[:usable].reshape(-1, block)
                indices = np.argmax(y_blocks, axis=1)
                rows = np.arange(y_blocks.shape[0])
                f_plot = f_blocks[rows, indices]
                y_plot = y_blocks[rows, indices]

        return f_plot, y_plot

    def _average(self, label: str, amp: np.ndarray) -> np.ndarray:
        target = self.avg_amps_ch1 if label == "In1" else self.avg_amps_ch2
        if target and target[-1].shape != amp.shape:
            target.clear()
        target.append(amp)
        return np.mean(np.vstack(list(target)), axis=0)

    @staticmethod
    def _array_from_chunks(chunks: deque[np.ndarray]) -> np.ndarray:
        if not chunks:
            return np.array([], dtype=float)
        return np.concatenate(list(chunks))

    def _elapsed_s(self, fs: float) -> float:
        if not np.isfinite(fs) or fs <= 0:
            return 0.0
        return min(self.duration_s, self.collected_samples / fs)

    def _progress(self) -> int:
        if not np.isfinite(self.latest_fs) or self.latest_fs <= 0:
            return 0
        elapsed = self._elapsed_s(self.latest_fs)
        return int(min(100, 100 * elapsed / max(1, self.duration_s)))

    def _emit_progress_only(self) -> None:
        self.result_ready.emit(
            {
                "clear": False,
                "progress": self._progress(),
                "elapsed_s": self._elapsed_s(self.latest_fs),
                "duration_s": self.duration_s,
                "progress_only": True,
                "messages": [
                    f"Collecting {self._format_seconds(self.duration_s)} "
                    "contiguous record"
                ],
            }
        )

    @staticmethod
    def _format_seconds(seconds: int) -> str:
        if seconds >= 60:
            return f"{seconds // 60} min {seconds % 60:02d} s"
        return f"{seconds} s"


class LiveSpectrumWorker(QObject):
    """Board-side live FFT using the already-connected acquisition backend.

    The native protocol client owns an RLock, so READ_STREAM and READ_FFT are
    serialized on one TCP connection instead of opening another persistent
    socket to the Red Pitaya.
    """

    result_ready = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.fmin = 1.0
        self.fmax = 200.0
        self.window = "hann"
        self.last_update_s = 0.0
        self.fft_length = 16_384

    @pyqtSlot(object)
    def process_frame(self, packet: object) -> None:
        data = dict(packet)
        update_interval_s = max(
            0.05, float(data.get("live_fft_interval_s", 0.25))
        )
        now = time.monotonic()
        if now - self.last_update_s < update_interval_s:
            return
        self.last_update_s = now

        try:
            backend = data.get("backend")
            if (
                not isinstance(backend, NativeFpgaBackend)
                or not backend.is_connected
            ):
                return

            t0 = time.perf_counter()
            fft_length = int(data.get("live_fft_length", 4096))
            window = str(data.get("live_fft_window", "hann"))
            read_ch1 = bool(data.get("live_fft_ch1", True))
            read_ch2 = bool(data.get("live_fft_ch2", True))
            if not read_ch1 and not read_ch2:
                return
            f, amp1, amp2 = backend.read_live_fft(
                length=fft_length,
                read_ch1=read_ch1,
                read_ch2=read_ch2,
                window=window,
            )

            df_hz = (
                float(np.median(np.diff(f)))
                if f.size > 1
                else np.nan
            )
            result = {
                "f1": np.array([], dtype=float),
                "y1": np.array([], dtype=float),
                "f2": np.array([], dtype=float),
                "y2": np.array([], dtype=float),
                "fft_df_hz": df_hz,
                "buffer_duration_s": (
                    1.0 / df_hz
                    if np.isfinite(df_hz) and df_hz > 0
                    else np.nan
                ),
                "source": (
                    f"Red Pitaya ARM FFT | {fft_length} points | "
                    f"{update_interval_s:.2f} s refresh"
                ),
            }

            if amp1.size:
                result["f1"], result["y1"] = self._plot_arrays(f, amp1)
            if amp2.size:
                result["f2"], result["y2"] = self._plot_arrays(f, amp2)

            logger.debug(
                "board live fft shared-connection time %.3f ms bins=%s "
                "df=%.5g Hz",
                (time.perf_counter() - t0) * 1000.0,
                f.size,
                df_hz,
            )
            self.result_ready.emit(result)
        except Exception as exc:
            self.error.emit(f"Board live spectrum error: {exc}")
            logger.exception("board live spectrum worker failed")

    def _plot_arrays(
        self,
        f: np.ndarray,
        amp: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        mask = (f >= self.fmin) & (f <= self.fmax)
        f_plot = f[mask]
        y_plot = 20 * np.log10(amp[mask] + 1e-18)

        if f_plot.size > 4096:
            block = int(np.ceil(f_plot.size / 4096))
            usable = (f_plot.size // block) * block
            if usable > 0:
                f_blocks = f_plot[:usable].reshape(-1, block)
                y_blocks = y_plot[:usable].reshape(-1, block)
                indices = np.argmax(y_blocks, axis=1)
                rows = np.arange(y_blocks.shape[0])
                f_plot = f_blocks[rows, indices]
                y_plot = y_blocks[rows, indices]
        return f_plot, y_plot


class LaserCommandWorker(QObject):
    finished = pyqtSignal(bool, bool, str, bool)

    @pyqtSlot(object, bool, bool)
    def set_laser(self, target: object, state: bool, close_after: bool = False) -> None:
        main_backend: NativeFpgaBackend | None = (
            target if isinstance(target, NativeFpgaBackend) else None
        )
        control: NativeFpgaBackend | None = None
        try:
            if isinstance(target, dict):
                host = str(target["host"])
                port = int(target["port"])
                timeout_s = float(target.get("timeout_s", 1.0))
            elif main_backend is not None:
                host = main_backend.host
                port = main_backend.port
                timeout_s = main_backend.timeout_s
            else:
                self.finished.emit(False, state, "No native Red Pitaya target", close_after)
                return

            control = NativeFpgaBackend(host, port=port, timeout_s=timeout_s)
            control.connect()
            control.set_laser(state, LASER_ENABLE_PIN)
            if close_after:
                if main_backend is not None:
                    main_backend.close()
                else:
                    control.close()
                    control = None
            logger.info(
                "native laser command state=%s close_after=%s host=%s port=%s",
                state,
                close_after,
                host,
                port,
            )
            self.finished.emit(True, state, "OK", close_after)
        except Exception as exc:
            logger.exception("native laser command failed")
            self.finished.emit(False, state, str(exc), close_after)
        finally:
            if control is not None:
                control.close()


class LockInAcquisitionWorker(QObject):
    data_ready = pyqtSignal(object)
    status = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(
        self,
        host: str,
        port: int,
        settings: dict[str, object],
        update_s: float = 0.2,
    ) -> None:
        super().__init__()
        self.host = host
        self.port = int(port)
        self.settings = settings
        self.update_s = max(0.05, float(update_s))
        self._stop_event = Event()

    @pyqtSlot()
    def run(self) -> None:
        backend: NativeFpgaBackend | None = None
        self._stop_event.clear()
        try:
            backend = NativeFpgaBackend(
                host=self.host,
                port=self.port,
                timeout_s=3.0,
            )
            backend.connect()
            self.status.emit("Lock-in acquisition running")
            consecutive_errors = 0
            while not self._stop_event.is_set():
                started = time.monotonic()
                try:
                    measurement = backend.read_lockin(
                        input_signal=str(self.settings["input_signal"]),
                        frequency_hz=float(self.settings["frequency_hz"]),
                        bandwidth_hz=float(self.settings["bandwidth_hz"]),
                        phase_deg=float(self.settings["phase_deg"]),
                        gain=float(self.settings["gain"]),
                        reference_source=str(
                            self.settings.get("reference_source", "internal")
                        ),
                        integration_cycles=float(
                            self.settings.get("integration_cycles", 10.0)
                        ),
                    )
                    measurement["timestamp"] = time.monotonic()
                    measurement["output_direct"] = str(
                        self.settings.get("output_direct", "off")
                    )
                    consecutive_errors = 0
                    self.data_ready.emit(measurement)
                except Exception as exc:
                    consecutive_errors += 1
                    self.status.emit(f"Lock-in read error: {exc}")
                    if consecutive_errors >= 3 and backend is not None:
                        try:
                            backend.recover_connection()
                            self.status.emit("Lock-in acquisition reconnected")
                            consecutive_errors = 0
                        except Exception as reconnect_exc:
                            self.status.emit(
                                f"Lock-in reconnect failed: {reconnect_exc}"
                            )

                remaining = self.update_s - (time.monotonic() - started)
                if remaining > 0:
                    self._stop_event.wait(remaining)
        finally:
            if backend is not None:
                backend.close()
            self.finished.emit()

    def stop(self) -> None:
        self._stop_event.set()


class FpgaControlWorker(QObject):
    finished = pyqtSignal(str, bool, str)

    @pyqtSlot(object)
    def execute(self, payload: object) -> None:
        data = dict(payload)
        kind = str(data.get("kind", "fpga"))
        backend: NativeFpgaBackend | None = None
        try:
            backend = NativeFpgaBackend(
                host=str(data["host"]),
                port=int(data.get("port", DEFAULT_MONITOR_PORT)),
                timeout_s=3.0,
            )
            backend.connect()
            if backend.startup_message:
                logger.info("native fpga startup status: %s", backend.startup_message)
            if kind == "asg_start":
                backend.configure_asg(
                    module=str(data.get("module", "asg0")),
                    waveform=str(data.get("waveform", "sin")),
                    frequency_hz=float(data.get("frequency_hz", 1000.0)),
                    amplitude_v=float(data.get("amplitude_v", 0.1)),
                    offset_v=float(data.get("offset_v", 0.0)),
                    output_direct=str(data.get("output_direct", "out1")),
                    trigger_source=str(data.get("trigger_source", "immediately")),
                    start_phase_deg=float(data.get("start_phase_deg", 0.0)),
                )
                self.finished.emit(kind, True, "Laser modulation running on OUT1")
            elif kind == "asg_stop":
                backend.stop_asg(module=str(data.get("module", "asg0")))
                self.finished.emit(kind, True, "Laser modulation stopped")
            elif kind == "lockin":
                backend.configure_lockin(
                    module=str(data.get("module", "iq0")),
                    input_signal=str(data.get("input_signal", "in1")),
                    frequency_hz=float(data.get("frequency_hz", 1000.0)),
                    bandwidth_hz=float(data.get("bandwidth_hz", 100.0)),
                    phase_deg=float(data.get("phase_deg", 0.0)),
                    gain=float(data.get("gain", 1.0)),
                    output_signal=str(data.get("output_signal", "quadrature")),
                    output_direct=str(data.get("output_direct", "off")),
                    amplitude_v=float(data.get("amplitude_v", 0.0)),
                )
                self.finished.emit(kind, True, "Lock-in configured")
            elif kind == "pid":
                backend.configure_pid(
                    module=str(data.get("module", "pid0")),
                    input_signal=str(data.get("input_signal", "in1")),
                    output_direct=str(data.get("output_direct", "off")),
                    setpoint_v=float(data.get("setpoint_v", 0.0)),
                    p_gain=float(data.get("p_gain", 0.0)),
                    i_hz=float(data.get("i_hz", 0.0)),
                    min_voltage_v=float(data.get("min_voltage_v", -1.0)),
                    max_voltage_v=float(data.get("max_voltage_v", 1.0)),
                    paused=bool(data.get("paused", True)),
                )
                self.finished.emit(kind, True, "PID configured")
            else:
                self.finished.emit(kind, False, f"Unknown FPGA command: {kind}")
        except NativeFpgaError as exc:
            logger.exception("native fpga unavailable")
            self.finished.emit(kind, False, str(exc))
        except Exception as exc:
            logger.exception("native fpga command failed kind=%s", kind)
            self.finished.emit(kind, False, str(exc))
        finally:
            if backend is not None:
                backend.close()


class DiamondLevMainWindow(QMainWindow):
    spectrum_frame_requested = pyqtSignal(object)
    spectrum_settings_requested = pyqtSignal(object)
    spectrum_start_requested = pyqtSignal()
    spectrum_clear_requested = pyqtSignal()
    live_spectrum_frame_requested = pyqtSignal(object)
    log_start_requested = pyqtSignal(str)
    log_stop_requested = pyqtSignal()
    log_row_requested = pyqtSignal(object)
    laser_command_requested = pyqtSignal(object, bool, bool)
    pyrpl_command_requested = pyqtSignal(object)
    acquisition_interval_requested = pyqtSignal(int)
    acquisition_decimation_requested = pyqtSignal(int)
    acquisition_scope_settings_requested = pyqtSignal(object)
    slow_monitor_poll_requested = pyqtSignal(float)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"DiamondLev {APP_VERSION}")
        logger.info("DiamondLev startup version=%s", APP_VERSION)
        self.resize(1400, 900)

        self.rp: NativeFpgaBackend | None = None
        self.worker: AcquisitionWorker | None = None
        self.thread: QThread | None = None
        self.fast_backend: NativeFpgaBackend | None = None
        self.startup_worker: RedPitayaStartupWorker | None = None
        self.startup_thread: QThread | None = None
        self.spectrum_worker: SpectrumProcessingWorker | None = None
        self.spectrum_thread: QThread | None = None
        self.live_spectrum_worker: LiveSpectrumWorker | None = None
        self.live_spectrum_thread: QThread | None = None
        self.log_worker: CsvLogWorker | None = None
        self.log_thread: QThread | None = None
        self.laser_worker: LaserCommandWorker | None = None
        self.laser_thread: QThread | None = None
        self.pyrpl_control_worker: FpgaControlWorker | None = None
        self.pyrpl_control_thread: QThread | None = None
        self.slow_monitor_worker: SlowMonitorWorker | None = None
        self.slow_monitor_thread: QThread | None = None
        self.lockin_worker: LockInAcquisitionWorker | None = None
        self.lockin_thread: QThread | None = None

        self.latest_ch1 = np.array([], dtype=float)
        self.latest_ch2 = np.array([], dtype=float)
        self.latest_ain = np.nan
        self.latest_ain1 = np.nan
        self.latest_fs = np.nan
        self.slow_monitor_poll_hz = 10.0
        self.laser_on = False
        self.laser_modulation_on = False
        self.live_view_running = True
        self.laser_monitor_running = False
        self.xy_running = False
        self.scope_debug_running = False
        self.scope_single_waiting = False
        self.scope_single_armed_at = 0.0
        self._last_scope_plot_monotonic = 0.0
        self._scope_last_triggered = False

        # The Red Pitaya service starts after a deliberate boot delay.  The GUI
        # may launch first, so retry native connection without blocking the UI.
        self._auto_connect_enabled = True
        self._auto_connect_attempt = 0
        self._auto_connect_max_attempts = 12
        self._auto_connect_retry_ms = 2000

        self.logging = False
        self.acquisition_interval_ms = 50
        self.last_frame_time: float | None = None
        self.spectrum_duration_s = 10
        self.spectrum_averaging = False
        self.spectrum_average_count = 4
        self.spectrum_window = "hann"
        self.spectrum_recording = False
        self.spectrum_start_time = time.time()
        self.spectrum_ch1_chunks: deque[np.ndarray] = deque()
        self.spectrum_ch2_chunks: deque[np.ndarray] = deque()
        self.spectrum_avg_amps_ch1: deque[np.ndarray] = deque(maxlen=4)
        self.spectrum_avg_amps_ch2: deque[np.ndarray] = deque(maxlen=4)
        self.default_redpitaya_host = "169.254.101.38"
        self.redpitaya_port = DEFAULT_MONITOR_PORT
        # Legacy configuration key retained for settings-file compatibility;
        # this application connects only to the native port-2222 server.
        self.scpi_start_command = ""
        self.ssh_username: str | None = None
        self.ssh_password: str | None = None
        self.ssh_key_filename: str | None = None
        self.ssh_timeout_s = 8.0
        self._load_redpitaya_startup_config()
        self.redpitaya_port = int(
            os.environ.get("DIAMONDLEV_PORT", DEFAULT_MONITOR_PORT)
        )
        self._setup_background_workers()

        self.t0 = time.time()
        self.trend_window_s = 1.0
        self.laser_monitor_window_s = 10.0
        self.acquisition_update_count = 0
        self._last_live_plot_monotonic = 0.0
        self._last_laser_monitor_plot_monotonic = 0.0
        self.trend_time: deque[float] = deque(maxlen=MAX_TREND_POINTS)
        self.lp11x_mean_values: deque[float] = deque(maxlen=MAX_TREND_POINTS)
        self.lp11x_rms_values: deque[float] = deque(maxlen=MAX_TREND_POINTS)
        self.lp11y_mean_values: deque[float] = deque(maxlen=MAX_TREND_POINTS)
        self.lp11y_rms_values: deque[float] = deque(maxlen=MAX_TREND_POINTS)
        self.monitor_pd_values: deque[float] = deque(maxlen=MAX_TREND_POINTS)
        self.laser_power_values: deque[float] = deque(maxlen=MAX_TREND_POINTS)

        # Dedicated slow-monitor buffers. Keeping AIN0 separate from the fast
        # detector trend prevents interleaved NaN points and preserves the
        # actual slow-monitor timestamps.
        self.ain_monitor_time: deque[float] = deque(maxlen=MAX_TREND_POINTS)
        self.ain0_monitor_values: deque[float] = deque(maxlen=MAX_TREND_POINTS)
        self.laser_power_monitor_values: deque[float] = deque(maxlen=MAX_TREND_POINTS)

        self.live_wave_time: deque[float] = deque(maxlen=MAX_LIVE_ROLLING_POINTS)
        self.live_wave_in1: deque[float] = deque(maxlen=MAX_LIVE_ROLLING_POINTS)
        self.live_wave_in2: deque[float] = deque(maxlen=MAX_LIVE_ROLLING_POINTS)
        self.live_wave_last_sample_index: int | None = None

        self._build_ui()
        self._apply_style()
        self._sync_view_run_buttons()
        self.update_spectrum_settings()
        self._sync_indicators()
        self.update_laser_button_state()
        self.watchdog_timer = QTimer(self)
        self.watchdog_timer.setInterval(1000)
        self.watchdog_timer.timeout.connect(self._check_acquisition_watchdog)
        self.watchdog_timer.start()

        QTimer.singleShot(750, self._begin_auto_connect)

    def _setup_background_workers(self) -> None:
        self.spectrum_worker = SpectrumProcessingWorker()
        self.spectrum_thread = QThread(self)
        self.spectrum_worker.moveToThread(self.spectrum_thread)
        self.spectrum_frame_requested.connect(self.spectrum_worker.process_frame)
        self.spectrum_settings_requested.connect(self.spectrum_worker.update_settings)
        self.spectrum_start_requested.connect(self.spectrum_worker.start_collection)
        self.spectrum_clear_requested.connect(self.spectrum_worker.clear)
        self.spectrum_worker.result_ready.connect(self._handle_spectrum_result)
        self.spectrum_worker.error.connect(self._handle_worker_error)
        self.spectrum_thread.start()

        self.live_spectrum_worker = LiveSpectrumWorker()
        self.live_spectrum_thread = QThread(self)
        self.live_spectrum_worker.moveToThread(self.live_spectrum_thread)
        self.live_spectrum_frame_requested.connect(self.live_spectrum_worker.process_frame)
        self.live_spectrum_worker.result_ready.connect(self._handle_live_spectrum_result)
        self.live_spectrum_worker.error.connect(self._handle_worker_error)
        self.live_spectrum_thread.start()

        self.log_worker = CsvLogWorker()
        self.log_thread = QThread(self)
        self.log_worker.moveToThread(self.log_thread)
        self.log_start_requested.connect(self.log_worker.start)
        self.log_stop_requested.connect(self.log_worker.stop)
        self.log_row_requested.connect(self.log_worker.write_row)
        self.log_worker.status.connect(self._handle_logging_status)
        self.log_worker.error.connect(self._handle_worker_error)
        self.log_thread.start()

        self.laser_worker = LaserCommandWorker()
        self.laser_thread = QThread(self)
        self.laser_worker.moveToThread(self.laser_thread)
        self.laser_command_requested.connect(self.laser_worker.set_laser)
        self.laser_worker.finished.connect(self._handle_laser_command_finished)
        self.laser_thread.start()

        self.pyrpl_control_worker = FpgaControlWorker()
        self.pyrpl_control_thread = QThread(self)
        self.pyrpl_control_worker.moveToThread(self.pyrpl_control_thread)
        self.pyrpl_command_requested.connect(self.pyrpl_control_worker.execute)
        self.pyrpl_control_worker.finished.connect(self._handle_pyrpl_command_finished)
        self.pyrpl_control_thread.start()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_sidebar())

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(14, 14, 14, 14)
        content_layout.setSpacing(12)

        self.status_bar = QLabel("Disconnected | Laser OFF")
        self.status_bar.setObjectName("statusBar")
        content_layout.addWidget(self.status_bar)

        self.tabs = QTabWidget()
        self.tabs.tabBar().hide()
        self._build_live_tab()
        self._build_scope_debug_tab()
        self._build_laser_modulation_tab()
        self._build_lockin_tab()
        self._build_spectrum_tab()
        self._build_xy_tab()
        self._build_feedback_tab()
        self._build_settings_tab()
        self._build_logging_about_tab()
        content_layout.addWidget(self.tabs)

        root.addWidget(content, stretch=1)

    def _build_sidebar(self) -> QFrame:
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(180)
        layout = QVBoxLayout(side)
        layout.setContentsMargins(14, 18, 14, 18)
        layout.setSpacing(10)

        title = QLabel("DiamondLev")
        title.setObjectName("sidebarTitle")
        subtitle = QLabel("Red Pitaya Control")
        subtitle.setObjectName("sidebarSubtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(24)

        self.nav_buttons: list[QPushButton] = []
        for index, text in enumerate(
            (
                "Live",
                "Scope",
                "Laser Modulation",
                "Lock-In",
                "Spectrum",
                "XY",
                "Feedback",
                "Settings",
                "Logging / About",
            )
        ):
            button = QPushButton(text)
            button.setObjectName("navButton")
            button.setCheckable(True)
            button.clicked.connect(lambda _checked=False, tab=index: self._select_tab(tab))
            self.nav_buttons.append(button)
            layout.addWidget(button)

        layout.addStretch()
        self.system_label = QLabel(f"System idle\n{APP_VERSION}")
        self.system_label.setObjectName("systemLabel")
        layout.addWidget(self.system_label)
        self.nav_buttons[0].setChecked(True)
        return side

    def _select_tab(self, index: int) -> None:
        self.tabs.setCurrentIndex(index)
        for button_index, button in enumerate(self.nav_buttons):
            button.setChecked(button_index == index)
        self._update_active_tab_plot()

    def _active_tab_name(self) -> str:
        return self.tabs.tabText(self.tabs.currentIndex())

    def _update_active_tab_plot(self) -> None:
        active_tab = self._active_tab_name()
        if active_tab == "Live" and self.live_view_running:
            self._update_trend_plots()
        elif active_tab == "XY" and self.xy_running:
            self._update_xy_plot()
        elif active_tab == "Scope" and self.scope_debug_running:
            self._update_scope_debug_plot()

    def _build_live_tab(self) -> None:
        tab = QWidget()
        outer = QHBoxLayout(tab)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(14)

        main = QVBoxLayout()
        main.setSpacing(14)

        controls = QFrame()
        controls.setObjectName("plotPanel")
        controls_layout = QHBoxLayout(controls)
        controls_layout.setContentsMargins(14, 10, 14, 10)
        self.live_run_btn = QPushButton("Run Live")
        self.live_stop_btn = QPushButton("Pause")
        self.live_run_btn.setObjectName("startButton")
        self.live_stop_btn.setObjectName("stopButton")
        self.live_run_btn.clicked.connect(self.start_live_view)
        self.live_stop_btn.clicked.connect(self.stop_live_view)
        controls_layout.addWidget(self.live_run_btn)
        controls_layout.addWidget(self.live_stop_btn)
        controls_layout.addWidget(QLabel("Mode"))
        self.live_mode_box = QComboBox()
        self.live_mode_box.addItem("Rolling waveform", "waveform")
        self.live_mode_box.addItem("RMS trend", "rms")
        self.live_mode_box.currentIndexChanged.connect(self._update_live_mode)
        controls_layout.addWidget(self.live_mode_box)
        controls_layout.addWidget(QLabel("Window"))
        self.trend_window_box = QComboBox()
        for label, seconds in (
            ("0.5 s", 0.5),
            ("1 s", 1),
            ("5 s", 5),
            ("10 s", 10),
            ("30 s", 30),
            ("60 s", 60),
            ("300 s", 300),
        ):
            self.trend_window_box.addItem(label, seconds)
        self.trend_window_box.setCurrentText("1 s")
        self.trend_window_box.currentIndexChanged.connect(self.set_trend_window)
        controls_layout.addWidget(self.trend_window_box)
        self.clear_trends_btn = QPushButton("Clear Trends")
        self.clear_trends_btn.clicked.connect(self.clear_trends)
        controls_layout.addWidget(self.clear_trends_btn)
        controls_layout.addStretch()
        main.addWidget(controls)

        self.trend_plot = pg.PlotWidget()
        self.trend_plot.setLabel("bottom", "Time", units="s")
        self.trend_plot.setLabel("left", "Signal", units="mV")
        self.trend_plot.addLegend()
        self.trend_plot.showGrid(x=True, y=True, alpha=0.25)
        self.trend_plot.setXRange(0, 1, padding=0)
        self.trend_plot.setYRange(-1, 1, padding=0)
        self.lp11x_rms_curve = self.trend_plot.plot(
            pen=pg.mkPen("#2388ff", width=1.4), name="In1"
        )
        self.lp11y_rms_curve = self.trend_plot.plot(
            pen=pg.mkPen("#ff8a16", width=1.4), name="In2"
        )
        self.monitor_pd_curve = self.trend_plot.plot(
            pen=pg.mkPen("#2bd46f", width=1.8), name="Laser power monitor"
        )
        main.addWidget(self._wrap_panel("Continuous Trends", self.trend_plot), stretch=1)

        outer.addLayout(main, stretch=1)
        outer.addWidget(self._build_right_panel())
        self.tabs.addTab(tab, "Live")
        self._sync_view_run_buttons()

    def _wrap_panel(self, title: str, widget: QWidget) -> QFrame:
        frame = QFrame()
        frame.setObjectName("plotPanel")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(14, 12, 14, 14)
        header = QLabel(title)
        header.setObjectName("panelTitle")
        layout.addWidget(header)
        layout.addWidget(widget)
        return frame

    def _build_right_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("rightPanel")
        panel.setFixedWidth(340)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        layout.addWidget(self._build_connection_panel())
        layout.addWidget(self._build_laser_panel())
        layout.addWidget(self._build_acquisition_panel())
        layout.addWidget(self._build_logging_panel())
        layout.addStretch()
        return panel

    def _build_connection_panel(self) -> QGroupBox:
        box = QGroupBox("Connection")
        layout = QVBoxLayout(box)
        self.ip_box = QLineEdit(self.default_redpitaya_host)
        layout.addWidget(QLabel("Red Pitaya IP"))
        layout.addWidget(self.ip_box)

        row = QHBoxLayout()
        self.connect_btn = QPushButton("Connect")
        self.disconnect_btn = QPushButton("Disconnect")
        self.connect_btn.setMinimumWidth(132)
        self.disconnect_btn.setMinimumWidth(132)
        self.connect_btn.clicked.connect(self.connect_rp)
        self.disconnect_btn.clicked.connect(self.disconnect_rp)
        row.addWidget(self.connect_btn)
        row.addWidget(self.disconnect_btn)
        layout.addLayout(row)

        self.connection_state_label = self._value_row(layout, "Status", "Disconnected")
        self.scpi_state_label = self._value_row(layout, "Native server", "Unknown")
        return box

    def _build_laser_panel(self) -> QGroupBox:
        box = QGroupBox("Laser")
        layout = QVBoxLayout(box)
        pin_label = QLabel(f"Enable pin: {LASER_ENABLE_PIN}")
        pin_label.setObjectName("mutedLabel")
        layout.addWidget(pin_label)

        row = QHBoxLayout()
        self.laser_on_btn = QPushButton("ON")
        self.laser_off_btn = QPushButton("OFF")
        self.laser_on_btn.setObjectName("laserOnButton")
        self.laser_off_btn.setObjectName("laserOffButton")
        self.laser_on_btn.clicked.connect(self.laser_enable)
        self.laser_off_btn.clicked.connect(self.laser_disable)
        row.addWidget(self.laser_on_btn)
        row.addWidget(self.laser_off_btn)
        layout.addLayout(row)

        laser_values = QFrame()
        laser_values.setObjectName("valuePanel")
        laser_values_layout = QGridLayout(laser_values)
        laser_values_layout.setContentsMargins(10, 10, 10, 10)
        laser_values_layout.setHorizontalSpacing(8)
        laser_values_layout.setVerticalSpacing(8)
        laser_values_layout.setColumnStretch(0, 1)
        laser_values_layout.setColumnMinimumWidth(1, 96)
        self.monitor_pd_value = self._grid_value_row(
            laser_values_layout, 0, "Laser power", "--- mW"
        )
        layout.addWidget(laser_values)
        return box

    def _build_acquisition_panel(self) -> QGroupBox:
        box = QGroupBox("Acquisition Settings")
        layout = QGridLayout(box)

        self.acquisition_preset_box = QComboBox()
        self.acquisition_preset_box.addItems(["Fast", "Balanced", "Slow / low frequency"])
        self.acquisition_preset_box.setCurrentText("Balanced")
        self.acquisition_preset_box.currentTextChanged.connect(
            self._apply_acquisition_preset
        )

        self.dec_box = QComboBox()
        for decimation in (1, 8, 64, 1024, 8192, 65536):
            self.dec_box.addItem(str(decimation), decimation)
        self.dec_box.setCurrentText("8192")
        self.dec_box.setMinimumWidth(120)
        self.dec_box.currentIndexChanged.connect(self.set_acquisition_decimation)
        self.backend_box = QComboBox()
        self.backend_box.addItem("Native FPGA scope", "native_fpga")
        self.backend_box.setCurrentIndex(0)
        self.backend_box.setMinimumWidth(120)
        self.slow_poll_box = QDoubleSpinBox()
        self.slow_poll_box.setRange(1.0, 100.0)
        self.slow_poll_box.setValue(self.slow_monitor_poll_hz)
        self.slow_poll_box.setDecimals(1)
        self.slow_poll_box.setSuffix(" Hz")
        self.slow_poll_box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.slow_poll_box.valueChanged.connect(self.set_slow_monitor_poll_hz)
        self.update_box = QSpinBox()
        self.update_box.setRange(1, 20000)
        self.update_box.setValue(50)
        self.update_box.setSuffix(" ms")
        self.update_box.setSingleStep(1)
        self.update_box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.update_box.setMinimumWidth(120)
        self.update_box.valueChanged.connect(self.set_acquisition_interval_ms)

        self.ch1_check = QCheckBox("In1")
        self.ch1_check.setChecked(True)
        self.ch2_check = QCheckBox("In2")
        self.ch2_check.setChecked(True)
        self.ain_check = QCheckBox("Laser power trend")
        self.ain_check.setChecked(False)
        self.ch1_check.stateChanged.connect(self._update_channel_visibility)
        self.ch2_check.stateChanged.connect(self._update_channel_visibility)
        self.ain_check.stateChanged.connect(self._update_channel_visibility)

        self.start_btn = QPushButton("Start")
        self.stop_btn = QPushButton("Stop")
        self.start_btn.setObjectName("startButton")
        self.stop_btn.setObjectName("stopButton")
        self.start_btn.clicked.connect(self.start_acquisition)
        self.stop_btn.clicked.connect(self.stop_acquisition)

        layout.addWidget(QLabel("Preset"), 0, 0)
        layout.addWidget(self.acquisition_preset_box, 0, 1)
        layout.addWidget(QLabel("Decimation"), 1, 0)
        layout.addWidget(self.dec_box, 1, 1)
        layout.addWidget(QLabel("Update"), 2, 0)
        layout.addWidget(self.update_box, 2, 1)
        layout.addWidget(QLabel("Laser power poll"), 3, 0)
        layout.addWidget(self.slow_poll_box, 3, 1)
        layout.addWidget(QLabel("Channels"), 4, 0, 1, 2)
        layout.addWidget(self.ch1_check, 5, 0, 1, 2)
        layout.addWidget(self.ch2_check, 6, 0, 1, 2)
        layout.addWidget(self.ain_check, 7, 0, 1, 2)

        values = QFrame()
        values.setObjectName("valuePanel")
        values_layout = QGridLayout(values)
        values_layout.setContentsMargins(10, 8, 10, 8)
        values_layout.setHorizontalSpacing(8)
        values_layout.setVerticalSpacing(6)
        values_layout.setColumnStretch(0, 1)
        values_layout.setColumnMinimumWidth(1, 96)

        # Keep these attributes for compatibility with the existing indicator
        # update code, but do not place the RMS values in the compact panel.
        self.lp11x_rms_value = QLabel("---")
        self.lp11y_rms_value = QLabel("---")
        self.sample_rate_value = self._grid_value_row(
            values_layout, 0, "Sample rate", "---"
        )
        self.acquisition_settings_dialog = QDialog(self)
        self.acquisition_settings_dialog.setWindowTitle("Acquisition Settings")
        self.acquisition_settings_dialog.setMinimumWidth(430)
        dialog_layout = QVBoxLayout(self.acquisition_settings_dialog)
        dialog_layout.addWidget(box)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.acquisition_settings_dialog.close)
        dialog_layout.addWidget(close_btn)

        compact = QGroupBox("Acquisition")
        compact_layout = QGridLayout(compact)
        self.acquisition_settings_btn = QPushButton("Settings...")
        self.acquisition_settings_btn.clicked.connect(
            self.acquisition_settings_dialog.show
        )
        compact_layout.addWidget(self.acquisition_settings_btn, 0, 0, 1, 2)
        compact_layout.addWidget(self.start_btn, 1, 0)
        compact_layout.addWidget(self.stop_btn, 1, 1)
        compact_layout.addWidget(values, 2, 0, 1, 2)
        self._apply_acquisition_preset("Balanced")
        return compact

    def _apply_acquisition_preset(self, name: str) -> None:
        presets = {
            "Fast": (1024, 50),
            "Balanced": (8192, 200),
            "Slow / low frequency": (65536, 500),
        }
        decimation, update_ms = presets.get(name, presets["Balanced"])
        self.dec_box.setCurrentText(str(decimation))
        self.update_box.setValue(update_ms)

    def _build_spectrum_controls(self) -> QGroupBox:
        box = QGroupBox("FFT Settings")
        layout = QGridLayout(box)

        self.fft_preset_box = QComboBox()
        self.fft_preset_box.addItems(["Fast", "Balanced", "Precision"])
        self.fft_preset_box.setCurrentText("Balanced")
        self.fft_preset_box.currentTextChanged.connect(self._apply_fft_preset)

        self.fft_min_box = QSpinBox()
        self.fft_min_box.setRange(0, 100000)
        self.fft_min_box.setValue(1)
        self.fft_min_box.setSuffix(" Hz")
        self.fft_min_box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.fft_min_box.valueChanged.connect(self.update_spectrum_settings)

        self.fft_max_box = QSpinBox()
        self.fft_max_box.setRange(1, 1000000)
        self.fft_max_box.setValue(200)
        self.fft_max_box.setSuffix(" Hz")
        self.fft_max_box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.fft_max_box.valueChanged.connect(self.update_spectrum_settings)

        self.fft_duration_box = QComboBox()
        self.fft_duration_box.addItem("10 s", 10)
        self.fft_duration_box.addItem("30 s", 30)
        self.fft_duration_box.addItem("1 min", 60)
        self.fft_duration_box.addItem("5 min", 300)
        self.fft_duration_box.addItem("10 min", 600)
        self.fft_duration_box.currentIndexChanged.connect(self.update_spectrum_settings)

        self.fft_window_box = QComboBox()
        self.fft_window_box.addItems(["Rectangular", "Hann", "Hamming", "Blackman"])
        self.fft_window_box.setCurrentText("Hann")
        self.fft_window_box.currentIndexChanged.connect(self.update_spectrum_settings)

        self.fft_average_check = QCheckBox("Averaging")
        self.fft_average_check.stateChanged.connect(self.update_spectrum_settings)
        self.fft_average_count_box = QSpinBox()
        self.fft_average_count_box.setRange(1, 100)
        self.fft_average_count_box.setValue(4)
        self.fft_average_count_box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.fft_average_count_box.valueChanged.connect(self.update_spectrum_settings)
        self.live_fft_check = QCheckBox("Live FFT preview")
        self.live_fft_check.setChecked(False)

        self.live_fft_preset_box = QComboBox()
        self.live_fft_preset_box.addItems(
            ["Very fast", "Fast", "Balanced", "Detailed"]
        )
        self.live_fft_preset_box.setCurrentText("Fast")
        self.live_fft_length_box = QComboBox()
        for points in (2048, 4096, 8192, 16384):
            self.live_fft_length_box.addItem(f"{points} points", points)
        self.live_fft_interval_box = QDoubleSpinBox()
        self.live_fft_interval_box.setRange(0.05, 5.0)
        self.live_fft_interval_box.setDecimals(2)
        self.live_fft_interval_box.setSingleStep(0.05)
        self.live_fft_interval_box.setSuffix(" s")
        self.live_fft_interval_box.setButtonSymbols(
            QAbstractSpinBox.ButtonSymbols.NoButtons
        )
        self.live_fft_window_box = QComboBox()
        self.live_fft_window_box.addItems(["Rectangular", "Hann"])
        self.live_fft_ch1_check = QCheckBox("In1")
        self.live_fft_ch1_check.setChecked(True)
        self.live_fft_ch2_check = QCheckBox("In2")
        self.live_fft_ch2_check.setChecked(True)

        self.live_fft_settings_dialog = QDialog(self)
        self.live_fft_settings_dialog.setWindowTitle("Live FFT Settings")
        self.live_fft_settings_dialog.setMinimumWidth(420)
        live_dialog_layout = QGridLayout(self.live_fft_settings_dialog)
        live_dialog_layout.addWidget(QLabel("Speed preset"), 0, 0)
        live_dialog_layout.addWidget(self.live_fft_preset_box, 0, 1)
        live_dialog_layout.addWidget(QLabel("FFT size"), 1, 0)
        live_dialog_layout.addWidget(self.live_fft_length_box, 1, 1)
        live_dialog_layout.addWidget(QLabel("Refresh interval"), 2, 0)
        live_dialog_layout.addWidget(self.live_fft_interval_box, 2, 1)
        live_dialog_layout.addWidget(QLabel("Window"), 3, 0)
        live_dialog_layout.addWidget(self.live_fft_window_box, 3, 1)
        live_dialog_layout.addWidget(QLabel("Channels"), 4, 0)
        channel_row = QHBoxLayout()
        channel_row.addWidget(self.live_fft_ch1_check)
        channel_row.addWidget(self.live_fft_ch2_check)
        channel_row.addStretch()
        live_dialog_layout.addLayout(channel_row, 4, 1)
        live_note = QLabel(
            "Smaller FFT sizes update faster but have coarser frequency resolution."
        )
        live_note.setObjectName("mutedLabel")
        live_note.setWordWrap(True)
        live_dialog_layout.addWidget(live_note, 5, 0, 1, 2)
        live_close_btn = QPushButton("Close")
        live_close_btn.clicked.connect(self.live_fft_settings_dialog.close)
        live_dialog_layout.addWidget(live_close_btn, 6, 0, 1, 2)

        self.live_fft_preset_box.currentTextChanged.connect(
            self._apply_live_fft_preset
        )
        self.live_fft_length_box.currentIndexChanged.connect(
            self._update_live_fft_summary
        )
        self.live_fft_interval_box.valueChanged.connect(
            self._update_live_fft_summary
        )
        self.live_fft_window_box.currentIndexChanged.connect(
            self._update_live_fft_summary
        )

        self.fft_clear_btn = QPushButton("Clear spectrum")
        self.fft_clear_btn.clicked.connect(self.clear_spectrum)
        self.fft_perform_btn = QPushButton("Perform FFT")
        self.fft_perform_btn.setObjectName("startButton")
        self.fft_perform_btn.clicked.connect(self.perform_fft)
        self.fft_progress = QProgressBar()
        self.fft_progress.setRange(0, 100)
        self.fft_progress.setValue(0)
        self.fft_elapsed_label = QLabel("Elapsed: 0 s / 10 s")
        self.fft_elapsed_label.setObjectName("mutedLabel")

        layout.addWidget(QLabel("Preset"), 0, 0)
        layout.addWidget(self.fft_preset_box, 0, 1)
        layout.addWidget(QLabel("Record length"), 1, 0)
        layout.addWidget(self.fft_duration_box, 1, 1)
        layout.addWidget(QLabel("Window"), 2, 0)
        layout.addWidget(self.fft_window_box, 2, 1)
        layout.addWidget(self.fft_average_check, 3, 0)
        layout.addWidget(self.fft_average_count_box, 3, 1)
        layout.addWidget(QLabel("Min frequency"), 4, 0)
        layout.addWidget(self.fft_min_box, 4, 1)
        layout.addWidget(QLabel("Max frequency"), 5, 0)
        layout.addWidget(self.fft_max_box, 5, 1)

        self.fft_settings_dialog = QDialog(self)
        self.fft_settings_dialog.setWindowTitle("FFT Settings")
        self.fft_settings_dialog.setMinimumWidth(460)
        self.fft_settings_layout = QVBoxLayout(self.fft_settings_dialog)
        self.fft_settings_layout.addWidget(box)
        self.fft_settings_close_btn = QPushButton("Close")
        self.fft_settings_close_btn.clicked.connect(self.fft_settings_dialog.close)
        self.fft_settings_layout.addWidget(self.fft_settings_close_btn)

        compact = QGroupBox("Spectrum")
        compact_layout = QGridLayout(compact)
        self.fft_settings_btn = QPushButton("FFT Settings...")
        self.fft_settings_btn.clicked.connect(self.fft_settings_dialog.show)
        compact_layout.addWidget(self.fft_settings_btn, 0, 0, 1, 2)
        compact_layout.addWidget(self.fft_perform_btn, 1, 0)
        compact_layout.addWidget(self.fft_clear_btn, 1, 1)
        compact_layout.addWidget(self.fft_progress, 2, 0, 1, 2)
        compact_layout.addWidget(self.fft_elapsed_label, 3, 0, 1, 2)
        self._apply_fft_preset("Balanced")
        self._apply_live_fft_preset("Fast")
        return compact

    def _apply_fft_preset(self, name: str) -> None:
        presets = {
            "Fast": ("10 s", "Hann", False, 2),
            "Balanced": ("30 s", "Hann", True, 4),
            "Precision": ("1 min", "Blackman", True, 8),
        }
        duration, window, averaging, count = presets.get(
            name, presets["Balanced"]
        )
        self.fft_duration_box.setCurrentText(duration)
        self.fft_window_box.setCurrentText(window)
        self.fft_average_check.setChecked(averaging)
        self.fft_average_count_box.setValue(count)
        self.update_spectrum_settings()

    def _apply_live_fft_preset(self, name: str) -> None:
        presets = {
            "Very fast": (2048, 0.05, "Hann"),
            "Fast": (4096, 0.20, "Hann"),
            "Balanced": (8192, 0.50, "Hann"),
            "Detailed": (16384, 1.00, "Hann"),
        }
        points, interval_s, window = presets.get(name, presets["Fast"])
        index = self.live_fft_length_box.findData(points)
        if index >= 0:
            self.live_fft_length_box.setCurrentIndex(index)
        self.live_fft_interval_box.setValue(interval_s)
        self.live_fft_window_box.setCurrentText(window)
        self._update_live_fft_summary()

    def _update_live_fft_summary(self) -> None:
        if not hasattr(self, "live_fft_summary_label"):
            return
        points = int(self.live_fft_length_box.currentData())
        interval_s = float(self.live_fft_interval_box.value())
        self.live_fft_summary_label.setText(
            f"{points} points | target refresh {interval_s:.2f} s"
        )

    def _build_logging_panel(self) -> QGroupBox:
        box = QGroupBox("Logging")
        layout = QVBoxLayout(box)
        self.log_btn = QPushButton("Start CSV Log")
        self.log_btn.clicked.connect(self.toggle_logging)
        self.log_label = QLabel("Not logging")
        self.log_label.setObjectName("mutedLabel")
        layout.addWidget(self.log_btn)
        layout.addWidget(self.log_label)
        return box

    def _build_laser_monitor_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        controls = self._view_controls(
            "Laser Monitor",
            self.start_laser_monitor_view,
            self.stop_laser_monitor_view,
        )
        controls_layout = controls.layout()
        controls_layout.insertWidget(2, QLabel("Window"))
        self.laser_monitor_window_box = QComboBox()
        for label, seconds in (
            ("1 s", 1.0),
            ("5 s", 5.0),
            ("10 s", 10.0),
            ("30 s", 30.0),
            ("60 s", 60.0),
            ("300 s", 300.0),
        ):
            self.laser_monitor_window_box.addItem(label, seconds)
        self.laser_monitor_window_box.setCurrentText("10 s")
        self.laser_monitor_window_box.currentIndexChanged.connect(
            self.set_laser_monitor_window
        )
        controls_layout.insertWidget(3, self.laser_monitor_window_box)
        layout.addWidget(controls)

        self.laser_monitor_plot = pg.PlotWidget()
        self.laser_monitor_plot.setLabel("bottom", "Time", units="s")
        self.laser_monitor_plot.setLabel("left", "Laser power", units="mW")
        self.laser_monitor_plot.addLegend()
        self.laser_monitor_plot.showGrid(x=True, y=True, alpha=0.25)
        self.laser_monitor_plot.setXRange(-60, 0, padding=0)
        self.laser_monitor_plot.setYRange(-1, 1, padding=0)
        self.laser_power_monitor_curve = self.laser_monitor_plot.plot(
            pen=pg.mkPen("#d7e36f", width=1.8), name="Laser power (mW)"
        )
        layout.addWidget(
            self._wrap_panel("Laser Power", self.laser_monitor_plot), stretch=1
        )

        self.ain0_raw_plot = pg.PlotWidget()
        self.ain0_raw_plot.setLabel("bottom", "Time", units="s")
        self.ain0_raw_plot.setLabel("left", "AIN0", units="mV")
        self.ain0_raw_plot.addLegend()
        self.ain0_raw_plot.showGrid(x=True, y=True, alpha=0.25)
        self.ain0_raw_curve = self.ain0_raw_plot.plot(
            pen=pg.mkPen("#4fd1c5", width=1.5), name="AIN0 raw (mV)"
        )
        layout.addWidget(
            self._wrap_panel("Raw Monitor Photodiode Voltage", self.ain0_raw_plot),
            stretch=1,
        )
        self.tabs.addTab(tab, "Laser Monitor")

    def _build_xy_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        controls = self._view_controls("XY", self.start_xy_view, self.stop_xy_view)
        layout.addWidget(controls)
        self.xy_plot = pg.PlotWidget()
        self.xy_plot.setLabel("bottom", "In1", units="mV")
        self.xy_plot.setLabel("left", "In2", units="mV")
        self.xy_plot.showGrid(x=True, y=True, alpha=0.25)
        self.xy_plot.setXRange(-1, 1, padding=0)
        self.xy_plot.setYRange(-1, 1, padding=0)
        self.xy_curve = self.xy_plot.plot(
            pen=pg.mkPen("#61a6ff", width=1),
            symbol=None,
        )
        layout.addWidget(self._wrap_panel("Phase Space (In1 vs In2)", self.xy_plot))
        self.tabs.addTab(tab, "XY")

    def _build_scope_debug_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        self.scope_settings_debounce_timer = QTimer(self)
        self.scope_settings_debounce_timer.setSingleShot(True)
        self.scope_settings_debounce_timer.setInterval(120)
        self.scope_settings_debounce_timer.timeout.connect(
            self.update_pyrpl_scope_settings
        )

        run_controls = self._view_controls(
            "Scope",
            self.start_scope_debug_view,
            self.stop_scope_debug_view,
        )
        run_layout = run_controls.layout()
        self.scope_single_btn = QPushButton("Single")
        self.scope_single_btn.clicked.connect(self.capture_scope_single)
        run_layout.insertWidget(2, self.scope_single_btn)
        self.scope_auto_btn = QPushButton("Auto Set")
        self.scope_auto_btn.clicked.connect(self.scope_auto_set)
        run_layout.insertWidget(3, self.scope_auto_btn)
        self.scope_settings_btn = QPushButton("Scope Settings...")
        run_layout.insertWidget(4, self.scope_settings_btn)

        self.scope_in1_check = QCheckBox("In1")
        self.scope_in1_check.setChecked(True)
        self.scope_in2_check = QCheckBox("In2")
        self.scope_in2_check.setChecked(True)
        self.scope_ac_display_check = QCheckBox("AC coupling (display)")
        self.scope_ac_display_check.setChecked(False)
        for widget in (
            self.scope_in1_check,
            self.scope_in2_check,
            self.scope_ac_display_check,
        ):
            widget.stateChanged.connect(
                lambda _state: self._update_scope_debug_plot()
            )
            run_layout.addWidget(widget)
        layout.addWidget(run_controls)

        trigger_panel = QFrame()
        trigger_panel.setObjectName("plotPanel")
        trigger_layout = QGridLayout(trigger_panel)
        trigger_layout.setContentsMargins(12, 8, 12, 8)
        trigger_layout.setHorizontalSpacing(10)
        trigger_layout.setVerticalSpacing(6)

        self.scope_trigger_mode_box = QComboBox()
        self.scope_trigger_mode_box.addItems(["Auto", "Normal", "Single"])
        self.scope_trigger_mode_box.setCurrentText("Auto")
        self.scope_trigger_mode_box.currentTextChanged.connect(
            lambda _text: self.update_pyrpl_scope_settings()
        )

        self.scope_trigger_box = QComboBox()
        for label, value in (
            ("Immediate", "immediately"),
            ("In1 rising", "ch1_positive_edge"),
            ("In1 falling", "ch1_negative_edge"),
            ("In2 rising", "ch2_positive_edge"),
            ("In2 falling", "ch2_negative_edge"),
        ):
            self.scope_trigger_box.addItem(label, value)
        self.scope_trigger_box.currentIndexChanged.connect(
            lambda _index: self.update_pyrpl_scope_settings()
        )

        self.scope_trigger_level_box = ContinuousScopeDial(
            "TRIGGER LEVEL",
            -1000.0,
            1000.0,
            value=0.0,
            decimals=1,
            suffix=" mV",
            steps=800,
        )
        self.scope_trigger_level_box.valueChanged.connect(
            lambda _value: self._schedule_scope_settings_update()
        )

        self.scope_average_check = QCheckBox("Average decimated samples")
        self.scope_average_check.stateChanged.connect(
            lambda _state: self.update_pyrpl_scope_settings()
        )

        trigger_layout.addWidget(QLabel("Mode"), 0, 0)
        trigger_layout.addWidget(self.scope_trigger_mode_box, 0, 1)
        trigger_layout.addWidget(QLabel("Source / edge"), 0, 2)
        trigger_layout.addWidget(self.scope_trigger_box, 0, 3)
        trigger_layout.addWidget(self.scope_trigger_level_box, 0, 4, 2, 2)
        trigger_layout.addWidget(self.scope_average_check, 0, 6)
        trigger_layout.setColumnStretch(7, 1)

        scale_panel = QFrame()
        scale_panel.setObjectName("plotPanel")
        scale_layout = QGridLayout(scale_panel)
        scale_layout.setContentsMargins(12, 8, 12, 8)
        scale_layout.setHorizontalSpacing(10)
        scale_layout.setVerticalSpacing(6)

        self.scope_time_div_box = SteppedScopeDial(
            "TIME / DIV",
            [
                ("50 us/div", 50e-6),
                ("100 us/div", 100e-6),
                ("200 us/div", 200e-6),
                ("500 us/div", 500e-6),
                ("1 ms/div", 1e-3),
                ("2 ms/div", 2e-3),
                ("5 ms/div", 5e-3),
                ("10 ms/div", 10e-3),
                ("20 ms/div", 20e-3),
                ("50 ms/div", 50e-3),
                ("100 ms/div", 100e-3),
            ],
            "100 us/div",
        )
        self.scope_time_div_box.currentIndexChanged.connect(
            lambda _index: self._update_scope_debug_plot()
        )

        self.scope_horizontal_position_box = ContinuousScopeDial(
            "HORIZONTAL POSITION",
            -1000.0,
            1000.0,
            value=0.0,
            decimals=1,
            suffix=" ms",
            steps=800,
        )
        self.scope_horizontal_position_box.valueChanged.connect(
            lambda _value: self._update_scope_debug_plot()
        )

        volts_div_items = [
            ("10 mV/div", 10.0),
            ("20 mV/div", 20.0),
            ("50 mV/div", 50.0),
            ("100 mV/div", 100.0),
            ("200 mV/div", 200.0),
            ("500 mV/div", 500.0),
            ("1 V/div", 1000.0),
        ]
        self.scope_ch1_div_box = SteppedScopeDial(
            "CH1 VOLTS / DIV",
            volts_div_items,
            "200 mV/div",
        )
        self.scope_ch2_div_box = SteppedScopeDial(
            "CH2 VOLTS / DIV",
            volts_div_items,
            "200 mV/div",
        )
        self.scope_ch1_div_box.currentIndexChanged.connect(
            lambda _index: self._update_scope_debug_plot()
        )
        self.scope_ch2_div_box.currentIndexChanged.connect(
            lambda _index: self._update_scope_debug_plot()
        )

        self.scope_ch1_offset_box = ContinuousScopeDial(
            "CH1 POSITION",
            -5000.0,
            5000.0,
            value=0.0,
            decimals=1,
            suffix=" mV",
            steps=1000,
        )
        self.scope_ch2_offset_box = ContinuousScopeDial(
            "CH2 POSITION",
            -5000.0,
            5000.0,
            value=0.0,
            decimals=1,
            suffix=" mV",
            steps=1000,
        )
        self.scope_ch1_offset_box.valueChanged.connect(
            lambda _value: self._update_scope_debug_plot()
        )
        self.scope_ch2_offset_box.valueChanged.connect(
            lambda _value: self._update_scope_debug_plot()
        )

        horizontal_group = QGroupBox("HORIZONTAL")
        horizontal_layout = QHBoxLayout(horizontal_group)
        horizontal_layout.setContentsMargins(8, 4, 8, 4)
        horizontal_layout.addWidget(self.scope_time_div_box)
        horizontal_layout.addWidget(self.scope_horizontal_position_box)

        vertical_group = QGroupBox("VERTICAL")
        vertical_layout = QHBoxLayout(vertical_group)
        vertical_layout.setContentsMargins(8, 4, 8, 4)
        vertical_layout.addWidget(self.scope_ch1_div_box)
        vertical_layout.addWidget(self.scope_ch1_offset_box)
        vertical_layout.addWidget(self.scope_ch2_div_box)
        vertical_layout.addWidget(self.scope_ch2_offset_box)

        scale_layout.addWidget(horizontal_group, 0, 0)
        scale_layout.addWidget(vertical_group, 0, 1)
        scale_layout.setColumnStretch(0, 1)
        scale_layout.setColumnStretch(1, 2)
        self.scope_settings_dialog = QDialog(self)
        self.scope_settings_dialog.setWindowTitle("Scope Settings")
        self.scope_settings_dialog.setMinimumWidth(900)
        scope_settings_layout = QVBoxLayout(self.scope_settings_dialog)
        scope_settings_layout.addWidget(trigger_panel)
        scope_settings_layout.addWidget(scale_panel)
        scope_settings_close_btn = QPushButton("Close")
        scope_settings_close_btn.clicked.connect(self.scope_settings_dialog.close)
        scope_settings_layout.addWidget(scope_settings_close_btn)
        self.scope_settings_btn.clicked.connect(self.scope_settings_dialog.show)

        self.scope_plot = pg.PlotWidget()
        self.scope_plot.setLabel("bottom", "Time", units="s")
        self.scope_plot.setLabel("left", "Detector signal", units="mV")
        self.scope_plot.addLegend()
        self.scope_plot.showGrid(x=True, y=True, alpha=0.30)
        self.scope_plot.getPlotItem().setMenuEnabled(True)
        self.scope_plot.setMouseEnabled(x=True, y=True)

        self.ch1_curve = self.scope_plot.plot(
            pen=pg.mkPen("#2388ff", width=1.4), name="In1"
        )
        self.ch2_curve = self.scope_plot.plot(
            pen=pg.mkPen("#ff8a16", width=1.4), name="In2"
        )
        self.scope_trigger_line = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=pg.mkPen("#d6d85a", width=1, style=pg.QtCore.Qt.PenStyle.DashLine),
        )
        self.scope_plot.addItem(self.scope_trigger_line)

        layout.addWidget(
            self._wrap_panel("Digital Oscilloscope", self.scope_plot),
            stretch=1,
        )

        self.scope_measurements_label = QLabel(
            "In1: --- | In2: --- | Trigger: Auto / Immediate"
        )
        self.scope_measurements_label.setObjectName("mutedLabel")
        layout.addWidget(self.scope_measurements_label)

        self.scope_raw_status_label = QLabel(
            "Waiting for an acquisition frame"
        )
        self.scope_raw_status_label.setObjectName("mutedLabel")
        layout.addWidget(self.scope_raw_status_label)

        # Compatibility placeholders: the old lower RMS scope panel was
        # intentionally removed, but existing update code may reference these.
        self.scope_trend_plot = pg.PlotWidget()
        self.scope_trend_plot.hide()
        self.scope_in1_trend_curve = self.scope_trend_plot.plot()
        self.scope_in2_trend_curve = self.scope_trend_plot.plot()
        self.scope_trend_panel = QFrame()
        self.scope_trend_panel.hide()

        self.tabs.addTab(tab, "Scope")

    def _view_controls(
        self,
        label: str,
        start_handler: Any,
        stop_handler: Any,
    ) -> QFrame:
        controls = QFrame()
        controls.setObjectName("plotPanel")
        row = QHBoxLayout(controls)
        row.setContentsMargins(14, 10, 14, 10)
        run_btn = QPushButton(f"Run {label}")
        stop_btn = QPushButton("Stop")
        run_btn.setObjectName("startButton")
        stop_btn.setObjectName("stopButton")
        run_btn.clicked.connect(start_handler)
        stop_btn.clicked.connect(stop_handler)
        row.addWidget(run_btn)
        row.addWidget(stop_btn)
        row.addStretch()
        if label == "Laser Monitor":
            self.laser_monitor_run_btn = run_btn
            self.laser_monitor_stop_btn = stop_btn
        elif label == "XY":
            self.xy_run_btn = run_btn
            self.xy_stop_btn = stop_btn
        elif label == "Scope":
            self.scope_debug_run_btn = run_btn
            self.scope_debug_stop_btn = stop_btn
        return controls

    def _value_row(self, layout: QVBoxLayout, label: str, value: str) -> QLabel:
        row = QHBoxLayout()
        name = QLabel(label)
        name.setObjectName("mutedLabel")
        value_label = QLabel(value)
        value_label.setObjectName("sideValue")
        row.addWidget(name)
        row.addStretch()
        row.addWidget(value_label)
        layout.addLayout(row)
        return value_label

    def _grid_value_row(self, layout: QGridLayout, row: int, label: str, value: str) -> QLabel:
        name = QLabel(label)
        name.setObjectName("mutedLabel")
        value_label = QLabel(value)
        value_label.setObjectName("sideValue")
        layout.addWidget(name, row, 0)
        layout.addWidget(value_label, row, 1)
        return value_label

    def _build_spectrum_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)
        layout.addWidget(self._build_spectrum_controls())

        live_controls = QFrame()
        live_controls.setObjectName("plotPanel")
        live_layout = QHBoxLayout(live_controls)
        live_layout.setContentsMargins(12, 7, 12, 7)
        live_layout.addWidget(self.live_fft_check)
        self.live_fft_settings_btn = QPushButton("Live FFT Settings...")
        self.live_fft_settings_btn.clicked.connect(
            self.live_fft_settings_dialog.show
        )
        live_layout.addWidget(self.live_fft_settings_btn)
        self.live_fft_summary_label = QLabel()
        self.live_fft_summary_label.setObjectName("mutedLabel")
        live_layout.addWidget(self.live_fft_summary_label)
        live_layout.addStretch()
        layout.addWidget(live_controls)
        self._update_live_fft_summary()

        display_controls = QFrame()
        display_controls.setObjectName("plotPanel")
        display_layout = QHBoxLayout(display_controls)
        display_layout.setContentsMargins(12, 7, 12, 7)

        self.log_fft_check = QCheckBox("Log amplitude")
        self.log_fft_check.setChecked(True)
        self.log_fft_check.stateChanged.connect(self.update_spectrum_settings)
        display_layout.addWidget(self.log_fft_check)

        self.fft_show_markers_check = QCheckBox("Peak markers")
        self.fft_show_markers_check.setChecked(True)
        display_layout.addWidget(self.fft_show_markers_check)

        self.fft_log_frequency_check = QCheckBox("Log frequency axis")
        self.fft_log_frequency_check.stateChanged.connect(
            self._update_fft_frequency_axis
        )
        display_layout.addWidget(self.fft_log_frequency_check)
        display_layout.addStretch()
        self.fft_settings_layout.insertWidget(
            self.fft_settings_layout.count() - 1,
            display_controls,
        )

        self.fft_plot = pg.PlotWidget()
        self.fft_plot.setLabel("bottom", "Frequency", units="Hz")
        self.fft_plot.setLabel("left", "Amplitude spectral magnitude", units="dB")
        self.fft_plot.addLegend()
        self.fft_plot.showGrid(x=True, y=True, alpha=0.30)
        self.fft_plot.setXRange(1, 200, padding=0)
        self.fft_plot.setYRange(-140, -20, padding=0)
        self.fft_plot.getPlotItem().setMenuEnabled(True)
        self.fft_plot.setMouseEnabled(x=True, y=True)

        self.fft1_curve = self.fft_plot.plot(
            pen=pg.mkPen("#2388ff", width=2.0),
            name="In1",
            fillLevel=-160,
            brush=pg.mkBrush(35, 136, 255, 35),
        )
        self.fft2_curve = self.fft_plot.plot(
            pen=pg.mkPen("#ff8a16", width=2.0),
            name="In2",
            fillLevel=-160,
            brush=pg.mkBrush(255, 138, 22, 25),
        )
        self.fft1_peak_marker = pg.ScatterPlotItem(
            size=10,
            brush=pg.mkBrush("#2388ff"),
            pen=pg.mkPen("w"),
        )
        self.fft2_peak_marker = pg.ScatterPlotItem(
            size=10,
            brush=pg.mkBrush("#ff8a16"),
            pen=pg.mkPen("w"),
        )
        self.fft_plot.addItem(self.fft1_peak_marker)
        self.fft_plot.addItem(self.fft2_peak_marker)

        layout.addWidget(
            self._wrap_panel("Spectrum Analyzer", self.fft_plot),
            stretch=1,
        )

        stats = QFrame()
        stats.setObjectName("valuePanel")
        stats_layout = QGridLayout(stats)
        stats_layout.setContentsMargins(12, 8, 12, 8)
        self.fft_in1_peak_value = self._grid_value_row(
            stats_layout, 0, "In1 peak", "---"
        )
        self.fft_in2_peak_value = self._grid_value_row(
            stats_layout, 1, "In2 peak", "---"
        )
        self.fft_resolution_value = self._grid_value_row(
            stats_layout, 2, "Frequency resolution", "---"
        )
        self.fft_record_value = self._grid_value_row(
            stats_layout, 3, "Record", "---"
        )
        layout.addWidget(stats)

        self.peak_label = QLabel("Peaks: ---")
        self.peak_label.setObjectName("mutedLabel")
        layout.addWidget(self.peak_label)
        self.tabs.addTab(tab, "Spectrum")

    def _build_laser_modulation_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        box = QGroupBox("Laser Modulation - OUT1")
        grid = QGridLayout(box)
        self.asg_module_box = QComboBox()
        self.asg_module_box.addItems(["asg0", "asg1"])
        self.asg_waveform_box = QComboBox()
        for label, value in (
            ("Sine", "sin"),
            ("Cosine", "cos"),
            ("Square", "square"),
            ("Ramp", "ramp"),
            ("Half ramp", "halframp"),
            ("DC", "dc"),
            ("Noise", "noise"),
        ):
            self.asg_waveform_box.addItem(label, value)
        self.asg_frequency_box = QDoubleSpinBox()
        self.asg_frequency_box.setRange(0.001, 62.5e6)
        self.asg_frequency_box.setValue(1000.0)
        self.asg_frequency_box.setDecimals(3)
        self.asg_frequency_box.setSuffix(" Hz")
        self.asg_frequency_box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.asg_amplitude_box = QDoubleSpinBox()
        self.asg_amplitude_box.setRange(0.0, 1.0)
        self.asg_amplitude_box.setValue(0.1)
        self.asg_amplitude_box.setDecimals(4)
        self.asg_amplitude_box.setSuffix(" V")
        self.asg_amplitude_box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.asg_offset_box = QDoubleSpinBox()
        self.asg_offset_box.setRange(-1.0, 1.0)
        self.asg_offset_box.setValue(0.0)
        self.asg_offset_box.setDecimals(4)
        self.asg_offset_box.setSuffix(" V")
        self.asg_offset_box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.asg_phase_box = QDoubleSpinBox()
        self.asg_phase_box.setRange(-180.0, 180.0)
        self.asg_phase_box.setValue(0.0)
        self.asg_phase_box.setDecimals(2)
        self.asg_phase_box.setSuffix(" deg")
        self.asg_phase_box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.asg_start_btn = QPushButton("Start OUT1")
        self.asg_start_btn.setObjectName("startButton")
        self.asg_stop_btn = QPushButton("Stop OUT1")
        self.asg_stop_btn.setObjectName("stopButton")
        self.asg_start_btn.clicked.connect(self.start_laser_modulation)
        self.asg_stop_btn.clicked.connect(self.stop_laser_modulation)
        self.asg_status_label = QLabel("OUT1 modulation stopped")
        self.asg_status_label.setObjectName("mutedLabel")

        grid.addWidget(QLabel("Module"), 0, 0)
        grid.addWidget(self.asg_module_box, 0, 1)
        grid.addWidget(QLabel("Output"), 0, 2)
        grid.addWidget(QLabel("OUT1"), 0, 3)
        grid.addWidget(QLabel("Waveform"), 1, 0)
        grid.addWidget(self.asg_waveform_box, 1, 1)
        grid.addWidget(QLabel("Frequency"), 1, 2)
        grid.addWidget(self.asg_frequency_box, 1, 3)
        grid.addWidget(QLabel("Amplitude"), 2, 0)
        grid.addWidget(self.asg_amplitude_box, 2, 1)
        grid.addWidget(QLabel("Offset"), 2, 2)
        grid.addWidget(self.asg_offset_box, 2, 3)
        grid.addWidget(QLabel("Phase"), 3, 0)
        grid.addWidget(self.asg_phase_box, 3, 1)
        grid.addWidget(self.asg_start_btn, 4, 0, 1, 2)
        grid.addWidget(self.asg_stop_btn, 4, 2, 1, 2)
        grid.addWidget(self.asg_status_label, 5, 0, 1, 4)
        self.modulation_settings_dialog = QDialog(self)
        self.modulation_settings_dialog.setWindowTitle("Laser Modulation Settings")
        self.modulation_settings_dialog.setMinimumWidth(560)
        modulation_settings_layout = QVBoxLayout(self.modulation_settings_dialog)
        modulation_settings_layout.addWidget(box)
        modulation_close_btn = QPushButton("Close")
        modulation_close_btn.clicked.connect(self.modulation_settings_dialog.close)
        modulation_settings_layout.addWidget(modulation_close_btn)

        compact = QGroupBox("Laser Modulation - OUT1")
        compact_layout = QGridLayout(compact)
        self.modulation_settings_btn = QPushButton("Modulation Settings...")
        self.modulation_settings_btn.clicked.connect(
            self.modulation_settings_dialog.show
        )
        compact_layout.addWidget(self.modulation_settings_btn, 0, 0, 1, 2)
        compact_layout.addWidget(self.asg_start_btn, 1, 0)
        compact_layout.addWidget(self.asg_stop_btn, 1, 1)
        compact_layout.addWidget(self.asg_status_label, 2, 0, 1, 2)
        layout.addWidget(compact)

        layout.addWidget(self._settings_group("DiamondLev Safety Defaults", [
            "OUT1 amplitude is limited to 1.0 V in the GUI and backend.",
            "OUT1 starts disabled; stop sets output_direct=off and amplitude=0.",
            "Lock-In can use the same frequency by pressing Sync From Modulation.",
        ]))
        layout.addStretch()
        self.tabs.addTab(tab, "Laser Modulation")

    def _build_lockin_tab(self) -> None:
        self.lockin_tab = LockInTab()

        # Compatibility aliases keep all existing command-routing and status
        # code in MainWindow unchanged.
        self.lockin_module_box = self.lockin_tab.module_box
        self.lockin_input_box = self.lockin_tab.input_box
        self.lockin_frequency_box = self.lockin_tab.frequency_box
        self.lockin_bandwidth_box = self.lockin_tab.bandwidth_box
        self.lockin_phase_box = self.lockin_tab.phase_box
        self.lockin_gain_box = self.lockin_tab.gain_box
        self.lockin_cycles_box = self.lockin_tab.cycles_box
        self.lockin_update_box = self.lockin_tab.update_box
        self.lockin_output_box = self.lockin_tab.output_box
        self.lockin_signal_box = self.lockin_tab.signal_box
        self.lockin_apply_btn = self.lockin_tab.apply_btn
        self.lockin_stop_btn = self.lockin_tab.stop_btn
        self.lockin_sync_btn = self.lockin_tab.sync_btn
        self.lockin_status_label = self.lockin_tab.status_label

        self.lockin_apply_btn.clicked.connect(self.apply_lockin_settings)
        self.lockin_stop_btn.clicked.connect(self.stop_lockin)
        self.lockin_sync_btn.clicked.connect(self.sync_lockin_from_modulation)
        self.tabs.addTab(self.lockin_tab, "Lock-In")

    def _build_feedback_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        box = QGroupBox("Native FPGA PID / Cooling Feedback")
        grid = QGridLayout(box)
        self.pid_module_box = QComboBox()
        self.pid_module_box.addItems(["pid0", "pid1", "pid2"])
        self.pid_input_box = QComboBox()
        for label, value in (
            ("In1", "in1"),
            ("In2", "in2"),
            ("Lock-In iq0", "iq0"),
            ("Lock-In iq1", "iq1"),
            ("Lock-In iq2", "iq2"),
        ):
            self.pid_input_box.addItem(label, value)
        self.pid_output_box = QComboBox()
        for label, value in (("Off", "off"), ("OUT2", "out2"), ("OUT1", "out1")):
            self.pid_output_box.addItem(label, value)
        self.pid_setpoint_box = QDoubleSpinBox()
        self.pid_setpoint_box.setRange(-1.0, 1.0)
        self.pid_setpoint_box.setDecimals(5)
        self.pid_setpoint_box.setSuffix(" V")
        self.pid_p_box = QDoubleSpinBox()
        self.pid_p_box.setRange(-1e6, 1e6)
        self.pid_p_box.setDecimals(4)
        self.pid_i_box = QDoubleSpinBox()
        self.pid_i_box.setRange(-10e6, 10e6)
        self.pid_i_box.setDecimals(2)
        self.pid_i_box.setSuffix(" Hz")
        self.pid_min_box = QDoubleSpinBox()
        self.pid_min_box.setRange(-1.0, 1.0)
        self.pid_min_box.setValue(-0.2)
        self.pid_min_box.setDecimals(4)
        self.pid_min_box.setSuffix(" V")
        self.pid_max_box = QDoubleSpinBox()
        self.pid_max_box.setRange(-1.0, 1.0)
        self.pid_max_box.setValue(0.2)
        self.pid_max_box.setDecimals(4)
        self.pid_max_box.setSuffix(" V")
        self.pid_paused_check = QCheckBox("Paused")
        self.pid_paused_check.setChecked(True)
        for spin in (
            self.pid_setpoint_box,
            self.pid_p_box,
            self.pid_i_box,
            self.pid_min_box,
            self.pid_max_box,
        ):
            spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.pid_apply_btn = QPushButton("Apply PID")
        self.pid_apply_btn.setObjectName("startButton")
        self.pid_apply_btn.clicked.connect(self.apply_pid_settings)
        self.pid_status_label = QLabel("PID output is off by default")
        self.pid_status_label.setObjectName("mutedLabel")

        grid.addWidget(QLabel("Module"), 0, 0)
        grid.addWidget(self.pid_module_box, 0, 1)
        grid.addWidget(QLabel("Input"), 1, 0)
        grid.addWidget(self.pid_input_box, 1, 1)
        grid.addWidget(QLabel("Output"), 2, 0)
        grid.addWidget(self.pid_output_box, 2, 1)
        grid.addWidget(QLabel("Setpoint"), 3, 0)
        grid.addWidget(self.pid_setpoint_box, 3, 1)
        grid.addWidget(QLabel("P gain"), 4, 0)
        grid.addWidget(self.pid_p_box, 4, 1)
        grid.addWidget(QLabel("I unity gain"), 5, 0)
        grid.addWidget(self.pid_i_box, 5, 1)
        grid.addWidget(QLabel("Min voltage"), 6, 0)
        grid.addWidget(self.pid_min_box, 6, 1)
        grid.addWidget(QLabel("Max voltage"), 7, 0)
        grid.addWidget(self.pid_max_box, 7, 1)
        grid.addWidget(self.pid_paused_check, 8, 0, 1, 2)
        grid.addWidget(self.pid_apply_btn, 9, 0, 1, 2)
        grid.addWidget(self.pid_status_label, 10, 0, 1, 2)
        layout.addWidget(box)
        layout.addWidget(self._settings_group("Feedback Notes", [
            "PID output is clipped to +/-1 V.",
            "Keep output Off while tuning gains; enable OUT2 only when the plant is ready.",
            "Native PID setup will live in diamondlev.fpga without PyRPL.",
        ]))
        layout.addStretch()
        self.tabs.addTab(tab, "Feedback")

    def _build_settings_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(self._settings_group("Red Pitaya", [
            "Native endpoint: 169.254.101.38:2222",
            "Connect validates the DiamondLev server with PING and IDN.",
            "No SCPI service or port 5000 is used.",
        ]))
        layout.addWidget(self._settings_group("Native FPGA Modules", [
            "Native DiamondLev protocol provides scope, board FFT, ASG, and FPGA-clocked lock-in acquisition.",
            "Board server source lives in redpitaya_server/ and listens on TCP port 2222.",
            "Laser modulation is routed to OUT1 with a +/-1 V software limit.",
            "Lock-In accepts IN1/IN2 and can use OUT1/OUT2 as its phase-coherent timing reference.",
        ]))
        layout.addWidget(self._settings_group("Signal Names", [
            "In1 = Red Pitaya IN1 detector channel",
            "In2 = Red Pitaya IN2 detector channel",
            "AIN0 = Laser monitor PD",
        ]))
        layout.addWidget(self._settings_group("Recommended First Settings", [
            "Decimation 64 -> fast live response for detector trend checks.",
            "Decimation 8192 -> sample rate ~= 15.26 kHz for slower, smoother monitoring.",
            "Decimation 65536 -> sample rate ~= 1.91 kHz for slower resonances.",
            "Laser is forced OFF after connect.",
        ]))
        layout.addStretch()
        self.tabs.addTab(tab, "Settings")

    def _settings_group(self, title: str, lines: list[str]) -> QGroupBox:
        box = QGroupBox(title)
        layout = QVBoxLayout(box)
        for line in lines:
            label = QLabel(line)
            label.setObjectName("mutedLabel")
            layout.addWidget(label)
        return box

    def _build_logging_about_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(self._settings_group("CSV Logging", [
            "One row is written per acquisition update.",
            f"Raw waveforms are not logged in {APP_VERSION}.",
            "Columns: time, In1 mean/RMS, In2 mean/RMS, monitor PD, sample rate, laser state.",
        ]))
        layout.addWidget(self._settings_group("About", [
            f"DiamondLev {APP_VERSION}",
            "PyQt6 control GUI for a Red Pitaya based levitated diamond experiment.",
        ]))
        layout.addStretch()
        self.tabs.addTab(tab, "Logging / About")

    def _apply_style(self) -> None:
        pg.setConfigOptions(antialias=True, background="#10161d", foreground="#d9e2ec")
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #0f151c;
                color: #eef3f8;
                font-size: 13px;
            }
            QFrame#sidebar {
                background-color: #121a23;
                border-right: 1px solid #26313d;
            }
            QLabel#sidebarTitle {
                font-size: 22px;
                font-weight: bold;
            }
            QLabel#sidebarSubtitle, QLabel#mutedLabel {
                color: #aab5c1;
            }
            QPushButton#navButton {
                text-align: left;
                background-color: transparent;
                border: 0;
                border-radius: 7px;
                padding: 11px 12px;
            }
            QPushButton#navButton:checked {
                background-color: #0750b4;
            }
            QLabel#systemLabel {
                background-color: #151f29;
                border: 1px solid #2b3745;
                border-radius: 7px;
                padding: 10px;
                color: #c9d3dd;
            }
            QLabel#statusBar, QFrame#plotPanel, QFrame#rightPanel, QGroupBox, QFrame#valuePanel {
                background-color: #121922;
                border: 1px solid #2b3745;
                border-radius: 8px;
            }
            QLabel#statusBar {
                padding: 8px;
                font-weight: bold;
            }
            QGroupBox {
                margin-top: 14px;
                padding: 12px;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
                color: #dce6ef;
            }
            QLabel#panelTitle {
                font-size: 15px;
                font-weight: bold;
            }
            QLabel#sideValue {
                color: #eef3f8;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton {
                background-color: #1d2733;
                color: white;
                border: 1px solid #324253;
                border-radius: 6px;
                padding: 8px;
            }
            QPushButton:hover {
                background-color: #263444;
            }
            QPushButton#startButton {
                background-color: #12743a;
            }
            QPushButton#laserOnButton, QPushButton#laserOffButton {
                background-color: #1d2733;
            }
            QPushButton#laserOnButton[active="true"], QPushButton#laserOffButton[active="true"] {
                font-weight: bold;
                border: 1px solid #56d27f;
            }
            QPushButton#laserOnButton[active="true"] {
                background-color: #19a84f;
            }
            QPushButton#laserOffButton[active="true"] {
                background-color: #a32733;
                border: 1px solid #e05a65;
            }
            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
                background-color: #101720;
                color: white;
                border: 1px solid #324253;
                border-radius: 5px;
                padding: 6px;
            }
            QCheckBox {
                spacing: 8px;
            }
            QTabWidget::pane {
                border: 0;
            }
            """
        )

    def _begin_auto_connect(self) -> None:
        if not self._auto_connect_enabled:
            return
        if self.rp is not None and self.rp.is_connected:
            return
        self._auto_connect_attempt = 0
        self.status_bar.setText("Auto-connecting to native Red Pitaya server...")
        self.connect_rp()

    def _retry_auto_connect(self) -> None:
        if not self._auto_connect_enabled:
            return
        if self.rp is not None and self.rp.is_connected:
            return
        if self.startup_thread is not None:
            QTimer.singleShot(250, self._retry_auto_connect)
            return
        self.connect_rp()

    def connect_rp(self) -> None:
        # Clicking Connect manually also re-enables automatic recovery.
        self._auto_connect_enabled = True
        host = self.ip_box.text().strip()
        if self.startup_thread is not None:
            return
        self.connect_btn.setEnabled(False)
        self.status_bar.setText("Checking native Red Pitaya server...")
        self._sync_indicators(scpi_state="Checking")

        self.startup_worker = RedPitayaStartupWorker(
            host,
            username=self.ssh_username,
            password=self.ssh_password,
            key_filename=self.ssh_key_filename,
            command=self.scpi_start_command,
            scpi_port=self.redpitaya_port,
            timeout_s=self.ssh_timeout_s,
        )
        self.startup_thread = QThread(self)
        self.startup_worker.moveToThread(self.startup_thread)
        self.startup_thread.started.connect(self.startup_worker.run)
        self.startup_worker.status.connect(self._handle_startup_status)
        self.startup_worker.finished.connect(self._finish_redpitaya_startup)
        self.startup_worker.finished.connect(self.startup_thread.quit)
        self.startup_worker.finished.connect(self.startup_worker.deleteLater)
        self.startup_thread.finished.connect(self.startup_thread.deleteLater)
        self.startup_thread.finished.connect(self._clear_startup_thread)
        self.startup_thread.start()

    def _handle_startup_status(self, message: str) -> None:
        self.status_bar.setText(f"{message} | Laser {'ON' if self.laser_on else 'OFF'}")
        if "ready" in message.lower() or "connected" in message.lower():
            self._sync_indicators(scpi_state="Ready")
        elif "checking" in message.lower():
            self._sync_indicators(scpi_state="Checking")
        else:
            self._sync_indicators(scpi_state=message)

    def _finish_redpitaya_startup(self, ok: bool, message: str, rp_obj: object) -> None:
        self.connect_btn.setEnabled(True)
        if not ok:
            self._auto_connect_attempt += 1
            self.system_label.setText(f"Connection fault\n{APP_VERSION}")
            self._sync_indicators(scpi_state="Offline")

            if (
                self._auto_connect_enabled
                and self._auto_connect_attempt < self._auto_connect_max_attempts
            ):
                self.status_bar.setText(
                    f"{message} | retry "
                    f"{self._auto_connect_attempt + 1}/"
                    f"{self._auto_connect_max_attempts} in "
                    f"{self._auto_connect_retry_ms / 1000:.1f} s"
                )
                QTimer.singleShot(
                    self._auto_connect_retry_ms,
                    self._retry_auto_connect,
                )
            else:
                self.status_bar.setText(f"{message} | Laser OFF")
            return

        self._auto_connect_attempt = 0
        self.rp = rp_obj if isinstance(rp_obj, NativeFpgaBackend) else None
        self.laser_on = False
        self.status_bar.setText(f"{message} | Laser OFF")
        self.system_label.setText(f"System OK\n{APP_VERSION}")
        self._sync_indicators(scpi_state="Ready")
        self.update_laser_button_state()
        self.start_slow_monitor()

    def _clear_startup_thread(self) -> None:
        self.startup_worker = None
        self.startup_thread = None

    def _load_redpitaya_startup_config(self) -> None:
        config_path = Path.cwd() / "config" / "default.yaml"
        if not config_path.exists():
            return
        try:
            import yaml  # type: ignore[import-not-found]

            data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        except Exception:
            return

        redpitaya = data.get("redpitaya", {}) or {}
        ssh = redpitaya.get("ssh", {}) or {}
        self.default_redpitaya_host = str(redpitaya.get("ip", self.default_redpitaya_host))
        self.redpitaya_port = int(redpitaya.get("port", self.redpitaya_port))
        self.scpi_start_command = str(
            redpitaya.get("scpi_start_command", self.scpi_start_command)
        )
        self.ssh_username = ssh.get("username") or None
        self.ssh_password = ssh.get("password") or None
        self.ssh_key_filename = ssh.get("key_filename") or None
        self.ssh_timeout_s = float(ssh.get("timeout_s", self.ssh_timeout_s))

    def disconnect_rp(self) -> None:
        self._auto_connect_enabled = False
        self._auto_connect_attempt = 0
        self.stop_acquisition()
        self.stop_slow_monitor()
        if self.rp:
            self.status_bar.setText("Disconnecting | Laser OFF")
            self.laser_on = False
            self.update_laser_button_state()
            self.laser_command_requested.emit(self.rp, False, True)
        else:
            self.status_bar.setText("Disconnected | Laser OFF")
            self.system_label.setText(f"System idle\n{APP_VERSION}")
            self._sync_indicators(scpi_state="Unknown")
            self.update_laser_button_state()

    def start_acquisition(self) -> None:
        if self.rp is None or not self.rp.is_connected:
            QMessageBox.warning(self, "No Native Server", "Connect to the DiamondLev native server first.")
            return
        if self.thread is not None:
            self.status_bar.setText("Live acquisition already running")
            return

        backend_name = "native_fpga"
        acquisition_backend: object = self.rp
        self.fast_backend = None

        settings = AcquisitionSettings(
            decimation=int(self.dec_box.currentData()),
            update_ms=self.acquisition_interval_ms,
            read_ch1=self.ch1_check.isChecked(),
            read_ch2=self.ch2_check.isChecked(),
            backend=backend_name,
            scope_trigger_source=str(self.scope_trigger_box.currentData()),
            scope_trigger_level_v=float(self.scope_trigger_level_box.value()) / 1000.0,
            scope_average=self.scope_average_check.isChecked(),
        )
        self.worker = AcquisitionWorker(acquisition_backend, settings)
        self.thread = QThread(self)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.data_ready.connect(self.handle_data)
        self.worker.status.connect(self._handle_acquisition_status)
        self.acquisition_interval_requested.connect(self.worker.set_update_interval_ms)
        self.acquisition_decimation_requested.connect(self.worker.set_decimation)
        self.acquisition_scope_settings_requested.connect(self.worker.set_scope_settings)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.finished.connect(self._clear_acquisition_thread)
        self.thread.start()
        self.last_frame_time = time.time()
        self.status_bar.setText("Native acquisition running")
        logger.info("native acquisition started settings=%s", settings)

    def stop_acquisition(self) -> None:
        if self.worker:
            self.worker.stop()
            self.status_bar.setText("Stopping acquisition...")
            logger.info("acquisition stop requested")
        elif self.thread:
            self.thread.quit()

    def _clear_acquisition_thread(self) -> None:
        self.worker = None
        self.thread = None
        self.fast_backend = None
        logger.info("acquisition stopped")

    def _select_backend(self, backend_name: str) -> None:
        index = self.backend_box.findData(backend_name)
        if index < 0:
            return
        was_blocked = self.backend_box.blockSignals(True)
        self.backend_box.setCurrentIndex(index)
        self.backend_box.blockSignals(was_blocked)

    def _handle_acquisition_status(self, message: str) -> None:
        self.status_bar.setText(message)
        logger.warning("acquisition status: %s", message)

    def start_slow_monitor(self) -> None:
        if self.rp is None or not self.rp.is_connected or self.slow_monitor_thread is not None:
            return
        self.slow_monitor_worker = SlowMonitorWorker(
            host=self.ip_box.text().strip(),
            port=self.redpitaya_port,
            poll_hz=self.slow_monitor_poll_hz,
            timeout_s=1.0,
        )
        self.slow_monitor_thread = QThread(self)
        self.slow_monitor_worker.moveToThread(self.slow_monitor_thread)
        self.slow_monitor_thread.started.connect(self.slow_monitor_worker.run)
        self.slow_monitor_poll_requested.connect(self.slow_monitor_worker.set_poll_hz)
        self.slow_monitor_worker.data_ready.connect(self.handle_slow_monitor_data)
        self.slow_monitor_worker.status.connect(self._handle_slow_monitor_status)
        self.slow_monitor_worker.finished.connect(self.slow_monitor_thread.quit)
        self.slow_monitor_worker.finished.connect(self.slow_monitor_worker.deleteLater)
        self.slow_monitor_thread.finished.connect(self.slow_monitor_thread.deleteLater)
        self.slow_monitor_thread.finished.connect(self._clear_slow_monitor_thread)
        self.slow_monitor_thread.start()

    def stop_slow_monitor(self) -> None:
        if self.slow_monitor_worker is not None:
            self.slow_monitor_worker.stop()
        elif self.slow_monitor_thread is not None:
            self.slow_monitor_thread.quit()

    def _clear_slow_monitor_thread(self) -> None:
        self.slow_monitor_worker = None
        self.slow_monitor_thread = None

    def set_slow_monitor_poll_hz(self, poll_hz: float) -> None:
        self.slow_monitor_poll_hz = max(1.0, min(100.0, float(poll_hz)))
        if self.slow_poll_box.value() != self.slow_monitor_poll_hz:
            self.slow_poll_box.blockSignals(True)
            self.slow_poll_box.setValue(self.slow_monitor_poll_hz)
            self.slow_poll_box.blockSignals(False)
        if self.slow_monitor_worker is not None:
            self.slow_monitor_poll_requested.emit(self.slow_monitor_poll_hz)

    def handle_slow_monitor_data(self, packet: dict[str, Any]) -> None:
        self.latest_ain = float(packet.get("ain0", np.nan))
        self.latest_ain1 = float(packet.get("ain1", np.nan))
        now = time.time() - self.t0
        laser_power_mw = self._laser_power_mw(self.latest_ain)

        self.ain_monitor_time.append(now)
        self.ain0_monitor_values.append(self.latest_ain)
        self.laser_power_monitor_values.append(laser_power_mw)
        self._trim_ain_monitor()

        if self.logging:
            self.log_row_requested.emit(
                [
                    "monitor",
                    float(packet.get("timestamp", time.time())),
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    self.latest_ain,
                    laser_power_mw,
                    np.nan,
                    "ON" if self.laser_on else "OFF",
                    int(packet.get("sample_index", 0)),
                    float(packet.get("request_duration_s", np.nan)),
                ]
            )

        self._sync_indicators()
        active_tab = self._active_tab_name()
        if active_tab == "Live" and self.live_view_running and self.ain_check.isChecked():
            self._update_trend_plots()
        elif active_tab == "Laser Monitor" and self.laser_monitor_running:
            self._update_laser_monitor_plot()

    def _trim_ain_monitor(self) -> None:
        if not self.ain_monitor_time:
            return
        retention_s = max(self.trend_window_s, self.laser_monitor_window_s)
        cutoff = self.ain_monitor_time[-1] - retention_s
        while self.ain_monitor_time and self.ain_monitor_time[0] < cutoff:
            self.ain_monitor_time.popleft()
            self.ain0_monitor_values.popleft()
            self.laser_power_monitor_values.popleft()

    def _ain_monitor_arrays(
        self, window_s: float | None = None
    ) -> dict[str, np.ndarray]:
        if not self.ain_monitor_time:
            empty = np.array([], dtype=float)
            return {"t": empty, "ain0": empty, "laser_power": empty}

        display_window_s = (
            self.trend_window_s if window_s is None else max(0.1, float(window_s))
        )
        t_abs = np.asarray(self.ain_monitor_time, dtype=float)
        cutoff = t_abs[-1] - display_window_s
        mask = t_abs >= cutoff
        t_selected = t_abs[mask]
        window_start = max(t_abs[-1] - display_window_s, t_selected[0])

        return {
            "t": t_selected - window_start,
            "ain0": np.asarray(self.ain0_monitor_values, dtype=float)[mask] * 1000.0,
            "laser_power": np.asarray(
                self.laser_power_monitor_values, dtype=float
            )[mask],
        }

    def _handle_slow_monitor_status(self, message: str) -> None:
        logger.info("slow monitor status: %s", message)

    def _check_acquisition_watchdog(self) -> None:
        if self.worker is None or self.last_frame_time is None:
            return
        elapsed = time.monotonic() - self.last_frame_time
        if elapsed > ACQUISITION_STALL_S:
            self.status_bar.setText("Acquisition stalled")
            logger.warning("acquisition stalled elapsed=%.2fs", elapsed)

    def _handle_logging_status(self, message: str) -> None:
        self.log_label.setText(message)
        logger.info("logging status: %s", message)

    def _handle_worker_error(self, message: str) -> None:
        if "Spectrum" in message:
            self.spectrum_recording = False
        self.status_bar.setText(message)
        logger.error("worker error: %s", message)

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

        self.laser_on_btn.setEnabled(False)
        self.laser_off_btn.setEnabled(False)
        self.status_bar.setText(f"Laser ON requested via {LASER_ENABLE_PIN}")
        self.laser_command_requested.emit(self.rp, True, False)

    def laser_disable(self) -> None:
        if self.rp is None or not self.rp.is_connected:
            self.laser_on = False
            self.laser_modulation_on = False
            self._sync_indicators()
            self.update_laser_button_state()
            return

        # Safety order: stop OUT1 modulation first, then disable the laser
        # enable line. STOP_ASG is idempotent, so send it even if the GUI's
        # cached modulation state is stale.
        self.asg_status_label.setText("Stopping OUT1 modulation for Laser OFF...")
        self.pyrpl_command_requested.emit(
            {
                "kind": "asg_stop",
                "host": self.ip_box.text().strip(),
                "port": self.redpitaya_port,
                "module": self.asg_module_box.currentText(),
            }
        )

        self.laser_on = False
        self._sync_indicators()
        self.update_laser_button_state()
        self.status_bar.setText(
            f"Stopping modulation and disabling laser via {LASER_ENABLE_PIN}"
        )
        self.laser_command_requested.emit(self.rp, False, False)

    def _handle_laser_command_finished(
        self, ok: bool, state: bool, message: str, close_after: bool
    ) -> None:
        if ok:
            self.laser_on = state
            if close_after:
                self.rp = None
                self.status_bar.setText("Disconnected | Laser OFF")
                self.system_label.setText(f"System idle\n{APP_VERSION}")
                self._sync_indicators(scpi_state="Unknown")
            else:
                self.status_bar.setText(
                    f"Connected | Laser {'ON' if state else 'OFF'} via {LASER_ENABLE_PIN}"
                )
                self._sync_indicators()
        else:
            self.status_bar.setText(f"Laser command failed: {message}")
            self.laser_on = not state
            self._sync_indicators()
        self.laser_on_btn.setEnabled(True)
        self.laser_off_btn.setEnabled(True)
        self.update_laser_button_state()

    def start_live_view(self) -> None:
        self.live_view_running = True
        self._sync_view_run_buttons()
        self._update_trend_plots()
        self.status_bar.setText(f"Live plot running | Laser {'ON' if self.laser_on else 'OFF'}")

    def stop_live_view(self) -> None:
        self.live_view_running = False
        self._sync_view_run_buttons()
        self.status_bar.setText(f"Live plot paused | Laser {'ON' if self.laser_on else 'OFF'}")

    def start_laser_monitor_view(self) -> None:
        self.laser_monitor_running = True
        self._sync_view_run_buttons()
        self._update_laser_monitor_plot()
        self.status_bar.setText("Laser monitor running")

    def stop_laser_monitor_view(self) -> None:
        self.laser_monitor_running = False
        self._sync_view_run_buttons()
        self.status_bar.setText("Laser monitor stopped")

    def start_xy_view(self) -> None:
        self.xy_running = True
        self._sync_view_run_buttons()
        self._update_xy_plot()
        self.status_bar.setText("XY plot running")

    def stop_xy_view(self) -> None:
        self.xy_running = False
        self._sync_view_run_buttons()
        self.status_bar.setText("XY plot stopped")

    def start_scope_debug_view(self) -> None:
        if self.scope_trigger_mode_box.currentText() == "Single":
            self.scope_trigger_mode_box.setCurrentText("Normal")
        self.scope_single_waiting = False
        self.scope_debug_running = True
        self.update_pyrpl_scope_settings()
        self._sync_view_run_buttons()
        self._update_scope_debug_plot()
        self.status_bar.setText("Scope running")

    def stop_scope_debug_view(self) -> None:
        self.scope_single_waiting = False
        self.scope_debug_running = False
        self._sync_view_run_buttons()
        self.status_bar.setText("Scope stopped")

    def _sync_view_run_buttons(self) -> None:
        pairs = (
            ("live_run_btn", "live_stop_btn", self.live_view_running),
            ("laser_monitor_run_btn", "laser_monitor_stop_btn", self.laser_monitor_running),
            ("xy_run_btn", "xy_stop_btn", self.xy_running),
            ("scope_debug_run_btn", "scope_debug_stop_btn", self.scope_debug_running),
        )
        for run_name, stop_name, running in pairs:
            run_btn = getattr(self, run_name, None)
            stop_btn = getattr(self, stop_name, None)
            if run_btn is not None:
                run_btn.setEnabled(not running)
            if stop_btn is not None:
                stop_btn.setEnabled(running)

    def _plot_interval_elapsed(self, attr_name: str, interval_s: float) -> bool:
        now = time.monotonic()
        last = float(getattr(self, attr_name, 0.0))
        if now - last < interval_s:
            return False
        setattr(self, attr_name, now)
        return True

    def handle_data(self, packet: dict[str, Any]) -> None:
        self.latest_ch1 = packet["ch1"]
        self.latest_ch2 = packet["ch2"]
        packet_ain = float(packet.get("ain", np.nan))
        if np.isfinite(packet_ain):
            self.latest_ain = packet_ain
        self.latest_fs = packet["fs"]
        self.last_frame_time = time.monotonic()
        logger.debug("acquisition frame received fs=%s ch1=%s ch2=%s", self.latest_fs, self.latest_ch1.size, self.latest_ch2.size)

        now = time.time() - self.t0
        lp11x_mean = self._mean(self.latest_ch1)
        lp11y_mean = self._mean(self.latest_ch2)
        lp11x_rms = self._rms(self.latest_ch1)
        lp11y_rms = self._rms(self.latest_ch2)
        monitor_pd_voltage = float(self.latest_ain)
        laser_power_mw = self._laser_power_mw(monitor_pd_voltage)
        self._append_trend_values(
            now,
            lp11x_mean,
            lp11x_rms,
            lp11y_mean,
            lp11y_rms,
            monitor_pd_voltage,
            laser_power_mw,
        )
        self._append_live_waveform_values(
            now,
            self.latest_ch1,
            self.latest_ch2,
            self.latest_fs,
            packet,
        )

        self._sync_indicators(ch1_rms=lp11x_rms, ch2_rms=lp11y_rms)
        if self.spectrum_recording:
            self.spectrum_frame_requested.emit(packet)
        active_tab = self._active_tab_name()
        if active_tab == "Spectrum" and self.live_fft_check.isChecked():
            live_fft_packet = dict(packet)
            live_fft_packet["backend"] = self.rp
            live_fft_packet["live_fft_length"] = int(
                self.live_fft_length_box.currentData()
            )
            live_fft_packet["live_fft_interval_s"] = float(
                self.live_fft_interval_box.value()
            )
            live_fft_packet["live_fft_window"] = (
                self.live_fft_window_box.currentText().lower()
            )
            live_fft_packet["live_fft_ch1"] = (
                self.live_fft_ch1_check.isChecked()
            )
            live_fft_packet["live_fft_ch2"] = (
                self.live_fft_ch2_check.isChecked()
            )
            self.live_spectrum_frame_requested.emit(live_fft_packet)
        plot_t0 = time.perf_counter()
        self.acquisition_update_count += 1
        if (
            active_tab == "Live"
            and self.live_view_running
            and self._plot_interval_elapsed(
                "_last_live_plot_monotonic",
                LIVE_PLOT_UPDATE_INTERVAL_S,
            )
        ):
            self._update_trend_plots()
        elif (
            active_tab == "Laser Monitor"
            and self.laser_monitor_running
            and self._plot_interval_elapsed(
                "_last_laser_monitor_plot_monotonic",
                MONITOR_PLOT_UPDATE_INTERVAL_S,
            )
        ):
            self._update_laser_monitor_plot()
        elif active_tab == "Scope" and self.scope_debug_running:
            packet_timestamp = float(packet.get("timestamp", 0.0))
            trigger_mode = self.scope_trigger_mode_box.currentText().lower()
            triggered = self._scope_trigger_crossing() is not None
            self._scope_last_triggered = triggered

            if self.scope_single_waiting:
                if (
                    packet_timestamp >= self.scope_single_armed_at
                    and triggered
                ):
                    self._update_scope_debug_plot()
                    self.scope_single_waiting = False
                    self.scope_debug_running = False
                    self._sync_view_run_buttons()
                    self.status_bar.setText("Single triggered capture complete")
            elif trigger_mode != "normal" or triggered:
                plot_now = time.monotonic()
                if plot_now - self._last_scope_plot_monotonic >= (1.0 / 12.0):
                    self._update_scope_debug_plot()
                    self._last_scope_plot_monotonic = plot_now
        elif (
            active_tab == "XY"
            and self.xy_running
            and self.acquisition_update_count % 5 == 0
        ):
            self._update_xy_plot()
        logger.debug("plot update %.3f ms", (time.perf_counter() - plot_t0) * 1000.0)
        self._queue_log_row(packet, lp11x_mean, lp11x_rms, lp11y_mean, lp11y_rms)

    def _append_live_waveform_values(
        self,
        frame_end_s: float,
        ch1: np.ndarray,
        ch2: np.ndarray,
        fs: float,
        packet: dict[str, Any],
    ) -> None:
        if not np.isfinite(fs) or fs <= 0:
            return
        n = max(ch1.size, ch2.size)
        if n == 0:
            return

        target_points_per_frame = max(64, MAX_LIVE_ROLLING_POINTS // 200)
        stride = max(1, int(np.ceil(n / target_points_per_frame)))
        sample_positions = np.arange(0, n, stride, dtype=int)
        sample_count = sample_positions.size

        stream_end = packet.get("stream_end_sample_index")
        stream_timing = stream_end is not None
        if stream_timing:
            try:
                end_index = int(stream_end)
            except (TypeError, ValueError):
                stream_timing = False

        if stream_timing:
            frame_start_index = end_index - n + 1
            sample_indices = frame_start_index + sample_positions
            t = sample_indices.astype(float) / fs
        else:
            sample_offsets = sample_positions.astype(float) + (stride - 1) * 0.5
            t = frame_end_s - (n - 1 - np.minimum(sample_offsets, n - 1)) / fs

        ch1_plot = self._resample_channel_for_live(ch1, n, stride)
        ch2_plot = self._resample_channel_for_live(ch2, n, stride)

        if stream_timing:
            last_index = self.live_wave_last_sample_index
            if last_index is not None:
                keep = sample_indices > last_index
                if not np.any(keep):
                    return
                first_kept_index = int(sample_indices[keep][0])
                if first_kept_index > last_index + stride * 2:
                    gap_t = (last_index + stride) / fs
                    self.live_wave_time.append(float(gap_t))
                    self.live_wave_in1.append(np.nan)
                    self.live_wave_in2.append(np.nan)
                t = t[keep]
                sample_indices = sample_indices[keep]
                ch1_plot = ch1_plot[:sample_count][keep]
                ch2_plot = ch2_plot[:sample_count][keep]
            self.live_wave_last_sample_index = int(sample_indices[-1])
        elif self.live_wave_time:
            last_t = float(self.live_wave_time[-1])
            if frame_end_s < last_t:
                self.live_wave_time.clear()
                self.live_wave_in1.clear()
                self.live_wave_in2.clear()
                self.live_wave_last_sample_index = None
            else:
                min_step_s = 0.5 * stride / fs
                keep = t > (last_t + min_step_s)
                if not np.any(keep):
                    return
                t = t[keep]
                ch1_plot = ch1_plot[:sample_count][keep]
                ch2_plot = ch2_plot[:sample_count][keep]

        for index, timestamp in enumerate(t):
            self.live_wave_time.append(float(timestamp))
            self.live_wave_in1.append(float(ch1_plot[index]) if index < ch1_plot.size else np.nan)
            self.live_wave_in2.append(float(ch2_plot[index]) if index < ch2_plot.size else np.nan)
        self._trim_live_waveforms()

    @staticmethod
    def _resample_channel_for_live(channel: np.ndarray, frame_size: int, stride: int) -> np.ndarray:
        if channel.size == 0:
            return np.full(int(np.ceil(frame_size / stride)), np.nan, dtype=float)
        return np.asarray(channel, dtype=float)[::stride]

    def _trim_live_waveforms(self) -> None:
        if not self.live_wave_time:
            return
        cutoff = self.live_wave_time[-1] - self.trend_window_s
        while self.live_wave_time and self.live_wave_time[0] < cutoff:
            self.live_wave_time.popleft()
            self.live_wave_in1.popleft()
            self.live_wave_in2.popleft()

    def _append_trend_values(
        self,
        timestamp_s: float,
        lp11x_mean: float,
        lp11x_rms: float,
        lp11y_mean: float,
        lp11y_rms: float,
        monitor_pd_voltage: float,
        laser_power_mw: float,
    ) -> None:
        self.trend_time.append(timestamp_s)
        self.lp11x_mean_values.append(lp11x_mean)
        self.lp11x_rms_values.append(lp11x_rms)
        self.lp11y_mean_values.append(lp11y_mean)
        self.lp11y_rms_values.append(lp11y_rms)
        self.monitor_pd_values.append(monitor_pd_voltage)
        self.laser_power_values.append(laser_power_mw)
        self._trim_trends()

    def _trim_trends(self) -> None:
        if not self.trend_time:
            return
        cutoff = self.trend_time[-1] - self.trend_window_s
        while self.trend_time and self.trend_time[0] < cutoff:
            self.trend_time.popleft()
            self.lp11x_mean_values.popleft()
            self.lp11x_rms_values.popleft()
            self.lp11y_mean_values.popleft()
            self.lp11y_rms_values.popleft()
            self.monitor_pd_values.popleft()
            self.laser_power_values.popleft()

    def _trend_arrays(self) -> dict[str, np.ndarray]:
        if not self.trend_time:
            empty = np.array([], dtype=float)
            return {
                "t": empty,
                "lp11x_mean": empty,
                "lp11x_rms": empty,
                "lp11y_mean": empty,
                "lp11y_rms": empty,
                "monitor_pd": empty,
                "laser_power": empty,
            }
        t_abs = np.asarray(self.trend_time, dtype=float)
        window_start = max(t_abs[-1] - self.trend_window_s, t_abs[0])
        return {
            "t": t_abs - window_start,
            "lp11x_mean": np.asarray(self.lp11x_mean_values, dtype=float) * 1000.0,
            "lp11x_rms": np.asarray(self.lp11x_rms_values, dtype=float) * 1000.0,
            "lp11y_mean": np.asarray(self.lp11y_mean_values, dtype=float) * 1000.0,
            "lp11y_rms": np.asarray(self.lp11y_rms_values, dtype=float) * 1000.0,
            "monitor_pd": np.asarray(self.monitor_pd_values, dtype=float) * 1000.0,
            "laser_power": np.asarray(self.laser_power_values, dtype=float),
        }

    def _live_wave_arrays(self) -> dict[str, np.ndarray]:
        if not self.live_wave_time:
            empty = np.array([], dtype=float)
            return {"t": empty, "in1": empty, "in2": empty}
        t_abs = np.asarray(self.live_wave_time, dtype=float)
        window_start = max(t_abs[-1] - self.trend_window_s, t_abs[0])
        return {
            "t": t_abs - window_start,
            "in1": np.asarray(self.live_wave_in1, dtype=float) * 1000.0,
            "in2": np.asarray(self.live_wave_in2, dtype=float) * 1000.0,
        }

    def _update_trend_plots(self) -> None:
        if self.live_mode_box.currentData() == "waveform":
            wave = self._live_wave_arrays()
            monitor = self._ain_monitor_arrays()
            t = wave["t"]
            show_x = self.ch1_check.isChecked()
            show_y = self.ch2_check.isChecked()
            show_pd = self.ain_check.isChecked()
            self.lp11x_rms_curve.setData(t, wave["in1"]) if show_x else self.lp11x_rms_curve.setData([])
            self.lp11y_rms_curve.setData(t, wave["in2"]) if show_y else self.lp11y_rms_curve.setData([])
            self.monitor_pd_curve.setData(monitor["t"], monitor["ain0"]) if show_pd else self.monitor_pd_curve.setData([])
            values = self._finite_plot_values(
                wave["in1"] if show_x else np.array([], dtype=float),
                wave["in2"] if show_y else np.array([], dtype=float),
                monitor["ain0"] if show_pd else np.array([], dtype=float),
            )
            x_axis = t if t.size else monitor["t"]
            self._scale_plot(
                self.trend_plot,
                x_axis,
                values,
                minimum_span=0.05,
                floor_zero=False,
                window_s=self.trend_window_s,
            )
            return

        data = self._trend_arrays()
        monitor = self._ain_monitor_arrays()
        t = data["t"]
        show_x = self.ch1_check.isChecked()
        show_y = self.ch2_check.isChecked()
        show_pd = self.ain_check.isChecked()
        self.lp11x_rms_curve.setData(t, data["lp11x_rms"]) if show_x else self.lp11x_rms_curve.setData([])
        self.lp11y_rms_curve.setData(t, data["lp11y_rms"]) if show_y else self.lp11y_rms_curve.setData([])
        self.monitor_pd_curve.setData(monitor["t"], monitor["laser_power"]) if show_pd else self.monitor_pd_curve.setData([])
        values = self._finite_plot_values(
            data["lp11x_rms"] if show_x else np.array([], dtype=float),
            data["lp11y_rms"] if show_y else np.array([], dtype=float),
            monitor["laser_power"] if show_pd else np.array([], dtype=float),
        )
        x_axis = t if t.size else monitor["t"]
        self._scale_plot(
            self.trend_plot,
            x_axis,
            values,
            minimum_span=0.05,
            window_s=self.trend_window_s,
        )

    def _update_laser_monitor_plot(self) -> None:
        data = self._ain_monitor_arrays(self.laser_monitor_window_s)
        t = data["t"]

        self.laser_power_monitor_curve.setData(t, data["laser_power"])
        power_values = self._finite_plot_values(data["laser_power"])
        self._scale_plot(
            self.laser_monitor_plot,
            t,
            power_values,
            minimum_span=0.5,
            window_s=self.laser_monitor_window_s,
        )

        self.ain0_raw_curve.setData(t, data["ain0"])
        ain_values = self._finite_plot_values(data["ain0"])
        self._scale_plot(
            self.ain0_raw_plot,
            t,
            ain_values,
            minimum_span=0.5,
            window_s=self.laser_monitor_window_s,
        )

    def _scope_trigger_crossing(self) -> float | None:
        """Return the selected trigger crossing in sample coordinates.

        The fractional sample position is linearly interpolated.  This is a
        display-only trigger reference and does not modify acquisition data.
        """
        source = str(self.scope_trigger_box.currentData())
        if source == "immediately":
            return None

        values = (
            np.asarray(self.latest_ch1, dtype=float)
            if source.startswith("ch1_")
            else np.asarray(self.latest_ch2, dtype=float)
        )
        if values.size < 2:
            return None

        level = float(self.scope_trigger_level_box.value()) / 1000.0
        finite = np.isfinite(values[:-1]) & np.isfinite(values[1:])
        rising = source.endswith("positive_edge")
        if rising:
            indices = np.flatnonzero(
                finite & (values[:-1] < level) & (values[1:] >= level)
            )
        else:
            indices = np.flatnonzero(
                finite & (values[:-1] > level) & (values[1:] <= level)
            )
        if indices.size == 0:
            return None

        # Prefer the crossing nearest the middle of the acquired record.  This
        # keeps the displayed trigger reference stable from frame to frame.
        target = 0.5 * (values.size - 1)
        index = int(indices[np.argmin(np.abs(indices.astype(float) - target))])
        y0 = float(values[index])
        y1 = float(values[index + 1])
        denominator = y1 - y0
        fraction = 0.0 if denominator == 0.0 else (level - y0) / denominator
        return float(index) + max(0.0, min(1.0, float(fraction)))

    def _update_scope_debug_plot(self) -> None:
        ch1 = np.asarray(self.latest_ch1, dtype=float)
        ch2 = np.asarray(self.latest_ch2, dtype=float)
        fs = float(self.latest_fs)

        if not np.isfinite(fs) or fs <= 0:
            self.ch1_curve.setData([])
            self.ch2_curve.setData([])
            self.scope_raw_status_label.setText(
                "Waiting for a valid acquisition frame"
            )
            return

        n = max(ch1.size, ch2.size)
        if n <= 0:
            self.ch1_curve.setData([])
            self.ch2_curve.setData([])
            return

        trigger_crossing = self._scope_trigger_crossing()
        trigger_source = str(self.scope_trigger_box.currentData())
        if trigger_source == "immediately":
            reference_sample = 0.5 * (n - 1)
            triggered = True
        elif trigger_crossing is not None:
            reference_sample = trigger_crossing
            triggered = True
        else:
            reference_sample = 0.5 * (n - 1)
            triggered = False

        # Trigger alignment is display-only: raw latest_ch1/latest_ch2 remain
        # untouched for FFT, logging, live view, and all other tabs.
        x = (np.arange(n, dtype=float) - reference_sample) / fs

        y1 = ch1 * 1000.0
        y2 = ch2 * 1000.0

        if self.scope_ac_display_check.isChecked():
            if y1.size:
                y1 = y1 - float(np.nanmean(y1))
            if y2.size:
                y2 = y2 - float(np.nanmean(y2))

        y1 = y1 + float(self.scope_ch1_offset_box.value())
        y2 = y2 + float(self.scope_ch2_offset_box.value())

        show1 = self.scope_in1_check.isChecked()
        show2 = self.scope_in2_check.isChecked()

        self.ch1_curve.setData(x[: y1.size], y1) if show1 else self.ch1_curve.setData([])
        self.ch2_curve.setData(x[: y2.size], y2) if show2 else self.ch2_curve.setData([])

        time_div = float(self.scope_time_div_box.currentData())
        total_span = 10.0 * time_div
        center = float(self.scope_horizontal_position_box.value()) / 1000.0
        self.scope_plot.setXRange(
            center - total_span / 2.0,
            center + total_span / 2.0,
            padding=0,
        )

        enabled_scales = []
        if show1:
            enabled_scales.append(float(self.scope_ch1_div_box.currentData()))
        if show2:
            enabled_scales.append(float(self.scope_ch2_div_box.currentData()))
        volts_div_mv = max(enabled_scales) if enabled_scales else 100.0
        vertical_span = 8.0 * volts_div_mv
        self.scope_plot.setYRange(
            -vertical_span / 2.0,
            vertical_span / 2.0,
            padding=0,
        )

        trigger_level = float(self.scope_trigger_level_box.value())
        self.scope_trigger_line.setValue(trigger_level)
        self.scope_trigger_line.setVisible(trigger_source != "immediately")

        m1 = self._scope_measurements(ch1, fs) if show1 and ch1.size else None
        m2 = self._scope_measurements(ch2, fs) if show2 and ch2.size else None

        parts = []
        if m1:
            parts.append(
                f"In1: {m1['vpp']*1000:.2f} mVpp | "
                f"{m1['rms']*1000:.2f} mVrms | "
                f"{m1['frequency']:.2f} Hz"
            )
        if m2:
            parts.append(
                f"In2: {m2['vpp']*1000:.2f} mVpp | "
                f"{m2['rms']*1000:.2f} mVrms | "
                f"{m2['frequency']:.2f} Hz"
            )
        trigger_state = "triggered" if triggered else "waiting"
        parts.append(
            f"Trigger: {self.scope_trigger_mode_box.currentText()} / "
            f"{self.scope_trigger_box.currentText()} / "
            f"{trigger_level:.2f} mV / {trigger_state}"
        )
        self.scope_measurements_label.setText("   ||   ".join(parts))

        frame_duration = n / fs
        self.scope_raw_status_label.setText(
            f"{n} samples | {fs/1e6:.3f} MSa/s | "
            f"frame {frame_duration*1e3:.3f} ms | "
            f"{time_div*1e3:.3f} ms/div"
        )

    @staticmethod
    def _scope_measurements(values: np.ndarray, fs: float) -> dict[str, float]:
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size < 4 or not np.isfinite(fs) or fs <= 0:
            return {
                "vpp": np.nan,
                "rms": np.nan,
                "mean": np.nan,
                "frequency": np.nan,
            }

        mean = float(np.mean(arr))
        centered = arr - mean
        vpp = float(np.max(arr) - np.min(arr))
        rms = float(np.sqrt(np.mean(centered * centered)))

        threshold = 0.5 * (float(np.max(arr)) + float(np.min(arr)))
        indices = np.flatnonzero(
            (arr[:-1] < threshold) & (arr[1:] >= threshold)
        )
        crossings: list[float] = []
        for index in indices:
            y0 = float(arr[index])
            y1 = float(arr[index + 1])
            denominator = y1 - y0
            if denominator == 0.0:
                continue
            fraction = (threshold - y0) / denominator
            crossings.append(float(index) + float(fraction))

        frequency = np.nan
        if len(crossings) >= 2:
            crossing_array = np.asarray(crossings, dtype=float)
            cycle_number = np.arange(crossing_array.size, dtype=float)
            # A linear fit over every available cycle averages crossing noise
            # and removes the whole-sample period quantisation that produced
            # readings such as 1017 Hz for a nominal 1000 Hz signal.
            samples_per_cycle = float(
                np.polyfit(cycle_number, crossing_array, 1)[0]
            )
            if np.isfinite(samples_per_cycle) and samples_per_cycle > 0:
                frequency = float(fs / samples_per_cycle)

        return {
            "vpp": vpp,
            "rms": rms,
            "mean": mean,
            "frequency": frequency,
        }

    def scope_auto_set(self) -> None:
        channels: list[tuple[str, np.ndarray, SteppedScopeDial, ContinuousScopeDial]] = []
        if self.scope_in1_check.isChecked() and self.latest_ch1.size:
            channels.append(
                (
                    "ch1_positive_edge",
                    np.asarray(self.latest_ch1, dtype=float),
                    self.scope_ch1_div_box,
                    self.scope_ch1_offset_box,
                )
            )
        if self.scope_in2_check.isChecked() and self.latest_ch2.size:
            channels.append(
                (
                    "ch2_positive_edge",
                    np.asarray(self.latest_ch2, dtype=float),
                    self.scope_ch2_div_box,
                    self.scope_ch2_offset_box,
                )
            )
        fs = float(self.latest_fs)
        if not channels or not np.isfinite(fs) or fs <= 0:
            self.status_bar.setText("Auto Set needs a valid scope frame")
            return

        measurements = [
            (source, values, div_box, offset_box, self._scope_measurements(values, fs))
            for source, values, div_box, offset_box in channels
        ]
        active = max(
            measurements,
            key=lambda item: (
                item[4]["vpp"] if np.isfinite(item[4]["vpp"]) else -np.inf
            ),
        )

        for _source, _values, div_box, offset_box, measurement in measurements:
            vpp_mv = max(
                1.0,
                float(measurement["vpp"]) * 1000.0
                if np.isfinite(measurement["vpp"])
                else 1.0,
            )
            target_mv_div = vpp_mv / 6.0
            best = min(
                range(div_box.count()),
                key=lambda i: abs(float(div_box.itemData(i)) - target_mv_div),
            )
            div_box.setCurrentIndex(best)
            mean_mv = (
                float(measurement["mean"]) * 1000.0
                if np.isfinite(measurement["mean"])
                else 0.0
            )
            offset_box.setValue(-mean_mv)

        source, values, _div_box, _offset_box, measurement = active
        frequency = float(measurement["frequency"])
        if np.isfinite(frequency) and frequency > 0:
            target_time_div = 2.0 / (10.0 * frequency)
            best = min(
                range(self.scope_time_div_box.count()),
                key=lambda i: abs(
                    float(self.scope_time_div_box.itemData(i)) - target_time_div
                ),
            )
            self.scope_time_div_box.setCurrentIndex(best)

        finite = values[np.isfinite(values)]
        if finite.size:
            trigger_level_v = 0.5 * (
                float(np.min(finite)) + float(np.max(finite))
            )
            self.scope_trigger_level_box.setValue(trigger_level_v * 1000.0)

        trigger_index = self.scope_trigger_box.findData(source)
        if trigger_index >= 0:
            self.scope_trigger_box.setCurrentIndex(trigger_index)
        self.scope_trigger_mode_box.setCurrentText("Auto")
        self.scope_horizontal_position_box.setValue(0.0)
        self.update_pyrpl_scope_settings()
        self._update_scope_debug_plot()
        self.status_bar.setText("Scope Auto Set complete")

    def capture_scope_single(self) -> None:
        if self.scope_trigger_box.currentData() == "immediately":
            source = (
                "ch1_positive_edge"
                if self.scope_in1_check.isChecked()
                else "ch2_positive_edge"
            )
            trigger_index = self.scope_trigger_box.findData(source)
            if trigger_index >= 0:
                self.scope_trigger_box.setCurrentIndex(trigger_index)
        self.scope_trigger_mode_box.setCurrentText("Single")
        self.scope_single_armed_at = time.time()
        self.scope_single_waiting = True
        self.scope_debug_running = True
        self.update_pyrpl_scope_settings()
        self._sync_view_run_buttons()
        self.status_bar.setText(
            "Single capture armed; waiting for the selected trigger"
        )

    def _update_xy_plot(self) -> None:
        if not (self.ch1_check.isChecked() and self.ch2_check.isChecked()):
            self.xy_curve.setData([])
            return
        y1 = self.latest_ch1[-MAX_TIME_PLOT_SAMPLES:] * 1000.0
        y2 = self.latest_ch2[-MAX_TIME_PLOT_SAMPLES:] * 1000.0
        if y1.size and y2.size:
            n = min(y1.size, y2.size)
            step = max(1, n // MAX_PHASE_POINTS)
            x_phase = y1[:n:step]
            y_phase = y2[:n:step]
            self.xy_curve.setData(x_phase, y_phase)
            self._scale_xy_plot(x_phase, y_phase)
        else:
            self.xy_curve.setData([])

    def _scale_trend_plot(self) -> None:
        data = self._trend_arrays()
        t = data["t"]
        values = self._finite_plot_values(
            data["lp11x_rms"] if self.ch1_check.isChecked() else np.array([], dtype=float),
            data["lp11y_rms"] if self.ch2_check.isChecked() else np.array([], dtype=float),
            data["monitor_pd"] if self.ain_check.isChecked() else np.array([], dtype=float),
        )
        self._scale_plot(self.trend_plot, t, values, minimum_span=0.05, floor_zero=False)

    def _scale_plot(
        self,
        plot: pg.PlotWidget,
        x: np.ndarray,
        y: np.ndarray,
        minimum_span: float,
        floor_zero: bool = False,
        window_s: float | None = None,
    ) -> None:
        plot.setXRange(0, self.trend_window_s if window_s is None else window_s, padding=0)
        if y.size:
            ymin, ymax = self._robust_limits(y, minimum_span=minimum_span)
            if floor_zero and np.nanmin(y) >= 0:
                ymin = 0.0
                ymax = max(ymax, minimum_span)
            plot.setYRange(ymin, ymax, padding=0)
        else:
            plot.setYRange(-1, 1, padding=0)

    def set_trend_window(self) -> None:
        self.trend_window_s = float(self.trend_window_box.currentData())
        self._trim_trends()
        self._trim_live_waveforms()
        self._trim_ain_monitor()
        self._update_channel_visibility()

    def set_laser_monitor_window(self) -> None:
        self.laser_monitor_window_s = float(
            self.laser_monitor_window_box.currentData()
        )
        self._trim_ain_monitor()
        if self.laser_monitor_running:
            self._update_laser_monitor_plot()

    def clear_trends(self) -> None:
        self.trend_time.clear()
        self.lp11x_mean_values.clear()
        self.lp11x_rms_values.clear()
        self.lp11y_mean_values.clear()
        self.lp11y_rms_values.clear()
        self.monitor_pd_values.clear()
        self.laser_power_values.clear()
        self.live_wave_time.clear()
        self.live_wave_in1.clear()
        self.live_wave_in2.clear()
        self.live_wave_last_sample_index = None
        self.ain_monitor_time.clear()
        self.ain0_monitor_values.clear()
        self.laser_power_monitor_values.clear()
        self._update_channel_visibility()
        self.status_bar.setText("Trends cleared")

    def _update_live_mode(self) -> None:
        if self.live_mode_box.currentData() == "waveform":
            self.trend_plot.setLabel("left", "Detector signal", units="mV")
            self.status_bar.setText("Live view set to rolling waveform")
        else:
            self.trend_plot.setLabel("left", "RMS / monitor", units="mV")
            self.status_bar.setText("Live view set to RMS trend")
        self._update_trend_plots()

    def _update_channel_visibility(self) -> None:
        self._update_active_tab_plot()

    def _scale_xy_plot(self, x: np.ndarray, y: np.ndarray) -> None:
        x_data = self._finite_plot_values(x)
        y_data = self._finite_plot_values(y)
        if x_data.size == 0 or y_data.size == 0:
            self.xy_plot.setXRange(-1, 1, padding=0)
            self.xy_plot.setYRange(-1, 1, padding=0)
            return

        xmin, xmax = self._robust_limits(x_data, minimum_span=0.5)
        ymin, ymax = self._robust_limits(y_data, minimum_span=0.5)
        self.xy_plot.setXRange(xmin, xmax, padding=0)
        self.xy_plot.setYRange(ymin, ymax, padding=0)

    @staticmethod
    def _finite_plot_values(*arrays: np.ndarray) -> np.ndarray:
        values = [
            np.asarray(array, dtype=float)[np.isfinite(array)]
            for array in arrays
            if np.asarray(array).size
        ]
        return np.concatenate(values) if values else np.array([], dtype=float)

    @staticmethod
    def _robust_limits(values: np.ndarray, minimum_span: float) -> tuple[float, float]:
        lo, hi = np.percentile(values, [1.0, 99.0])
        if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
            center = float(np.nanmean(values)) if values.size else 0.0
            half_span = minimum_span / 2.0
            return center - half_span, center + half_span

        span = max(float(hi - lo), minimum_span)
        center = float((hi + lo) / 2.0)
        half_span = span * 0.65
        return center - half_span, center + half_span

    def _handle_spectrum_result(self, result: object) -> None:
        data = dict(result)
        self.fft_progress.setValue(int(data.get("progress", 0)))
        elapsed = float(data.get("elapsed_s", 0.0))
        duration = float(data.get("duration_s", self.spectrum_duration_s))
        self.fft_elapsed_label.setText(
            f"Elapsed: {self._format_duration(elapsed)} / "
            f"{self._format_duration(duration)}"
        )

        if data.get("clear"):
            self.spectrum_recording = False
            self.fft1_curve.setData([])
            self.fft2_curve.setData([])
            self.fft1_peak_marker.setData([])
            self.fft2_peak_marker.setData([])
            self.fft_in1_peak_value.setText("---")
            self.fft_in2_peak_value.setText("---")
            self.fft_resolution_value.setText("---")
            self.fft_record_value.setText("---")
            self.peak_label.setText("Peaks: ---")
            return

        if data.get("progress_only"):
            self.peak_label.setText(
                " | ".join(data.get("messages", ["Collecting record..."]))
            )
            return

        self.fft_plot.setLabel(
            "left",
            "Amplitude spectral magnitude",
            units="dB" if self.log_fft_check.isChecked() else "V",
        )

        if data.get("complete"):
            self.spectrum_recording = False

        f1 = np.asarray(data.get("f1", []), dtype=float)
        y1 = np.asarray(data.get("y1", []), dtype=float)
        f2 = np.asarray(data.get("f2", []), dtype=float)
        y2 = np.asarray(data.get("y2", []), dtype=float)

        self.fft1_curve.setData(f1, y1)
        self.fft2_curve.setData(f2, y2)
        self._update_fft_peak_display(
            f1,
            y1,
            self.fft1_peak_marker,
            self.fft_in1_peak_value,
        )
        self._update_fft_peak_display(
            f2,
            y2,
            self.fft2_peak_marker,
            self.fft_in2_peak_value,
        )

        df = float(data.get("fft_df_hz", np.nan))
        if not np.isfinite(df):
            if f1.size > 1:
                df = float(np.median(np.diff(f1)))
            elif f2.size > 1:
                df = float(np.median(np.diff(f2)))
        self.fft_resolution_value.setText(
            f"{df:.5g} Hz" if np.isfinite(df) else "---"
        )
        self.fft_record_value.setText(
            f"{duration:g} s | {self.spectrum_window.title()} window"
        )
        self.peak_label.setText(
            " | ".join(data.get("messages", ["Peaks: ---"]))
        )

        combined = self._finite_plot_values(y1, y2)
        if combined.size:
            ymin, ymax = self._robust_limits(combined, minimum_span=20.0)
            self.fft_plot.setYRange(ymin, ymax, padding=0.05)
        self._update_fft_frequency_axis()

    def _update_fft_frequency_axis(self, _state: int | None = None) -> None:
        """Apply the selected Hz span in the plot's active coordinate system."""
        log_frequency = self.fft_log_frequency_check.isChecked()
        minimum_hz = float(self.fft_min_box.value())
        maximum_hz = float(self.fft_max_box.value())
        if maximum_hz <= minimum_hz:
            maximum_hz = minimum_hz + 1.0

        self.fft_plot.setLogMode(x=log_frequency, y=False)
        if log_frequency:
            # pyqtgraph transforms frequency data to log10 internally. ViewBox
            # ranges therefore also need log10 coordinates; passing 1..200
            # here would mean 10^1..10^200 Hz and collapse the trace at x=0.
            minimum_hz = max(minimum_hz, 1e-3)
            maximum_hz = max(maximum_hz, minimum_hz * 1.001)
            self.fft_plot.setXRange(
                float(np.log10(minimum_hz)),
                float(np.log10(maximum_hz)),
                padding=0,
            )
        else:
            self.fft_plot.setXRange(minimum_hz, maximum_hz, padding=0)

    def _update_fft_peak_display(
        self,
        frequency: np.ndarray,
        amplitude: np.ndarray,
        marker: pg.ScatterPlotItem,
        label: QLabel,
    ) -> None:
        if frequency.size == 0 or amplitude.size == 0:
            marker.setData([])
            label.setText("---")
            return

        valid = np.isfinite(frequency) & np.isfinite(amplitude)
        if not np.any(valid):
            marker.setData([])
            label.setText("---")
            return

        f = frequency[valid]
        y = amplitude[valid]
        index = int(np.argmax(y))
        peak_f = float(f[index])
        peak_y = float(y[index])

        if self.fft_show_markers_check.isChecked():
            marker.setData([peak_f], [peak_y])
        else:
            marker.setData([])

        unit = "dB" if self.log_fft_check.isChecked() else "V"
        label.setText(f"{peak_f:.4g} Hz | {peak_y:.3g} {unit}")

    def _handle_live_spectrum_result(self, result: object) -> None:
        if self._active_tab_name() != "Spectrum" or not self.live_fft_check.isChecked():
            return

        data = dict(result)
        f1 = np.asarray(data.get("f1", []), dtype=float)
        y1 = np.asarray(data.get("y1", []), dtype=float)
        f2 = np.asarray(data.get("f2", []), dtype=float)
        y2 = np.asarray(data.get("y2", []), dtype=float)

        if self.ch1_check.isChecked():
            self.fft1_curve.setData(f1, y1)
            self._update_fft_peak_display(
                f1, y1, self.fft1_peak_marker, self.fft_in1_peak_value
            )
        else:
            self.fft1_curve.setData([])
            self.fft1_peak_marker.setData([])
            self.fft_in1_peak_value.setText("---")

        if self.ch2_check.isChecked():
            self.fft2_curve.setData(f2, y2)
            self._update_fft_peak_display(
                f2, y2, self.fft2_peak_marker, self.fft_in2_peak_value
            )
        else:
            self.fft2_curve.setData([])
            self.fft2_peak_marker.setData([])
            self.fft_in2_peak_value.setText("---")

        df = float(data.get("fft_df_hz", np.nan))
        if not np.isfinite(df):
            if f1.size > 1:
                df = float(np.median(np.diff(f1)))
            elif f2.size > 1:
                df = float(np.median(np.diff(f2)))
        self.fft_resolution_value.setText(
            f"{df:.5g} Hz" if np.isfinite(df) else "---"
        )
        buffer_duration = float(data.get("buffer_duration_s", np.nan))
        if np.isfinite(buffer_duration):
            self.fft_record_value.setText(
                f"Board FFT record: {buffer_duration:.4g} s"
            )
        else:
            self.fft_record_value.setText("Board FFT record")
        self.peak_label.setText(
            str(data.get("source", "Red Pitaya ARM live FFT"))
        )

    def set_acquisition_interval_ms(self, interval_ms: int) -> None:
        interval_ms = max(1, min(20000, int(interval_ms)))
        if interval_ms != self.update_box.value():
            self.update_box.blockSignals(True)
            self.update_box.setValue(interval_ms)
            self.update_box.blockSignals(False)
        self.acquisition_interval_ms = interval_ms
        if self.worker is not None:
            self.acquisition_interval_requested.emit(interval_ms)
            self.status_bar.setText(
                f"Live acquisition interval set to {interval_ms} ms | "
                f"Laser {'ON' if self.laser_on else 'OFF'}"
            )

    def set_acquisition_decimation(self) -> None:
        decimation = int(self.dec_box.currentData())
        if self.worker is not None:
            self.acquisition_decimation_requested.emit(decimation)
            self.status_bar.setText(
                f"Decimation set to {decimation} | Laser {'ON' if self.laser_on else 'OFF'}"
            )

    def update_pyrpl_scope_settings(self) -> None:
        settings = {
            "trigger_source": str(self.scope_trigger_box.currentData()),
            "trigger_mode": self.scope_trigger_mode_box.currentText().lower(),
            "trigger_level_v": float(self.scope_trigger_level_box.value()) / 1000.0,
            "average": self.scope_average_check.isChecked(),
            "pretrigger": 0.50,
            "timeout_ms": 1000,
        }
        if self.worker is not None:
            self.acquisition_scope_settings_requested.emit(settings)
            self.status_bar.setText("Native FPGA scope settings updated")

    def _schedule_scope_settings_update(self) -> None:
        self.scope_settings_debounce_timer.start()

    def update_laser_button_state(self) -> None:
        self.laser_on_btn.setProperty("active", self.laser_on)
        self.laser_off_btn.setProperty("active", not self.laser_on)
        self.laser_on_btn.style().unpolish(self.laser_on_btn)
        self.laser_on_btn.style().polish(self.laser_on_btn)
        self.laser_off_btn.style().unpolish(self.laser_off_btn)
        self.laser_off_btn.style().polish(self.laser_off_btn)

    def update_spectrum_settings(self) -> None:
        self.spectrum_duration_s = int(self.fft_duration_box.currentData())
        self.spectrum_averaging = self.fft_average_check.isChecked()
        self.spectrum_average_count = self.fft_average_count_box.value()
        self.spectrum_window = self.fft_window_box.currentText().lower()
        self.fft_average_count_box.setEnabled(self.spectrum_averaging)
        settings = {
            "duration_s": self.spectrum_duration_s,
            "averaging": self.spectrum_averaging,
            "average_count": self.spectrum_average_count,
            "window": self.spectrum_window,
            "fmin": self.fft_min_box.value(),
            "fmax": self.fft_max_box.value(),
            "log_amplitude": (
                self.log_fft_check.isChecked()
                if hasattr(self, "log_fft_check") else True
            ),
        }
        self.spectrum_settings_requested.emit(settings)
        if hasattr(self, "fft_plot"):
            self._update_fft_frequency_axis()

    def start_laser_modulation(self) -> None:
        if self.rp is None or not self.rp.is_connected:
            QMessageBox.warning(self, "No Red Pitaya", "Connect to Red Pitaya first.")
            return
        amplitude = float(self.asg_amplitude_box.value())
        offset = float(self.asg_offset_box.value())
        if abs(offset) + amplitude > 1.0:
            QMessageBox.warning(
                self,
                "OUT1 limit",
                "Amplitude plus absolute offset must stay within +/-1 V.",
            )
            return
        reply = QMessageBox.question(
            self,
            "Start laser modulation?",
            "Start analog laser modulation on Red Pitaya OUT1?\n\n"
            f"Waveform: {self.asg_waveform_box.currentText()}\n"
            f"Frequency: {self.asg_frequency_box.value():.6g} Hz\n"
            f"Amplitude: {amplitude:.4g} V, offset: {offset:.4g} V",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self.asg_start_btn.setEnabled(False)
        self.asg_status_label.setText("Starting OUT1 modulation...")
        self.status_bar.setText("Starting native OUT1 modulation")
        self.pyrpl_command_requested.emit(
            {
                "kind": "asg_start",
                "host": self.ip_box.text().strip(),
                "port": self.redpitaya_port,
                "module": self.asg_module_box.currentText(),
                "waveform": str(self.asg_waveform_box.currentData()),
                "frequency_hz": float(self.asg_frequency_box.value()),
                "amplitude_v": amplitude,
                "offset_v": offset,
                "output_direct": "out1",
                "start_phase_deg": float(self.asg_phase_box.value()),
            }
        )

    def stop_laser_modulation(self) -> None:
        self.asg_status_label.setText("Stopping OUT1 modulation...")
        self.status_bar.setText("Stopping native OUT1 modulation")
        self.pyrpl_command_requested.emit(
            {
                "kind": "asg_stop",
                "host": self.ip_box.text().strip(),
                "port": self.redpitaya_port,
                "module": self.asg_module_box.currentText(),
            }
        )

    def sync_lockin_from_modulation(self) -> None:
        self.lockin_frequency_box.setValue(float(self.asg_frequency_box.value()))
        out1_index = self.lockin_output_box.findData("out1")
        if out1_index >= 0:
            self.lockin_output_box.setCurrentIndex(out1_index)
        self.lockin_status_label.setText(
            "Frequency and FPGA timing reference synced from OUT1 modulation"
        )

    def apply_lockin_settings(self) -> None:
        if self.rp is None or not self.rp.is_connected:
            QMessageBox.warning(self, "No Red Pitaya", "Connect to Red Pitaya first.")
            return
        if self.worker is None:
            QMessageBox.warning(
                self,
                "Acquisition not running",
                "Start live acquisition before starting the lock-in.",
            )
            return
        if self.lockin_thread is not None:
            self.stop_lockin()
            return

        settings: dict[str, object] = {
            "input_signal": str(self.lockin_input_box.currentData()),
            "frequency_hz": float(self.lockin_frequency_box.value()),
            "bandwidth_hz": float(self.lockin_bandwidth_box.value()),
            "phase_deg": float(self.lockin_phase_box.value()),
            "gain": float(self.lockin_gain_box.value()),
            "integration_cycles": float(self.lockin_cycles_box.value()),
            "update_s": float(self.lockin_update_box.value()),
            "output_signal": str(self.lockin_signal_box.currentData()),
            "output_direct": str(self.lockin_output_box.currentData()),
        }
        selected_route = str(settings["output_direct"])
        settings["reference_source"] = (
            "out1" if selected_route == "both" else selected_route
        )
        self.lockin_tab.clear_measurements()
        self.lockin_worker = LockInAcquisitionWorker(
            host=self.ip_box.text().strip(),
            port=self.redpitaya_port,
            settings=settings,
            update_s=float(settings["update_s"]),
        )
        self.lockin_thread = QThread(self)
        self.lockin_worker.moveToThread(self.lockin_thread)
        self.lockin_thread.started.connect(self.lockin_worker.run)
        self.lockin_worker.data_ready.connect(self._handle_lockin_measurement)
        self.lockin_worker.status.connect(self._handle_lockin_status)
        self.lockin_worker.finished.connect(self.lockin_thread.quit)
        self.lockin_worker.finished.connect(self.lockin_worker.deleteLater)
        self.lockin_thread.finished.connect(self.lockin_thread.deleteLater)
        self.lockin_thread.finished.connect(self._clear_lockin_thread)
        self.lockin_apply_btn.setEnabled(False)
        self.lockin_stop_btn.setEnabled(True)
        route = str(settings["output_direct"])
        reference_text = (
            "internal FPGA reference" if route == "off"
            else f"{route.upper()} timing reference; output routing disabled"
        )
        self.lockin_status_label.setText(
            f"Starting board lock-in ({reference_text})..."
        )
        self.lockin_thread.start()

    def stop_lockin(self) -> None:
        if self.lockin_worker is not None:
            self.lockin_worker.stop()
            self.lockin_status_label.setText("Stopping lock-in...")
        elif self.lockin_thread is not None:
            self.lockin_thread.quit()
        else:
            self.lockin_apply_btn.setEnabled(True)
            self.lockin_stop_btn.setEnabled(False)

    def _clear_lockin_thread(self) -> None:
        self.lockin_worker = None
        self.lockin_thread = None
        self.lockin_apply_btn.setEnabled(True)
        self.lockin_stop_btn.setEnabled(False)
        self.lockin_status_label.setText("Lock-in stopped")

    def _handle_lockin_measurement(self, measurement: object) -> None:
        data = dict(measurement)
        self.lockin_tab.append_measurement(data)
        route = str(data.get("output_direct", "off"))
        route_text = (
            "internal FPGA reference" if route == "off"
            else f"{route.upper()} reference (not driven by lock-in)"
        )
        timing_text = (
            "FPGA+ASG coherent" if bool(data.get("asg_coherent", False))
            else "FPGA sample timed" if bool(data.get("fpga_sample_timed", False))
            else "legacy timing"
        )
        self.lockin_status_label.setText(
            f"{self.lockin_input_box.currentText()} @ "
            f"{float(data.get('reference_frequency_hz', self.lockin_frequency_box.value())):.9g} Hz | "
            f"{timing_text} | {route_text}"
        )

    def _handle_lockin_status(self, message: str) -> None:
        self.lockin_status_label.setText(message)

    def apply_pid_settings(self) -> None:
        if self.rp is None or not self.rp.is_connected:
            QMessageBox.warning(self, "No Red Pitaya", "Connect to Red Pitaya first.")
            return
        if self.pid_output_box.currentData() != "off" and not self.pid_paused_check.isChecked():
            reply = QMessageBox.question(
                self,
                "Enable feedback output?",
                "Apply PID with an analog output enabled and not paused?",
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        self.pid_apply_btn.setEnabled(False)
        self.pid_status_label.setText("Applying native PID...")
        self.pyrpl_command_requested.emit(
            {
                "kind": "pid",
                "host": self.ip_box.text().strip(),
                "port": self.redpitaya_port,
                "module": self.pid_module_box.currentText(),
                "input_signal": str(self.pid_input_box.currentData()),
                "output_direct": str(self.pid_output_box.currentData()),
                "setpoint_v": float(self.pid_setpoint_box.value()),
                "p_gain": float(self.pid_p_box.value()),
                "i_hz": float(self.pid_i_box.value()),
                "min_voltage_v": float(self.pid_min_box.value()),
                "max_voltage_v": float(self.pid_max_box.value()),
                "paused": self.pid_paused_check.isChecked(),
            }
        )

    def _handle_pyrpl_command_finished(self, kind: str, ok: bool, message: str) -> None:
        if kind == "asg_start":
            self.asg_start_btn.setEnabled(True)
            self.laser_modulation_on = ok
            self.asg_status_label.setText(
                message
                if ok
                else f"OUT1 modulation failed: {message}"
            )
        elif kind == "asg_stop":
            self.laser_modulation_on = False
            self.asg_start_btn.setEnabled(True)
            self.asg_status_label.setText(message if ok else f"OUT1 stop failed: {message}")
        elif kind == "lockin":
            self.lockin_apply_btn.setEnabled(True)
            if ok:
                self.lockin_status_label.setText(
                    f"{self.lockin_module_box.currentText()}: "
                    f"{self.lockin_input_box.currentText()}, "
                    f"{self.lockin_frequency_box.value():.6g} Hz"
                )
            else:
                self.lockin_status_label.setText(f"Lock-in failed: {message}")
        elif kind == "pid":
            self.pid_apply_btn.setEnabled(True)
            self.pid_status_label.setText(message if ok else f"PID failed: {message}")
        self.status_bar.setText(message if ok else f"Native FPGA command failed: {message}")

    def clear_spectrum(self) -> None:
        self.spectrum_recording = False
        self.spectrum_clear_requested.emit()

    def perform_fft(self) -> None:
        if self.worker is None:
            QMessageBox.warning(
                self,
                "Acquisition not running",
                "Start live acquisition before performing an FFT.",
            )
            return
        self.fft_progress.setValue(0)
        self.peak_label.setText(
            f"Collecting {self._format_duration(self.spectrum_duration_s)} record..."
        )
        self.spectrum_recording = True
        self.spectrum_start_requested.emit()

    @staticmethod
    def _format_duration(seconds: float) -> str:
        seconds = int(seconds)
        if seconds >= 60:
            return f"{seconds // 60} min {seconds % 60:02d} s"
        return f"{seconds} s"

    def toggle_logging(self) -> None:
        if self.logging:
            self._stop_logging()
            return

        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Save CSV log",
            str(Path.cwd() / "diamondlev_log.csv"),
            "CSV files (*.csv)",
        )
        if not filename:
            return

        self.logging = True
        self.log_btn.setText("Stop CSV Log")
        self.log_label.setText("Logging")
        self.log_start_requested.emit(filename)

    def _stop_logging(self) -> None:
        self.logging = False
        self.log_btn.setText("Start CSV Log")
        self.log_label.setText("Not logging")
        self.log_stop_requested.emit()

    def _queue_log_row(
        self,
        packet: dict[str, Any],
        ch1_mean: float,
        ch1_rms: float,
        ch2_mean: float,
        ch2_rms: float,
    ) -> None:
        if not self.logging:
            return
        self.log_row_requested.emit(
            [
                "acquisition",
                packet["timestamp"],
                ch1_mean,
                ch1_rms,
                ch2_mean,
                ch2_rms,
                self.latest_ain,
                self._laser_power_mw(self.latest_ain),
                self.latest_fs,
                "ON" if self.laser_on else "OFF",
                "",
                "",
            ]
        )

    def _sync_indicators(
        self,
        ch1_rms: float | None = None,
        ch2_rms: float | None = None,
        scpi_state: str | None = None,
    ) -> None:
        connected = self.rp is not None and self.rp.is_connected
        self.connection_state_label.setText("Connected" if connected else "Disconnected")
        if scpi_state is not None:
            self.scpi_state_label.setText(scpi_state)
        elif connected:
            self.scpi_state_label.setText("Ready")
        laser_power_mw = self._laser_power_mw(self.latest_ain)
        self.monitor_pd_value.setText(
            "--- mW" if not np.isfinite(laser_power_mw)
            else f"{laser_power_mw:.4g} mW"
        )
        self.lp11x_rms_value.setText(self._format_detector_rms(ch1_rms))
        self.lp11y_rms_value.setText(self._format_detector_rms(ch2_rms))
        self.sample_rate_value.setText(self._format_sample_rate(self.latest_fs))

    @staticmethod
    def _format_monitor_pd(value: float) -> str:
        if not np.isfinite(value):
            return "---"
        if abs(value) < 1.0:
            return f"{value * 1000.0:.2f} mV"
        return f"{value:.4g} V"

    @staticmethod
    def _laser_power_mw(monitor_pd_voltage: float) -> float:
        if not np.isfinite(monitor_pd_voltage):
            return np.nan
        return float(monitor_pd_voltage * LASER_POWER_MW_PER_V)

    @staticmethod
    def _format_detector_rms(value: float | None) -> str:
        if value is None or not np.isfinite(value):
            return "---"
        return f"{value * 1000.0:.3f} mV"

    @staticmethod
    def _format_sample_rate(fs: float) -> str:
        if not np.isfinite(fs):
            return "---"
        return f"{fs / 1000.0:.2f} kHz"

    @staticmethod
    def _mean(x: np.ndarray) -> float:
        return float(np.mean(x)) if x.size else np.nan

    @staticmethod
    def _rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(x**2))) if x.size else np.nan

    def closeEvent(self, event: Any) -> None:
        self.watchdog_timer.stop()
        self.stop_lockin()
        self.stop_acquisition()
        self.stop_slow_monitor()
        if self.thread:
            self.thread.quit()
            self.thread.wait(1000)
        if self.slow_monitor_thread:
            self.slow_monitor_thread.quit()
            self.slow_monitor_thread.wait(1000)
        if self.lockin_thread:
            self.lockin_thread.quit()
            self.lockin_thread.wait(1000)
        if self.rp:
            self.rp.close()
        self.log_stop_requested.emit()
        if self.log_thread:
            self.log_thread.quit()
            self.log_thread.wait(1000)
        if self.spectrum_thread:
            self.spectrum_thread.quit()
            self.spectrum_thread.wait(1000)
        if self.live_spectrum_thread:
            self.live_spectrum_thread.quit()
            self.live_spectrum_thread.wait(1000)
        if self.laser_thread:
            self.laser_thread.quit()
            self.laser_thread.wait(1000)
        if self.pyrpl_control_thread:
            self.pyrpl_control_thread.quit()
            self.pyrpl_control_thread.wait(1000)
        if self.startup_thread:
            self.startup_thread.quit()
            self.startup_thread.wait(1000)
        event.accept()
