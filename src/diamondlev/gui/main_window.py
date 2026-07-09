from __future__ import annotations

import csv
import logging
import socket
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QObject, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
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

from diamondlev.analysis.fft import compute_fft, find_peak
from diamondlev.fpga import NativeFpgaBackend, NativeFpgaError
from diamondlev.fpga.registers import DEFAULT_MONITOR_PORT
from diamondlev.hardware.acquisition import AcquisitionSettings, AcquisitionWorker, SlowMonitorWorker
from diamondlev.hardware.redpitaya import DEFAULT_HOST, DEFAULT_SCPI_START_COMMAND, RedPitaya


SCPI_NOT_RUNNING_MESSAGE = (
    "Red Pitaya reachable but SCPI server is not running. "
    "Start redpitaya_scpi on the board."
)
NATIVE_SERVER_LOG_PATH = "/tmp/diamondlev_server.log"
NATIVE_SERVER_START_COMMAND = (
    "sh -lc '"
    "if pgrep -f \"diamondlev_server.*2222\" >/dev/null 2>&1; then exit 0; fi; "
    "if [ -x /root/redpitaya_server/diamondlev_server ]; then "
    "cd /root/redpitaya_server && nohup ./diamondlev_server 2222 >>/tmp/diamondlev_server.log 2>&1 & "
    "elif [ -x /root/diamondlev_server ]; then "
    "cd /root && nohup ./diamondlev_server 2222 >>/tmp/diamondlev_server.log 2>&1 & "
    "else exit 127; fi"
    "'"
)
LASER_ENABLE_PIN = "DIO1_P"
MAX_TIME_PLOT_SAMPLES = 20000
MAX_PHASE_POINTS = 5000
MAX_FFT_SAMPLES = 262_144
MAX_LIVE_FFT_SAMPLES = 32_768
LIVE_FFT_UPDATE_INTERVAL_S = 2.0
ACQUISITION_STALL_S = 5.0
MAX_TREND_POINTS = 20000
MAX_LIVE_ROLLING_POINTS = 50000
LASER_POWER_MW_PER_V = 2.50 / 0.460
PROJECT_DEFAULT_REDPITAYA_HOST = "169.254.101.38"
NATIVE_SSH_DEFAULT_USERNAME = "root"
NATIVE_SSH_DEFAULT_PASSWORD = "root"


logger = logging.getLogger("diamondlev")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


class RedPitayaStartupWorker(QObject):
    status = pyqtSignal(str)
    finished = pyqtSignal(bool, str, object)

    def __init__(
        self,
        host: str,
        username: str | None = None,
        password: str | None = None,
        key_filename: str | None = None,
        command: str = DEFAULT_SCPI_START_COMMAND,
        scpi_port: int = 5000,
        timeout_s: float = 8.0,
    ) -> None:
        super().__init__()
        self.host = host
        self.username = username
        self.password = password
        self.key_filename = key_filename
        self.command = command
        self.scpi_port = scpi_port
        self.timeout_s = timeout_s

    @pyqtSlot()
    def run(self) -> None:
        self.status.emit("Checking SCPI...")
        if RedPitaya.test_port(self.host, port=self.scpi_port, timeout=1.0):
            self.status.emit("SCPI connected")
            self._connect_scpi()
            return

        self.status.emit("SCPI not running")
        if not RedPitaya.test_port(self.host, port=22, timeout=2.0):
            self.status.emit("SSH unavailable")
            self.finished.emit(False, "SCPI not reachable; SSH also unavailable", None)
            return

        self.status.emit("Red Pitaya reachable, SCPI not running")
        self.status.emit("Starting SCPI server...")
        ok, message = RedPitaya.start_redpitaya_scpi(
            self.host,
            username=self.username,
            password=self.password,
            key_filename=self.key_filename,
            command=self.command,
            timeout=self.timeout_s,
        )
        if not ok:
            self.finished.emit(
                False,
                f"Failed to start SCPI as {self.username or 'default'}@{self.host}: {message}. "
                "For Native FPGA acquisition, select Backend = Native FPGA scope and press Start.",
                None,
            )
            return

        deadline = time.time() + self.timeout_s
        while time.time() < deadline:
            if RedPitaya.test_port(self.host, port=self.scpi_port, timeout=1.0):
                self.status.emit("SCPI running")
                self._connect_scpi()
                return
            time.sleep(0.25)

        self.finished.emit(False, "Failed to start SCPI", None)

    def _connect_scpi(self) -> None:
        try:
            rp = RedPitaya(self.host, port=self.scpi_port, timeout=3.0)
            rp.connect()
            ident = "Connected"
            try:
                ident = rp.identify()
            except Exception:
                logger.exception("SCPI identify failed")
            rp.configure_dio_output(LASER_ENABLE_PIN)
            rp.set_dio(LASER_ENABLE_PIN, False)
            logger.info("connect end host=%s ident=%s", self.host, ident)
            self.finished.emit(True, f"SCPI connected | {ident}", rp)
        except Exception as exc:
            logger.exception("SCPI connect/configure failed")
            self.finished.emit(False, f"Connection failed: {exc}", None)


class NativeServerStartupWorker(QObject):
    status = pyqtSignal(str)
    finished = pyqtSignal(bool, str)

    def __init__(
        self,
        host: str,
        username: str | None = None,
        password: str | None = None,
        key_filename: str | None = None,
        command: str = NATIVE_SERVER_START_COMMAND,
        port: int = DEFAULT_MONITOR_PORT,
        timeout_s: float = 8.0,
        initial_checks: int = 3,
        start_attempts: int = 4,
        poll_after_start_s: float = 12.0,
    ) -> None:
        super().__init__()
        self.host = host
        self.username = username
        self.password = password
        self.key_filename = key_filename
        self.command = command
        self.port = port
        self.timeout_s = timeout_s
        self.initial_checks = initial_checks
        self.start_attempts = start_attempts
        self.poll_after_start_s = max(poll_after_start_s, timeout_s * 1.5)

    @pyqtSlot()
    def run(self) -> None:
        try:
            ok, message = self._ensure_running()
            self.finished.emit(ok, message)
        except Exception as exc:
            logger.exception("native server startup worker failed")
            self.finished.emit(False, f"Native FPGA startup failed: {exc}")

    def _ensure_running(self) -> tuple[bool, str]:
        for check_index in range(self.initial_checks):
            self.status.emit(
                f"Checking native FPGA server ({check_index + 1}/{self.initial_checks})..."
            )
            if self._ping_server(timeout_s=1.2):
                return True, f"Native FPGA server ready on {self.host}:{self.port}"
            time.sleep(0.35)

        self.status.emit(f"Native FPGA server not ready; checking SSH as {self.username or 'default'}...")
        if not RedPitaya.test_port(self.host, port=22, timeout=2.0):
            return (
                False,
                f"Native FPGA server is not responding on port {self.port}, and SSH is unavailable.",
            )

        last_message = ""
        for attempt in range(self.start_attempts):
            self.status.emit(
                f"Starting native FPGA server over SSH as {self.username or 'default'} ({attempt + 1}/{self.start_attempts})..."
            )
            ok, message = RedPitaya.start_redpitaya_scpi(
                self.host,
                username=self.username,
                password=self.password,
                key_filename=self.key_filename,
                command=self.command,
                timeout=self.timeout_s,
            )
            last_message = message
            if not ok:
                logger.warning(
                    "native server SSH start command failed attempt=%s/%s: %s",
                    attempt + 1,
                    self.start_attempts,
                    message,
                )
                time.sleep(0.75)
                continue

            deadline = time.monotonic() + self.poll_after_start_s
            poll_count = 0
            while time.monotonic() < deadline:
                poll_count += 1
                self.status.emit(
                    f"Waiting for native FPGA PING "
                    f"(start {attempt + 1}/{self.start_attempts}, check {poll_count})..."
                )
                if self._ping_server(timeout_s=1.2):
                    return (
                        True,
                        f"Native FPGA server ready after {attempt + 1} SSH start command(s)",
                    )
                time.sleep(0.75)

        if self._ping_server(timeout_s=1.5):
            return True, f"Native FPGA server ready on {self.host}:{self.port}"

        return (
            False,
            "Native FPGA server did not become ready after repeated SSH start attempts. "
            f"Last SSH result: {last_message or 'no response'}. "
            f"Check {NATIVE_SERVER_LOG_PATH} on the Red Pitaya.",
        )

    def _ping_server(self, timeout_s: float = 1.0) -> bool:
        try:
            with socket.create_connection((self.host, self.port), timeout=timeout_s) as sock:
                sock.settimeout(timeout_s)
                sock.sendall(b"PING\n")
                response = sock.recv(64)
            return response.strip() == b"PONG"
        except OSError:
            return False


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
                    "time",
                    "in1_mean_V",
                    "in1_rms_V",
                    "in2_mean_V",
                    "in2_rms_V",
                    "monitor_pd_voltage_V",
                    "sample_rate_Hz",
                    "laser_state",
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
        self.ch1_chunks: deque[np.ndarray] = deque()
        self.ch2_chunks: deque[np.ndarray] = deque()
        self.avg_amps_ch1: deque[np.ndarray] = deque(maxlen=4)
        self.avg_amps_ch2: deque[np.ndarray] = deque(maxlen=4)
        self.collected_samples = 0
        self.collection_complete = False
        self.record_stride = 1
        self.armed = False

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
            self.avg_amps_ch1 = deque(self.avg_amps_ch1, maxlen=self.average_count)
            self.avg_amps_ch2 = deque(self.avg_amps_ch2, maxlen=self.average_count)
            if self.duration_s != previous_duration:
                self._reset_collection()
                self._emit_clear()
            elif self.collection_complete:
                self._emit_completed_fft()
            logger.info(
                "spectrum settings duration=%s averaging=%s avg_count=%s window=%s span=%s-%s",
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
                "messages": [f"Collecting {self._format_seconds(self.duration_s)} record"],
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
            if not self.armed:
                return
            if self.collection_complete:
                return

            data = dict(packet)
            ch1 = np.asarray(data.get("ch1", np.array([], dtype=float)), dtype=float)
            ch2 = np.asarray(data.get("ch2", np.array([], dtype=float)), dtype=float)
            fs = float(data.get("fs", np.nan))
            if not np.isfinite(fs) or fs <= 0:
                return

            self.latest_fs = fs
            stride = self._record_stride(fs)
            if self.collected_samples > 0 and stride != self.record_stride:
                self._reset_collection()
            self.record_stride = stride

            if ch1.size:
                self.ch1_chunks.append(ch1[::stride].copy())
            if ch2.size:
                self.ch2_chunks.append(ch2[::stride].copy())
            self.collected_samples += max(ch1.size, ch2.size)
            if self._elapsed_s(fs) < self.duration_s:
                self._emit_progress_only()
                return

            self.collection_complete = True
            self.armed = False
            result = self._compute_result_from_collection(fs)
            logger.debug("fft time %.3f ms", (time.perf_counter() - t0) * 1000.0)
            self.result_ready.emit(result)
        except Exception as exc:
            self.error.emit(f"Spectrum worker error: {exc}")
            logger.exception("spectrum worker failed")

    def _emit_completed_fft(self) -> None:
        if not np.isfinite(self.latest_fs) or self.latest_fs <= 0:
            return
        self.result_ready.emit(self._compute_result_from_collection(self.latest_fs))

    def _compute_result_from_collection(self, fs: float) -> dict[str, Any]:
        ch1_source = self._array_from_chunks(self.ch1_chunks)
        ch2_source = self._array_from_chunks(self.ch2_chunks)
        fft_fs = fs / max(1, self.record_stride)
        result = self._compute_result(ch1_source, ch2_source, fft_fs)
        result["progress"] = 100
        result["elapsed_s"] = self.duration_s
        result["complete"] = True
        if self.record_stride > 1:
            messages = list(result.get("messages", []))
            messages.append(f"FFT record decimated x{self.record_stride}")
            result["messages"] = messages
        return result

    def _compute_result(self, ch1: np.ndarray, ch2: np.ndarray, fs: float) -> dict[str, Any]:
        messages: list[str] = []
        result: dict[str, Any] = {
            "clear": False,
            "f1": np.array([], dtype=float),
            "y1": np.array([], dtype=float),
            "f2": np.array([], dtype=float),
            "y2": np.array([], dtype=float),
            "progress": self._progress(),
            "elapsed_s": self._elapsed_s(fs),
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
                messages.append(f"In1 peak {peak[0]:.2f} Hz")
        if ch2.size > 8:
            f, amp = compute_fft(ch2, fs, window=self.window)
            if self.averaging:
                amp = self._average("In2", amp)
            f_plot, y_plot = self._plot_arrays(f, amp)
            result["f2"] = f_plot
            result["y2"] = y_plot
            peak = find_peak(f, amp, self.fmin, self.fmax)
            if peak:
                messages.append(f"In2 peak {peak[0]:.2f} Hz")
        n = max(ch1.size, ch2.size, 1)
        messages.append(f"FFT length {self._format_seconds(self.duration_s)}")
        messages.append(f"df ~= {fs / n:.3f} Hz")
        result["messages"] = messages
        return result

    def _plot_arrays(self, f: np.ndarray, amp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mask = (f >= self.fmin) & (f <= self.fmax)
        f_plot = f[mask]
        y_plot = 20 * np.log10(amp[mask] + 1e-18) if self.log_amplitude else amp[mask]
        if f_plot.size > 4096:
            step = int(np.ceil(f_plot.size / 4096))
            f_plot = f_plot[::step]
            y_plot = y_plot[::step]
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

    def _record_stride(self, fs: float) -> int:
        expected_samples = max(1, int(np.ceil(self.duration_s * fs)))
        return max(1, int(np.ceil(expected_samples / MAX_FFT_SAMPLES)))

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
                "messages": [f"Collecting {self._format_seconds(self.duration_s)} record"],
            }
        )

    @staticmethod
    def _format_seconds(seconds: int) -> str:
        if seconds >= 60:
            return f"{seconds // 60} min {seconds % 60:02d} s"
        return f"{seconds} s"


class LiveSpectrumWorker(QObject):
    result_ready = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.fmin = 1.0
        self.fmax = 200.0
        self.window = "hann"
        self.last_update_s = 0.0

    @pyqtSlot(object)
    def process_frame(self, packet: object) -> None:
        now = time.monotonic()
        if now - self.last_update_s < LIVE_FFT_UPDATE_INTERVAL_S:
            return
        self.last_update_s = now

        t0 = time.perf_counter()
        try:
            data = dict(packet)
            fs = float(data.get("fs", np.nan))
            if not np.isfinite(fs) or fs <= 0:
                return
            ch1 = self._limited_channel(data.get("ch1", np.array([], dtype=float)))
            ch2 = self._limited_channel(data.get("ch2", np.array([], dtype=float)))
            result = {
                "f1": np.array([], dtype=float),
                "y1": np.array([], dtype=float),
                "f2": np.array([], dtype=float),
                "y2": np.array([], dtype=float),
            }
            if ch1.size > 8:
                f, amp = compute_fft(ch1, fs, window=self.window)
                result["f1"], result["y1"] = self._plot_arrays(f, amp)
            if ch2.size > 8:
                f, amp = compute_fft(ch2, fs, window=self.window)
                result["f2"], result["y2"] = self._plot_arrays(f, amp)
            logger.debug(
                "live fft time %.3f ms", (time.perf_counter() - t0) * 1000.0
            )
            self.result_ready.emit(result)
        except Exception as exc:
            self.error.emit(f"Live spectrum error: {exc}")
            logger.exception("live spectrum worker failed")

    @staticmethod
    def _limited_channel(values: object) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        if arr.size > MAX_LIVE_FFT_SAMPLES:
            return arr[-MAX_LIVE_FFT_SAMPLES:]
        return arr

    def _plot_arrays(self, f: np.ndarray, amp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mask = (f >= self.fmin) & (f <= self.fmax)
        f_plot = f[mask]
        y_plot = 20 * np.log10(amp[mask] + 1e-18)
        if f_plot.size > 2048:
            step = int(np.ceil(f_plot.size / 2048))
            f_plot = f_plot[::step]
            y_plot = y_plot[::step]
        return f_plot, y_plot


class LaserCommandWorker(QObject):
    finished = pyqtSignal(bool, bool, str, bool)

    @pyqtSlot(object, bool, bool)
    def set_laser(self, rp_obj: object, state: bool, close_after: bool = False) -> None:
        try:
            if not isinstance(rp_obj, RedPitaya) or not rp_obj.is_connected:
                self.finished.emit(False, state, "No connected Red Pitaya", close_after)
                return
            rp_obj.configure_dio_output(LASER_ENABLE_PIN)
            rp_obj.set_dio(LASER_ENABLE_PIN, state)
            if close_after:
                rp_obj.close()
            logger.info("laser command state=%s close_after=%s", state, close_after)
            self.finished.emit(True, state, "OK", close_after)
        except Exception as exc:
            logger.exception("laser command failed")
            self.finished.emit(False, state, str(exc), close_after)


class FpgaControlWorker(QObject):
    finished = pyqtSignal(str, bool, str)

    @pyqtSlot(object)
    def execute(self, payload: object) -> None:
        data = dict(payload)
        kind = str(data.get("kind", "fpga"))
        backend: NativeFpgaBackend | None = None
        try:
            backend = NativeFpgaBackend(host=str(data["host"]))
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
        self.setWindowTitle("DiamondLev")
        self.resize(1400, 900)

        self.rp: RedPitaya | None = None
        self.worker: AcquisitionWorker | None = None
        self.thread: QThread | None = None
        self.fast_backend: NativeFpgaBackend | None = None
        self.native_server_ready = False
        self.startup_worker: RedPitayaStartupWorker | None = None
        self.startup_thread: QThread | None = None
        self.native_startup_worker: NativeServerStartupWorker | None = None
        self.native_startup_thread: QThread | None = None
        self._native_start_requested_acquisition = False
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
        self.scope_debug_running = True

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
        self.default_redpitaya_host = PROJECT_DEFAULT_REDPITAYA_HOST
        self.redpitaya_port = 5000
        self.scpi_start_command = DEFAULT_SCPI_START_COMMAND
        self.native_server_start_command = NATIVE_SERVER_START_COMMAND
        self.ssh_username: str | None = None
        self.ssh_password: str | None = None
        self.ssh_key_filename: str | None = None
        self.ssh_timeout_s = 8.0
        self._load_redpitaya_startup_config()
        self._setup_background_workers()

        self.t0 = time.time()
        self.trend_window_s = 1.0
        self.acquisition_update_count = 0
        self.trend_time: deque[float] = deque(maxlen=MAX_TREND_POINTS)
        self.lp11x_mean_values: deque[float] = deque(maxlen=MAX_TREND_POINTS)
        self.lp11x_rms_values: deque[float] = deque(maxlen=MAX_TREND_POINTS)
        self.lp11y_mean_values: deque[float] = deque(maxlen=MAX_TREND_POINTS)
        self.lp11y_rms_values: deque[float] = deque(maxlen=MAX_TREND_POINTS)
        self.monitor_pd_values: deque[float] = deque(maxlen=MAX_TREND_POINTS)
        self.laser_power_values: deque[float] = deque(maxlen=MAX_TREND_POINTS)
        self.live_wave_time: deque[float] = deque(maxlen=MAX_LIVE_ROLLING_POINTS)
        self.live_wave_in1: deque[float] = deque(maxlen=MAX_LIVE_ROLLING_POINTS)
        self.live_wave_in2: deque[float] = deque(maxlen=MAX_LIVE_ROLLING_POINTS)

        self._build_ui()
        self._apply_style()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self._sync_view_run_buttons()
        self.update_spectrum_settings()
        self._sync_indicators()
        self.update_laser_button_state()
        self.watchdog_timer = QTimer(self)
        self.watchdog_timer.setInterval(1000)
        self.watchdog_timer.timeout.connect(self._check_acquisition_watchdog)
        self.watchdog_timer.start()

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
        self._build_laser_monitor_tab()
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
                "Laser Monitor",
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
        self.system_label = QLabel("System idle\nv0.1")
        self.system_label.setObjectName("systemLabel")
        layout.addWidget(self.system_label)
        self.nav_buttons[0].setChecked(True)
        return side

    def _select_tab(self, index: int) -> None:
        self.tabs.setCurrentIndex(index)
        for button_index, button in enumerate(self.nav_buttons):
            button.setChecked(button_index == index)
        if self._active_tab_name() == "Scope":
            self.scope_debug_running = True
            self._sync_view_run_buttons()
        self._update_active_tab_plot()

    def _active_tab_name(self) -> str:
        return self.tabs.tabText(self.tabs.currentIndex())

    def _update_active_tab_plot(self) -> None:
        active_tab = self._active_tab_name()
        if active_tab == "Live" and self.live_view_running:
            self._update_trend_plots()
        elif active_tab == "Laser Monitor" and self.laser_monitor_running:
            self._update_laser_monitor_plot()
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
            pen=pg.mkPen("#2bd46f", width=1.8), name="Monitor PD"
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
        self.scpi_state_label = self._value_row(layout, "SCPI", "Unknown")
        self.native_state_label = self._value_row(layout, "Native FPGA", "Unknown")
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
            laser_values_layout, 0, "Monitor PD", "---"
        )
        layout.addWidget(laser_values)
        return box

    def _build_acquisition_panel(self) -> QGroupBox:
        box = QGroupBox("Acquisition")
        layout = QGridLayout(box)

        self.dec_box = QComboBox()
        for decimation in (1, 8, 64, 1024, 8192, 65536):
            self.dec_box.addItem(str(decimation), decimation)
        self.dec_box.setCurrentText("64")
        self.dec_box.setMinimumWidth(120)
        self.dec_box.currentIndexChanged.connect(self.set_acquisition_decimation)
        self.backend_box = QComboBox()
        self.backend_box.addItem("SCPI", "scpi")
        self.backend_box.addItem("Native FPGA scope", "native_fpga")
        self.backend_box.setCurrentIndex(1)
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
        self.ain_check = QCheckBox("AIN0 (Monitor PD plot)")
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

        layout.addWidget(QLabel("Backend"), 0, 0)
        layout.addWidget(self.backend_box, 0, 1)
        layout.addWidget(QLabel("Decimation"), 1, 0)
        layout.addWidget(self.dec_box, 1, 1)
        layout.addWidget(QLabel("Update"), 2, 0)
        layout.addWidget(self.update_box, 2, 1)
        layout.addWidget(QLabel("AIN poll"), 3, 0)
        layout.addWidget(self.slow_poll_box, 3, 1)
        layout.addWidget(QLabel("Channels"), 4, 0, 1, 2)
        layout.addWidget(self.ch1_check, 5, 0, 1, 2)
        layout.addWidget(self.ch2_check, 6, 0, 1, 2)
        layout.addWidget(self.ain_check, 7, 0, 1, 2)
        layout.addWidget(self.start_btn, 8, 0)
        layout.addWidget(self.stop_btn, 8, 1)

        values = QFrame()
        values.setObjectName("valuePanel")
        values_layout = QGridLayout(values)
        values_layout.setContentsMargins(10, 10, 10, 10)
        values_layout.setHorizontalSpacing(8)
        values_layout.setVerticalSpacing(8)
        values_layout.setColumnStretch(0, 1)
        values_layout.setColumnMinimumWidth(1, 96)
        self.lp11x_rms_value = self._grid_value_row(values_layout, 0, "In1 RMS", "---")
        self.lp11y_rms_value = self._grid_value_row(values_layout, 1, "In2 RMS", "---")
        self.sample_rate_value = self._grid_value_row(values_layout, 2, "Sample rate", "---")
        layout.addWidget(values, 9, 0, 1, 2)
        return box

    def _build_spectrum_controls(self) -> QGroupBox:
        box = QGroupBox("Spectrum")
        layout = QGridLayout(box)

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

        layout.addWidget(QLabel("Length"), 0, 0)
        layout.addWidget(self.fft_duration_box, 0, 1)
        layout.addWidget(QLabel("Window"), 1, 0)
        layout.addWidget(self.fft_window_box, 1, 1)
        layout.addWidget(self.fft_average_check, 2, 0)
        layout.addWidget(self.fft_average_count_box, 2, 1)
        layout.addWidget(QLabel("Min freq"), 3, 0)
        layout.addWidget(self.fft_min_box, 3, 1)
        layout.addWidget(QLabel("Max freq"), 4, 0)
        layout.addWidget(self.fft_max_box, 4, 1)
        layout.addWidget(self.live_fft_check, 5, 0, 1, 2)
        layout.addWidget(self.fft_perform_btn, 6, 0)
        layout.addWidget(self.fft_clear_btn, 6, 1)
        layout.addWidget(self.fft_progress, 7, 0, 1, 2)
        layout.addWidget(self.fft_elapsed_label, 8, 0, 1, 2)
        return box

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
            self._wrap_panel("Laser Monitor", self.laser_monitor_plot), stretch=1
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
        layout.setSpacing(14)
        controls = self._view_controls(
            "Scope",
            self.start_scope_debug_view,
            self.stop_scope_debug_view,
        )
        controls_layout = controls.layout()
        self.scope_in1_check = QCheckBox("In1")
        self.scope_in1_check.setChecked(True)
        self.scope_in2_check = QCheckBox("In2")
        self.scope_in2_check.setChecked(True)
        self.scope_in1_check.stateChanged.connect(lambda _state: self._update_scope_debug_plot())
        self.scope_in2_check.stateChanged.connect(lambda _state: self._update_scope_debug_plot())
        controls_layout.addWidget(self.scope_in1_check)
        controls_layout.addWidget(self.scope_in2_check)
        self.scope_ac_display_check = QCheckBox("AC display")
        self.scope_ac_display_check.setChecked(True)
        self.scope_ac_display_check.stateChanged.connect(lambda _state: self._update_scope_debug_plot())
        controls_layout.addWidget(self.scope_ac_display_check)
        layout.addWidget(controls)

        pyrpl_controls = QFrame()
        pyrpl_controls.setObjectName("plotPanel")
        pyrpl_layout = QHBoxLayout(pyrpl_controls)
        pyrpl_layout.setContentsMargins(14, 10, 14, 10)
        pyrpl_layout.addWidget(QLabel("Trigger"))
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
        pyrpl_layout.addWidget(self.scope_trigger_box)
        pyrpl_layout.addWidget(QLabel("Level"))
        self.scope_trigger_level_box = QDoubleSpinBox()
        self.scope_trigger_level_box.setRange(-1000.0, 1000.0)
        self.scope_trigger_level_box.setValue(0.0)
        self.scope_trigger_level_box.setSuffix(" mV")
        self.scope_trigger_level_box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.scope_trigger_level_box.valueChanged.connect(
            lambda _value: self.update_pyrpl_scope_settings()
        )
        pyrpl_layout.addWidget(self.scope_trigger_level_box)
        self.scope_average_check = QCheckBox("Average decimated samples")
        self.scope_average_check.stateChanged.connect(
            lambda _state: self.update_pyrpl_scope_settings()
        )
        pyrpl_layout.addWidget(self.scope_average_check)
        pyrpl_layout.addWidget(QLabel("Timebase uses acquisition decimation"))
        pyrpl_layout.addStretch()
        layout.addWidget(pyrpl_controls)
        self.scope_plot = pg.PlotWidget()
        self.scope_plot.setLabel("bottom", "Sample")
        self.scope_plot.setLabel("left", "Detector signal", units="mV")
        self.scope_plot.addLegend()
        self.scope_plot.showGrid(x=True, y=True, alpha=0.25)
        self.scope_plot.setXRange(0, 1, padding=0)
        self.scope_plot.setYRange(-1, 1, padding=0)
        self.ch1_curve = self.scope_plot.plot(
            pen=pg.mkPen("#2388ff", width=1.4), name="In1"
        )
        self.ch2_curve = self.scope_plot.plot(
            pen=pg.mkPen("#ff8a16", width=1.4), name="In2"
        )
        layout.addWidget(self._wrap_panel("Fast Scope Raw Waveforms", self.scope_plot), stretch=3)
        self.scope_raw_status_label = QLabel("Raw waveform: waiting for acquisition frame")
        self.scope_raw_status_label.setObjectName("mutedLabel")
        layout.addWidget(self.scope_raw_status_label)

        self.scope_trend_plot = pg.PlotWidget()
        self.scope_trend_plot.setLabel("bottom", "Time", units="s")
        self.scope_trend_plot.setLabel("left", "Detector RMS", units="mV")
        self.scope_trend_plot.addLegend()
        self.scope_trend_plot.showGrid(x=True, y=True, alpha=0.25)
        self.scope_trend_plot.setXRange(0, self.trend_window_s, padding=0)
        self.scope_trend_plot.setYRange(-1, 1, padding=0)
        self.scope_in1_trend_curve = self.scope_trend_plot.plot(
            pen=pg.mkPen("#2388ff", width=1.6), name="In1 RMS (mV)"
        )
        self.scope_in2_trend_curve = self.scope_trend_plot.plot(
            pen=pg.mkPen("#ff8a16", width=1.6), name="In2 RMS (mV)"
        )
        self.scope_trend_panel = self._wrap_panel("Detector RMS Trends", self.scope_trend_plot)
        layout.addWidget(self.scope_trend_panel, stretch=1)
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
        layout.addWidget(self._build_spectrum_controls())
        self.log_fft_check = QCheckBox("Log amplitude")
        self.log_fft_check.setChecked(True)
        self.log_fft_check.stateChanged.connect(self.update_spectrum_settings)
        layout.addWidget(self.log_fft_check)

        self.fft_plot = pg.PlotWidget()
        self.fft_plot.setLabel("bottom", "Frequency", units="Hz")
        self.fft_plot.setLabel("left", "Amplitude", units="dB")
        self.fft_plot.addLegend()
        self.fft_plot.showGrid(x=True, y=True, alpha=0.25)
        self.fft_plot.setXRange(1, 200, padding=0)
        self.fft_plot.setYRange(-140, -40, padding=0)
        self.fft1_curve = self.fft_plot.plot(
            pen=pg.mkPen("#2388ff", width=1.8), name="In1"
        )
        self.fft2_curve = self.fft_plot.plot(
            pen=pg.mkPen("#ff8a16", width=1.8), name="In2"
        )
        layout.addWidget(self._wrap_panel("Spectrum (FFT)", self.fft_plot), stretch=1)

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
        layout.addWidget(box)

        layout.addWidget(self._settings_group("DiamondLev Safety Defaults", [
            "OUT1 amplitude is limited to 1.0 V in the GUI and backend.",
            "OUT1 starts disabled; stop sets output_direct=off and amplitude=0.",
            "Lock-In can use the same frequency by pressing Sync From Modulation.",
        ]))
        layout.addStretch()
        self.tabs.addTab(tab, "Laser Modulation")

    def _build_lockin_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(self._build_lockin_panel())
        layout.addStretch()
        self.tabs.addTab(tab, "Lock-In")

    def _build_lockin_panel(self) -> QGroupBox:
        box = QGroupBox("Native FPGA Lock-In")
        layout = QGridLayout(box)

        self.lockin_module_box = QComboBox()
        self.lockin_module_box.addItems(["iq0", "iq1", "iq2"])
        self.lockin_input_box = QComboBox()
        self.lockin_input_box.addItem("In1", "in1")
        self.lockin_input_box.addItem("In2", "in2")

        self.lockin_frequency_box = QDoubleSpinBox()
        self.lockin_frequency_box.setRange(0.1, 62.5e6)
        self.lockin_frequency_box.setValue(1000.0)
        self.lockin_frequency_box.setSuffix(" Hz")
        self.lockin_frequency_box.setDecimals(1)
        self.lockin_frequency_box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)

        self.lockin_bandwidth_box = QDoubleSpinBox()
        self.lockin_bandwidth_box.setRange(0.0, 10e6)
        self.lockin_bandwidth_box.setValue(100.0)
        self.lockin_bandwidth_box.setSuffix(" Hz")
        self.lockin_bandwidth_box.setDecimals(1)
        self.lockin_bandwidth_box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)

        self.lockin_phase_box = QDoubleSpinBox()
        self.lockin_phase_box.setRange(-180.0, 180.0)
        self.lockin_phase_box.setValue(0.0)
        self.lockin_phase_box.setSuffix(" deg")
        self.lockin_phase_box.setDecimals(2)
        self.lockin_phase_box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)

        self.lockin_gain_box = QDoubleSpinBox()
        self.lockin_gain_box.setRange(-1e6, 1e6)
        self.lockin_gain_box.setValue(1.0)
        self.lockin_gain_box.setDecimals(3)
        self.lockin_gain_box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)

        self.lockin_output_box = QComboBox()
        for label, value in (
            ("Off", "off"),
            ("OUT2", "out2"),
            ("OUT1", "out1"),
            ("Both", "both"),
        ):
            self.lockin_output_box.addItem(label, value)
        self.lockin_signal_box = QComboBox()
        for label, value in (
            ("Quadrature", "quadrature"),
            ("Output direct", "output_direct"),
            ("PFD", "pfd"),
            ("Off", "off"),
        ):
            self.lockin_signal_box.addItem(label, value)

        self.lockin_apply_btn = QPushButton("Apply Lock-In")
        self.lockin_apply_btn.setObjectName("startButton")
        self.lockin_apply_btn.clicked.connect(self.apply_lockin_settings)
        self.lockin_sync_btn = QPushButton("Sync From Modulation")
        self.lockin_sync_btn.clicked.connect(self.sync_lockin_from_modulation)
        self.lockin_status_label = QLabel("Native IQ backend planned")
        self.lockin_status_label.setObjectName("mutedLabel")

        layout.addWidget(QLabel("Module"), 0, 0)
        layout.addWidget(self.lockin_module_box, 0, 1)
        layout.addWidget(QLabel("Input"), 1, 0)
        layout.addWidget(self.lockin_input_box, 1, 1)
        layout.addWidget(QLabel("Frequency"), 2, 0)
        layout.addWidget(self.lockin_frequency_box, 2, 1)
        layout.addWidget(QLabel("Bandwidth"), 3, 0)
        layout.addWidget(self.lockin_bandwidth_box, 3, 1)
        layout.addWidget(QLabel("Phase"), 4, 0)
        layout.addWidget(self.lockin_phase_box, 4, 1)
        layout.addWidget(QLabel("Gain"), 5, 0)
        layout.addWidget(self.lockin_gain_box, 5, 1)
        layout.addWidget(QLabel("Output signal"), 6, 0)
        layout.addWidget(self.lockin_signal_box, 6, 1)
        layout.addWidget(QLabel("Output route"), 7, 0)
        layout.addWidget(self.lockin_output_box, 7, 1)
        layout.addWidget(self.lockin_sync_btn, 8, 0, 1, 2)
        layout.addWidget(self.lockin_apply_btn, 9, 0, 1, 2)
        layout.addWidget(self.lockin_status_label, 10, 0, 1, 2)
        return box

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
            "Default Red Pitaya endpoint: 169.254.101.38",
            "Connect performs a port-5000 health check before opening the SCPI client.",
            "Acquisition uses ACQ:RST, ACQ:DEC, ACQ:START, and ACQ:TRIG NOW.",
        ]))
        layout.addWidget(self._settings_group("Native FPGA Modules", [
            "Native DiamondLev board-server protocol is used for fast scope; ASG, IQ, and PID are planned in diamondlev.fpga.",
            "GUI starts diamondlev_server over SSH when TCP port 2222 is not ready.",
            "Laser modulation is routed to OUT1 with a +/-1 V software limit.",
            "Lock-In input defaults to In1/In2 detector channels and can sync frequency from modulation.",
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
            "Raw waveforms are not logged in v0.1.",
            "Columns: time, In1 mean/RMS, In2 mean/RMS, monitor PD, sample rate, laser state.",
        ]))
        layout.addWidget(self._settings_group("About", [
            "DiamondLev v0.1 alpha",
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

    def connect_rp(self) -> None:
        host = self.ip_box.text().strip()
        if not host:
            QMessageBox.warning(self, "Missing Red Pitaya IP", "Enter the Red Pitaya IP address.")
            return

        # Native FPGA does not require the Red Pitaya SCPI server. The web UI being
        # reachable proves the board IP is correct, but SCPI/native/SSH are separate
        # services. When Native FPGA is selected, Connect should bring up the
        # DiamondLev native server instead of blocking on SCPI.
        if str(self.backend_box.currentData()) == "native_fpga":
            self.connect_btn.setEnabled(False)
            self._ensure_native_server_async(start_acquisition_after_ready=False)
            return

        if self.startup_thread is not None:
            return
        self.connect_btn.setEnabled(False)
        self.status_bar.setText("Checking Red Pitaya SCPI...")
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
        if message == "SCPI connected":
            self._sync_indicators(scpi_state="Running")
        elif message == "SCPI not running":
            self._sync_indicators(scpi_state="Not running")
        elif message == "Red Pitaya reachable, SCPI not running":
            self._sync_indicators(scpi_state="Starting")
        elif message == "SSH unavailable":
            self._sync_indicators(scpi_state="SSH unavailable")
        elif message == "SCPI running":
            self._sync_indicators(scpi_state="Running")

    def _finish_redpitaya_startup(self, ok: bool, message: str, rp_obj: object) -> None:
        self.connect_btn.setEnabled(True)
        if not ok:
            self.status_bar.setText(f"{message} | Laser OFF")
            self.system_label.setText("Connection fault\nv0.1")
            self._sync_indicators(scpi_state="Not running")
            return

        self.rp = rp_obj if isinstance(rp_obj, RedPitaya) else None
        self.laser_on = False
        self.status_bar.setText(f"{message} | Laser OFF")
        self.system_label.setText("System OK\nv0.1")
        self._sync_indicators(scpi_state="Running")
        self.update_laser_button_state()
        self.start_slow_monitor()

    def _clear_startup_thread(self) -> None:
        self.startup_worker = None
        self.startup_thread = None

    def _native_ssh_username(self) -> str:
        """Return the SSH username used only for the native Red Pitaya server."""
        configured = (self.ssh_username or "").strip()
        if configured == NATIVE_SSH_DEFAULT_USERNAME:
            return configured
        return NATIVE_SSH_DEFAULT_USERNAME

    def _native_ssh_password(self) -> str | None:
        """Return the SSH password used only for the native Red Pitaya server."""
        configured = (self.ssh_username or "").strip()
        if configured == NATIVE_SSH_DEFAULT_USERNAME:
            return self.ssh_password or NATIVE_SSH_DEFAULT_PASSWORD
        return NATIVE_SSH_DEFAULT_PASSWORD

    def _ensure_native_server_async(self, start_acquisition_after_ready: bool) -> None:
        if self.native_startup_thread is not None:
            self.status_bar.setText("Native FPGA startup already in progress")
            return

        host = self.ip_box.text().strip()
        self._native_start_requested_acquisition = start_acquisition_after_ready
        self.start_btn.setEnabled(False)
        self.connect_btn.setEnabled(False)
        self.native_server_ready = False
        self._sync_indicators(native_state="Checking")
        # Red Pitaya native board access is normally root over SSH.  Do not reuse a
        # workstation username from the SCPI/startup config here; that is what caused
        # errors like "mj@169.254.101.38: Permission denied".
        native_username = self._native_ssh_username()
        native_password = self._native_ssh_password()
        native_key_filename = self.ssh_key_filename if native_username == self.ssh_username else None

        self.native_startup_worker = NativeServerStartupWorker(
            host,
            username=native_username,
            password=native_password,
            key_filename=native_key_filename,
            command=self.native_server_start_command,
            port=DEFAULT_MONITOR_PORT,
            timeout_s=self.ssh_timeout_s,
        )
        self.native_startup_thread = QThread(self)
        self.native_startup_worker.moveToThread(self.native_startup_thread)
        self.native_startup_thread.started.connect(self.native_startup_worker.run)
        self.native_startup_worker.status.connect(self._handle_native_startup_status)
        self.native_startup_worker.finished.connect(self._finish_native_startup)
        self.native_startup_worker.finished.connect(self.native_startup_thread.quit)
        self.native_startup_worker.finished.connect(self.native_startup_worker.deleteLater)
        self.native_startup_thread.finished.connect(self.native_startup_thread.deleteLater)
        self.native_startup_thread.finished.connect(self._clear_native_startup_thread)
        self.native_startup_thread.start()

    def _handle_native_startup_status(self, message: str) -> None:
        self.status_bar.setText(f"{message} | Laser {'ON' if self.laser_on else 'OFF'}")
        if "Starting" in message or "Waiting" in message:
            self._sync_indicators(native_state="Starting")
        elif "Checking" in message:
            self._sync_indicators(native_state="Checking")

    def _finish_native_startup(self, ok: bool, message: str) -> None:
        self.start_btn.setEnabled(True)
        self.connect_btn.setEnabled(True)
        if not ok:
            self.native_server_ready = False
            self.status_bar.setText(message)
            self.system_label.setText("Native fault\nv0.1")
            self._sync_indicators(native_state="Error")
            self._native_start_requested_acquisition = False
            return

        self.native_server_ready = True
        self.status_bar.setText(message)
        self.system_label.setText("Native ready\nv0.1")
        self._sync_indicators(scpi_state="Not used" if self.rp is None else None, native_state="Ready")
        should_start = self._native_start_requested_acquisition
        self._native_start_requested_acquisition = False
        if should_start:
            self._start_acquisition_core(native_ready_message=message)

    def _clear_native_startup_thread(self) -> None:
        self.native_startup_worker = None
        self.native_startup_thread = None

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
        self.native_server_start_command = str(
            redpitaya.get("native_server_start_command", self.native_server_start_command)
        )
        self.ssh_username = ssh.get("username") or None
        self.ssh_password = ssh.get("password") or None
        self.ssh_key_filename = ssh.get("key_filename") or None
        self.ssh_timeout_s = float(ssh.get("timeout_s", self.ssh_timeout_s))

    def disconnect_rp(self) -> None:
        self.stop_acquisition()
        self.stop_slow_monitor()
        self._native_start_requested_acquisition = False
        self.native_server_ready = False
        if self.native_startup_thread is not None:
            self.native_startup_thread.quit()
        if self.rp:
            self.status_bar.setText("Disconnecting | Laser OFF")
            self.laser_on = False
            self.update_laser_button_state()
            self.laser_command_requested.emit(self.rp, False, True)
        else:
            self.status_bar.setText("Disconnected | Laser OFF")
            self.system_label.setText("System idle\nv0.1")
            self._sync_indicators(scpi_state="Unknown")
            self.update_laser_button_state()

    def start_acquisition(self) -> None:
        if self.thread is not None:
            self.status_bar.setText("Live acquisition already running")
            return

        backend_name = str(self.backend_box.currentData())
        if backend_name == "native_fpga":
            self._ensure_native_server_async(start_acquisition_after_ready=True)
            return

        if self.rp is None or not self.rp.is_connected:
            QMessageBox.warning(self, "No Red Pitaya SCPI", "Connect to Red Pitaya SCPI first, or select Native FPGA backend.")
            return

        self._start_acquisition_core()

    def _start_acquisition_core(self, native_ready_message: str = "") -> None:
        if self.thread is not None:
            self.status_bar.setText("Live acquisition already running")
            return

        backend_name = str(self.backend_box.currentData())
        if backend_name != "native_fpga" and (self.rp is None or not self.rp.is_connected):
            QMessageBox.warning(self, "No Red Pitaya SCPI", "Connect to Red Pitaya SCPI first, or select Native FPGA backend.")
            return

        acquisition_backend: object = self.rp
        backend_status = native_ready_message
        self.fast_backend = None

        if backend_name == "native_fpga":
            host = self.ip_box.text().strip()
            try:
                self.fast_backend = NativeFpgaBackend(host=host)
                self.fast_backend.connect()
                acquisition_backend = self.fast_backend
                if self.fast_backend.startup_message:
                    backend_status = self.fast_backend.startup_message
                self._sync_indicators(native_state="Streaming")
                if backend_status:
                    logger.info("native fpga startup status: %s", backend_status)
            except NativeFpgaError as exc:
                self.fast_backend = None
                logger.warning("native FPGA connection failed after startup: %s", exc)
                self._sync_indicators(native_state="Error")
                QMessageBox.warning(
                    self,
                    "Native FPGA unavailable",
                    f"Native FPGA server was started, but the GUI could not connect: {exc}",
                )
                self.status_bar.setText(f"Native FPGA connection failed: {exc}")
                return
            except Exception as exc:
                self.fast_backend = None
                logger.exception("native FPGA unexpected failure after startup")
                self._sync_indicators(native_state="Error")
                QMessageBox.warning(
                    self,
                    "Native FPGA error",
                    f"Native FPGA acquisition could not start: {exc}",
                )
                self.status_bar.setText(f"Native FPGA failed: {exc}")
                return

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
        if not settings.read_ch1 and not settings.read_ch2:
            QMessageBox.warning(self, "No channels selected", "Select In1, In2, or both.")
            if self.fast_backend is not None:
                self.fast_backend.close()
                self.fast_backend = None
            self._sync_indicators(native_state="Ready" if backend_name == "native_fpga" else None)
            return

        self.worker = AcquisitionWorker(acquisition_backend, settings)
        self.thread = QThread(self)
        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)
        self.acquisition_interval_requested.connect(self.worker.set_update_interval_ms)
        self.acquisition_decimation_requested.connect(self.worker.set_decimation)
        self.acquisition_scope_settings_requested.connect(self.worker.set_scope_settings)
        self.worker.data_ready.connect(self.handle_data)
        self.worker.status.connect(self._handle_acquisition_status)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.finished.connect(self._clear_acquisition_thread)

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.thread.start()
        self.last_frame_time = time.monotonic()
        status = f"Live acquisition running ({backend_name}) | Laser {'ON' if self.laser_on else 'OFF'}"
        if backend_status:
            status = f"{status} | {backend_status}"
        self.status_bar.setText(status)
        logger.info(
            "acquisition start backend=%s interval_ms=%s decimation=%s ch1=%s ch2=%s",
            backend_name,
            self.acquisition_interval_ms,
            settings.decimation,
            settings.read_ch1,
            settings.read_ch2,
        )

    def stop_acquisition(self) -> None:
        if self.worker:
            self.worker.stop()
            self.status_bar.setText("Stopping acquisition...")
            logger.info("acquisition stop requested")
        elif self.thread:
            self.thread.quit()

    def _clear_acquisition_thread(self) -> None:
        used_native = self.fast_backend is not None
        self.worker = None
        self.thread = None
        if self.fast_backend is not None:
            self.fast_backend.close()
            self.fast_backend = None
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        if used_native:
            self._sync_indicators(native_state="Ready")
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
        self.trend_time.append(now)
        self.lp11x_mean_values.append(np.nan)
        self.lp11x_rms_values.append(np.nan)
        self.lp11y_mean_values.append(np.nan)
        self.lp11y_rms_values.append(np.nan)
        self.monitor_pd_values.append(self.latest_ain)
        self.laser_power_values.append(laser_power_mw)
        self._trim_trends()
        self._sync_indicators()
        active_tab = self._active_tab_name()
        if active_tab == "Live" and self.live_view_running and self.ain_check.isChecked():
            self._update_trend_plots()
        elif active_tab == "Laser Monitor" and self.laser_monitor_running:
            self._update_laser_monitor_plot()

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

        self.laser_on = True
        self._sync_indicators()
        self.update_laser_button_state()
        self.status_bar.setText(f"Laser ON requested via {LASER_ENABLE_PIN}")
        self.laser_command_requested.emit(self.rp, True, False)

    def laser_disable(self) -> None:
        if self.rp is None or not self.rp.is_connected:
            self.laser_on = False
            self._sync_indicators()
            self.update_laser_button_state()
            return
        self.laser_on = False
        self._sync_indicators()
        self.update_laser_button_state()
        self.status_bar.setText(f"Laser OFF requested via {LASER_ENABLE_PIN}")
        self.laser_command_requested.emit(self.rp, False, False)

    def _handle_laser_command_finished(
        self, ok: bool, state: bool, message: str, close_after: bool
    ) -> None:
        if ok:
            self.laser_on = state
            if close_after:
                self.rp = None
                self.status_bar.setText("Disconnected | Laser OFF")
                self.system_label.setText("System idle\nv0.1")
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
        self.scope_debug_running = True
        self._sync_view_run_buttons()
        self._update_scope_debug_plot()
        self.status_bar.setText("Scope running")

    def stop_scope_debug_view(self) -> None:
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
        self._append_live_waveform_values(now, self.latest_ch1, self.latest_ch2, self.latest_fs)

        self._sync_indicators(ch1_rms=lp11x_rms, ch2_rms=lp11y_rms)
        if self.spectrum_recording:
            self.spectrum_frame_requested.emit(packet)
        active_tab = self._active_tab_name()
        if active_tab == "Spectrum" and self.live_fft_check.isChecked():
            self.live_spectrum_frame_requested.emit(packet)
        plot_t0 = time.perf_counter()
        self.acquisition_update_count += 1
        if active_tab == "Live" and self.live_view_running:
            self._update_trend_plots()
        elif active_tab == "Laser Monitor" and self.laser_monitor_running:
            self._update_laser_monitor_plot()
        elif active_tab == "Scope" and self.scope_debug_running:
            self._update_scope_debug_plot()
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
    ) -> None:
        if not np.isfinite(fs) or fs <= 0:
            return
        n = max(ch1.size, ch2.size)
        if n == 0:
            return

        target_points_per_frame = max(64, MAX_LIVE_ROLLING_POINTS // 200)
        stride = max(1, int(np.ceil(n / target_points_per_frame)))
        sample_count = int(np.ceil(n / stride))
        sample_offsets = (np.arange(sample_count, dtype=float) * stride + (stride - 1) * 0.5)
        t = frame_end_s - (n - 1 - np.minimum(sample_offsets, n - 1)) / fs

        ch1_plot = self._resample_channel_for_live(ch1, n, stride)
        ch2_plot = self._resample_channel_for_live(ch2, n, stride)

        # READ_STREAM returns the newest block each GUI update. At low sample rates
        # the new block can overlap strongly with the previous displayed block.
        # Appending the whole block makes time go backwards, and pyqtgraph draws
        # diagonal lines between unrelated blocks. Keep only samples newer than
        # the last plotted sample so the rolling waveform remains monotonic.
        if self.live_wave_time:
            last_t = float(self.live_wave_time[-1])
            if frame_end_s < last_t:
                self.live_wave_time.clear()
                self.live_wave_in1.clear()
                self.live_wave_in2.clear()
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
            trend = self._trend_arrays()
            t = wave["t"]
            show_x = self.ch1_check.isChecked()
            show_y = self.ch2_check.isChecked()
            show_pd = self.ain_check.isChecked()
            self.lp11x_rms_curve.setData(t, wave["in1"]) if show_x else self.lp11x_rms_curve.setData([])
            self.lp11y_rms_curve.setData(t, wave["in2"]) if show_y else self.lp11y_rms_curve.setData([])
            self.monitor_pd_curve.setData(trend["t"], trend["monitor_pd"]) if show_pd else self.monitor_pd_curve.setData([])
            values = self._finite_plot_values(
                wave["in1"] if show_x else np.array([], dtype=float),
                wave["in2"] if show_y else np.array([], dtype=float),
                trend["monitor_pd"] if show_pd else np.array([], dtype=float),
            )
            self._scale_plot(self.trend_plot, t, values, minimum_span=0.05, floor_zero=False)
            return

        data = self._trend_arrays()
        t = data["t"]
        show_x = self.ch1_check.isChecked()
        show_y = self.ch2_check.isChecked()
        show_pd = self.ain_check.isChecked()
        self.lp11x_rms_curve.setData(t, data["lp11x_rms"]) if show_x else self.lp11x_rms_curve.setData([])
        self.lp11y_rms_curve.setData(t, data["lp11y_rms"]) if show_y else self.lp11y_rms_curve.setData([])
        self.monitor_pd_curve.setData(t, data["monitor_pd"]) if show_pd else self.monitor_pd_curve.setData([])
        self._scale_trend_plot()

    def _update_laser_monitor_plot(self) -> None:
        data = self._trend_arrays()
        t = data["t"]
        self.laser_power_monitor_curve.setData(t, data["laser_power"])
        values = self._finite_plot_values(data["laser_power"])
        self._scale_plot(self.laser_monitor_plot, t, values, minimum_span=0.5)

    def _update_scope_debug_plot(self) -> None:
        y1 = self.latest_ch1[-MAX_TIME_PLOT_SAMPLES:] * 1000.0
        y2 = self.latest_ch2[-MAX_TIME_PLOT_SAMPLES:] * 1000.0
        if self.scope_ac_display_check.isChecked():
            if y1.size:
                y1 = y1 - float(np.nanmean(y1))
            if y2.size:
                y2 = y2 - float(np.nanmean(y2))
        show_scope_in1 = self.scope_in1_check.isChecked()
        show_scope_in2 = self.scope_in2_check.isChecked()
        self.ch1_curve.setData(y1 if show_scope_in1 and y1.size else [])
        self.ch2_curve.setData(y2 if show_scope_in2 and y2.size else [])
        values = self._finite_plot_values(
            y1 if show_scope_in1 else np.array([], dtype=float),
            y2 if show_scope_in2 else np.array([], dtype=float),
        )
        visible_samples = max(y1.size, y2.size, 1)
        self.scope_plot.setXRange(0, visible_samples - 1, padding=0)
        if values.size:
            ymin, ymax = self._robust_limits(values, minimum_span=0.02)
            self.scope_plot.setYRange(ymin, ymax, padding=0)
            self.scope_raw_status_label.setText(
                f"Raw waveform: {visible_samples} samples"
            )
        else:
            self.scope_plot.setYRange(-0.05, 0.05, padding=0)
            self.scope_raw_status_label.setText(
                "Raw waveform: no In1/In2 samples in the latest frame"
            )
        data = self._trend_arrays()
        t = data["t"]
        self.scope_in1_trend_curve.setData(
            t, data["lp11x_rms"]
        ) if show_scope_in1 else self.scope_in1_trend_curve.setData([])
        self.scope_in2_trend_curve.setData(
            t, data["lp11y_rms"]
        ) if show_scope_in2 else self.scope_in2_trend_curve.setData([])
        trend_values = self._finite_plot_values(
            data["lp11x_rms"] if show_scope_in1 else np.array([], dtype=float),
            data["lp11y_rms"] if show_scope_in2 else np.array([], dtype=float),
        )
        self._scale_plot(
            self.scope_trend_plot,
            t,
            trend_values,
            minimum_span=0.5,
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
    ) -> None:
        plot.setXRange(0, self.trend_window_s, padding=0)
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
        self._update_channel_visibility()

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
        self.fft_elapsed_label.setText(
            f"Elapsed: {self._format_duration(float(data.get('elapsed_s', 0.0)))} / "
            f"{self._format_duration(float(data.get('duration_s', self.spectrum_duration_s)))}"
        )
        if data.get("clear"):
            self.spectrum_recording = False
            self.fft1_curve.setData([])
            self.fft2_curve.setData([])
            self.peak_label.setText("Peaks: ---")
            return
        if data.get("progress_only"):
            self.peak_label.setText(" | ".join(data.get("messages", ["Collecting record..."])))
            return

        self.fft_plot.setLabel(
            "left", "Amplitude", units="dB" if self.log_fft_check.isChecked() else "V"
        )
        if data.get("complete"):
            self.spectrum_recording = False
        self.fft1_curve.setData(data.get("f1", []), data.get("y1", []))
        self.fft2_curve.setData(data.get("f2", []), data.get("y2", []))
        self.peak_label.setText(" | ".join(data.get("messages", ["Peaks: ---"])))

    def _handle_live_spectrum_result(self, result: object) -> None:
        if self._active_tab_name() != "Spectrum" or not self.live_fft_check.isChecked():
            return
        data = dict(result)
        if self.ch1_check.isChecked():
            self.fft1_curve.setData(data.get("f1", []), data.get("y1", []))
        else:
            self.fft1_curve.setData([])
        if self.ch2_check.isChecked():
            self.fft2_curve.setData(data.get("f2", []), data.get("y2", []))
        else:
            self.fft2_curve.setData([])
        self.peak_label.setText("Live FFT preview")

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
            "trigger_level_v": float(self.scope_trigger_level_box.value()) / 1000.0,
            "average": self.scope_average_check.isChecked(),
        }
        if self.worker is not None:
            self.acquisition_scope_settings_requested.emit(settings)
            self.status_bar.setText("Native FPGA scope settings updated")

    def update_laser_button_state(self) -> None:
        self.laser_on_btn.setProperty("active", self.laser_on)
        self.laser_off_btn.setProperty("active", not self.laser_on)
        self.laser_on_btn.style().unpolish(self.laser_on_btn)
        self.laser_on_btn.style().polish(self.laser_on_btn)
        self.laser_off_btn.style().unpolish(self.laser_off_btn)
        self.laser_off_btn.style().polish(self.laser_off_btn)

    def start_redpitaya_scpi(self, host: str) -> tuple[bool, str]:
        return RedPitaya.start_redpitaya_scpi(host)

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
            "log_amplitude": self.log_fft_check.isChecked(),
        }
        self.spectrum_settings_requested.emit(settings)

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
                "module": self.asg_module_box.currentText(),
            }
        )

    def sync_lockin_from_modulation(self) -> None:
        self.lockin_frequency_box.setValue(float(self.asg_frequency_box.value()))
        self.lockin_status_label.setText("Lock-in frequency synced from OUT1 modulation")

    def apply_lockin_settings(self) -> None:
        if self.rp is None or not self.rp.is_connected:
            QMessageBox.warning(self, "No Red Pitaya", "Connect to Red Pitaya first.")
            return
        self.lockin_apply_btn.setEnabled(False)
        self.lockin_status_label.setText("Applying native lock-in...")
        self.pyrpl_command_requested.emit(
            {
                "kind": "lockin",
                "host": self.ip_box.text().strip(),
                "module": self.lockin_module_box.currentText(),
                "input_signal": str(self.lockin_input_box.currentData()),
                "frequency_hz": float(self.lockin_frequency_box.value()),
                "bandwidth_hz": float(self.lockin_bandwidth_box.value()),
                "phase_deg": float(self.lockin_phase_box.value()),
                "gain": float(self.lockin_gain_box.value()),
                "output_signal": str(self.lockin_signal_box.currentData()),
                "output_direct": str(self.lockin_output_box.currentData()),
            }
        )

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
                packet["timestamp"],
                ch1_mean,
                ch1_rms,
                ch2_mean,
                ch2_rms,
                self.latest_ain,
                self.latest_fs,
                "ON" if self.laser_on else "OFF",
            ]
        )

    def _sync_indicators(
        self,
        ch1_rms: float | None = None,
        ch2_rms: float | None = None,
        scpi_state: str | None = None,
        native_state: str | None = None,
    ) -> None:
        scpi_connected = self.rp is not None and self.rp.is_connected
        native_connected = bool(getattr(self, "native_server_ready", False))
        connected = scpi_connected or native_connected
        if scpi_connected:
            self.connection_state_label.setText("SCPI connected")
        elif native_connected:
            self.connection_state_label.setText("Native connected")
        else:
            self.connection_state_label.setText("Disconnected")
        if scpi_state is not None:
            self.scpi_state_label.setText(scpi_state)
        elif scpi_connected:
            self.scpi_state_label.setText("Running")
        if native_state is not None and hasattr(self, "native_state_label"):
            self.native_state_label.setText(native_state)
        self.monitor_pd_value.setText(self._format_monitor_pd(self.latest_ain))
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
        self.stop_acquisition()
        self.stop_slow_monitor()
        if self.thread:
            self.thread.quit()
            self.thread.wait(1000)
        if self.slow_monitor_thread:
            self.slow_monitor_thread.quit()
            self.slow_monitor_thread.wait(1000)
        if self.native_startup_thread:
            self.native_startup_thread.quit()
            self.native_startup_thread.wait(1000)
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
