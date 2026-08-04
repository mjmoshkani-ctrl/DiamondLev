from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from threading import Event
from typing import Any

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from diamondlev.fpga import NativeFpgaBackend

logger = logging.getLogger("diamondlev")


@dataclass(slots=True)
class AcquisitionSettings:
    decimation: int = 8192
    update_ms: int = 500
    read_ch1: bool = True
    read_ch2: bool = True
    backend: str = "native_fpga"
    scope_trigger_source: str = "immediately"
    scope_trigger_level_v: float = 0.0
    scope_hysteresis_v: float = 0.01
    scope_trigger_delay_s: float = 0.0
    scope_average: bool = False
    scope_trigger_mode: str = "auto"
    scope_pretrigger: float = 0.30
    scope_trigger_timeout_ms: int = 1000


class AcquisitionWorker(QObject):
    data_ready = pyqtSignal(dict)
    status = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, rp: Any, settings: AcquisitionSettings) -> None:
        super().__init__()
        self.rp = rp
        self.settings = settings
        self._stop_event = Event()
        self._interval_event = Event()

    @pyqtSlot(int)
    def set_update_interval_ms(self, interval_ms: int) -> None:
        self.settings.update_ms = max(1, int(interval_ms))
        self._interval_event.set()
        logger.info("acquisition interval changed interval_ms=%s", self.settings.update_ms)

    @pyqtSlot(int)
    def set_decimation(self, decimation: int) -> None:
        valid_decimations = {1, 8, 64, 1024, 8192, 65536}
        if int(decimation) not in valid_decimations:
            self.status.emit(f"Invalid Red Pitaya decimation: {decimation}")
            return
        self.settings.decimation = int(decimation)
        self._interval_event.set()
        logger.info("acquisition decimation changed decimation=%s", decimation)

    @pyqtSlot(object)
    def set_scope_settings(self, settings: object) -> None:
        data = dict(settings)
        self.settings.scope_trigger_source = str(
            data.get("trigger_source", self.settings.scope_trigger_source)
        )
        self.settings.scope_trigger_level_v = float(
            data.get("trigger_level_v", self.settings.scope_trigger_level_v)
        )
        self.settings.scope_hysteresis_v = float(
            data.get("hysteresis_v", self.settings.scope_hysteresis_v)
        )
        self.settings.scope_trigger_delay_s = float(
            data.get("trigger_delay_s", self.settings.scope_trigger_delay_s)
        )
        self.settings.scope_average = bool(
            data.get("average", self.settings.scope_average)
        )
        self.settings.scope_trigger_mode = str(
            data.get("trigger_mode", self.settings.scope_trigger_mode)
        ).lower()
        self.settings.scope_pretrigger = max(
            0.0,
            min(
                0.95,
                float(data.get("pretrigger", self.settings.scope_pretrigger)),
            ),
        )
        self.settings.scope_trigger_timeout_ms = max(
            10,
            min(
                30000,
                int(
                    data.get(
                        "timeout_ms",
                        self.settings.scope_trigger_timeout_ms,
                    )
                ),
            ),
        )
        if hasattr(self.rp, "configure_scope"):
            self.rp.configure_scope(
                trigger_source=self.settings.scope_trigger_source,
                trigger_level_v=self.settings.scope_trigger_level_v,
                hysteresis_v=self.settings.scope_hysteresis_v,
                trigger_delay_s=self.settings.scope_trigger_delay_s,
                average=self.settings.scope_average,
                trigger_mode=self.settings.scope_trigger_mode,
                pretrigger=self.settings.scope_pretrigger,
                timeout_ms=self.settings.scope_trigger_timeout_ms,
            )
        self._interval_event.set()
        logger.info("acquisition scope settings changed: %s", data)

    @pyqtSlot()
    def run(self) -> None:
        self._stop_event.clear()
        try:
            while not self._stop_event.is_set():
                t0 = time.time()
                try:
                    if hasattr(self.rp, "configure_scope"):
                        self.rp.configure_scope(
                            trigger_source=self.settings.scope_trigger_source,
                            trigger_level_v=self.settings.scope_trigger_level_v,
                            hysteresis_v=self.settings.scope_hysteresis_v,
                            trigger_delay_s=self.settings.scope_trigger_delay_s,
                            average=self.settings.scope_average,
                            trigger_mode=self.settings.scope_trigger_mode,
                            pretrigger=self.settings.scope_pretrigger,
                            timeout_ms=self.settings.scope_trigger_timeout_ms,
                        )
                    ch1, ch2 = self.rp.read_fast(
                        decimation=self.settings.decimation,
                        read_ch1=self.settings.read_ch1,
                        read_ch2=self.settings.read_ch2,
                    )
                    timestamp = time.time()
                    fs = 125e6 / self.settings.decimation
                    dt_acq = time.time() - t0
                    stream_start = getattr(
                        self.rp, "last_stream_start_sample_index", None
                    )
                    stream_end = getattr(
                        self.rp, "last_stream_end_sample_index", None
                    )
                    stream_length = getattr(
                        self.rp, "last_stream_frame_length", max(ch1.size, ch2.size)
                    )
                    self.data_ready.emit(
                        {
                            "timestamp": timestamp,
                            "ch1": ch1,
                            "ch2": ch2,
                            "ain": np.nan,
                            "decimation": self.settings.decimation,
                            "fs": fs,
                            "duration_s": max(ch1.size, ch2.size) / fs if fs > 0 else np.nan,
                            "dt_acq": dt_acq,
                            "backend": self.settings.backend,
                            "trigger_source": self.settings.scope_trigger_source,
                            "trigger_mode": self.settings.scope_trigger_mode,
                            "trigger_level_v": self.settings.scope_trigger_level_v,
                            "pretrigger": self.settings.scope_pretrigger,
                            "stream_start_sample_index": stream_start,
                            "stream_end_sample_index": stream_end,
                            "stream_frame_length": stream_length,
                        }
                    )
                    logger.debug(
                        "acquisition frame backend=%s decimation=%s fs=%.3f duration=%.6f dt=%.3f ms ch1=%s ch2=%s",
                        self.settings.backend,
                        self.settings.decimation,
                        fs,
                        max(ch1.size, ch2.size) / fs if fs > 0 else np.nan,
                        dt_acq * 1000.0,
                        ch1.size,
                        ch2.size,
                    )
                except Exception as exc:
                    self.status.emit(f"Acquisition error: {exc}")
                    logger.exception("acquisition worker exception")
                    if hasattr(self.rp, "recover_connection"):
                        try:
                            self.rp.recover_connection()
                            self.status.emit("Native acquisition reconnected")
                        except Exception as reconnect_exc:
                            self.status.emit(
                                f"Native acquisition reconnect failed: {reconnect_exc}"
                            )
                            logger.warning(
                                "native acquisition reconnect failed: %s",
                                reconnect_exc,
                            )

                elapsed = time.time() - t0
                wait_s = max(0.0, (self.settings.update_ms / 1000.0) - elapsed)
                self._interval_event.clear()
                while (
                    wait_s > 0
                    and not self._stop_event.is_set()
                    and not self._interval_event.wait(min(0.01, wait_s))
                ):
                    wait_s -= 0.01
                    if wait_s <= 0:
                        break
        finally:
            self.finished.emit()

    @pyqtSlot()
    def stop(self) -> None:
        self._stop_event.set()
        self._interval_event.set()


class SlowMonitorWorker(QObject):
    data_ready = pyqtSignal(dict)
    status = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(
        self,
        host: str,
        port: int = 2222,
        poll_hz: float = 10.0,
        timeout_s: float = 1.0,
        max_points: int = 10_000,
    ) -> None:
        super().__init__()
        self.host = host
        self.port = port
        self.poll_hz = self._clamp_poll_hz(poll_hz)
        self.timeout_s = timeout_s
        self.max_points = max_points
        self._stop_event = Event()
        self._interval_event = Event()
        self.time_buffer: deque[float] = deque(maxlen=max_points)
        self.ain0_buffer: deque[float] = deque(maxlen=max_points)
        self.ain1_buffer: deque[float] = deque(maxlen=max_points)
        self.rp: NativeFpgaBackend | None = None
        self._consecutive_errors = 0
        self._sample_index = 0

    @pyqtSlot(float)
    def set_poll_hz(self, poll_hz: float) -> None:
        self.poll_hz = self._clamp_poll_hz(poll_hz)
        self._interval_event.set()
        logger.info("slow monitor poll rate changed poll_hz=%.3f", self.poll_hz)

    def _connect_backend(self) -> None:
        if self.rp is not None:
            try:
                self.rp.close()
            except Exception:
                logger.exception("slow monitor backend close failed")
        self.rp = NativeFpgaBackend(
            self.host,
            port=self.port,
            timeout_s=self.timeout_s,
        )
        self.rp.connect()
        self._consecutive_errors = 0

    @pyqtSlot()
    def run(self) -> None:
        self._stop_event.clear()
        try:
            self._connect_backend()
            self.status.emit(f"Native AIN0 monitor running at {self.poll_hz:.1f} Hz")
            logger.info(
                "native AIN0 monitor start host=%s port=%s poll_hz=%.3f",
                self.host,
                self.port,
                self.poll_hz,
            )

            next_deadline = time.monotonic()

            while not self._stop_event.is_set():
                period_s = 1.0 / self.poll_hz
                next_deadline += period_s
                t0 = time.monotonic()

                try:
                    if self.rp is None or not self.rp.is_connected:
                        self._connect_backend()

                    # AIN0 is the monitor photodiode. Do not let an unused
                    # AIN1 failure suppress otherwise valid AIN0 samples.
                    request_started = time.monotonic()
                    ain0 = float(self.rp.read_slow(0))
                    request_duration_s = time.monotonic() - request_started
                    ain1 = np.nan
                    timestamp = time.time()
                    self._sample_index += 1

                    self.time_buffer.append(timestamp)
                    self.ain0_buffer.append(ain0)
                    self.ain1_buffer.append(ain1)
                    self._consecutive_errors = 0

                    self.data_ready.emit(
                        {
                            "timestamp": timestamp,
                            "ain0": ain0,
                            "ain1": ain1,
                            "poll_hz": self.poll_hz,
                            "sample_index": self._sample_index,
                            "request_duration_s": request_duration_s,
                            "received_monotonic_s": time.monotonic(),
                            "buffer": {
                                "time": list(self.time_buffer),
                                "ain0": list(self.ain0_buffer),
                                "ain1": list(self.ain1_buffer),
                            },
                        }
                    )
                    logger.debug(
                        "native AIN0 frame ain0=%.6g dt=%.3f ms",
                        ain0,
                        (time.monotonic() - t0) * 1000.0,
                    )
                except Exception as exc:
                    self._consecutive_errors += 1
                    self.status.emit(
                        f"AIN0 monitor error ({self._consecutive_errors}): {exc}"
                    )
                    logger.exception("native AIN0 monitor exception")

                    # Reconnect after repeated failures. This handles a server
                    # restart without requiring the GUI to be restarted.
                    if self._consecutive_errors >= 3:
                        try:
                            self._connect_backend()
                            self.status.emit("AIN0 monitor reconnected")
                        except Exception as reconnect_exc:
                            logger.warning(
                                "AIN0 monitor reconnect failed: %s",
                                reconnect_exc,
                            )

                remaining = next_deadline - time.monotonic()
                if remaining <= 0:
                    # Avoid accumulating scheduler drift after a slow request.
                    next_deadline = time.monotonic()
                    continue

                self._interval_event.clear()
                self._interval_event.wait(remaining)
                if self._interval_event.is_set():
                    next_deadline = time.monotonic()

        finally:
            if self.rp is not None:
                try:
                    self.rp.close()
                except Exception:
                    logger.exception("slow monitor backend close failed")
                self.rp = None
            self.finished.emit()
            logger.info("native AIN0 monitor stopped")

    @pyqtSlot()
    def stop(self) -> None:
        self._stop_event.set()
        self._interval_event.set()

    @staticmethod
    def _clamp_poll_hz(poll_hz: float) -> float:
        return max(1.0, min(100.0, float(poll_hz)))
