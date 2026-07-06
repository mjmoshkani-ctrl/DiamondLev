from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from threading import Event
from typing import Any

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from diamondlev.hardware.redpitaya import RedPitaya


logger = logging.getLogger("diamondlev")


@dataclass(slots=True)
class AcquisitionSettings:
    decimation: int = 8192
    update_ms: int = 500
    read_ch1: bool = True
    read_ch2: bool = True
    backend: str = "scpi"
    scope_trigger_source: str = "immediately"
    scope_trigger_level_v: float = 0.0
    scope_hysteresis_v: float = 0.01
    scope_trigger_delay_s: float = 0.0
    scope_average: bool = False


class AcquisitionWorker(QObject):
    data_ready = pyqtSignal(dict)
    status = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(
        self,
        rp: Any,
        settings: AcquisitionSettings,
    ) -> None:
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
        self.settings.scope_average = bool(data.get("average", self.settings.scope_average))
        if hasattr(self.rp, "configure_scope"):
            self.rp.configure_scope(
                trigger_source=self.settings.scope_trigger_source,
                trigger_level_v=self.settings.scope_trigger_level_v,
                hysteresis_v=self.settings.scope_hysteresis_v,
                trigger_delay_s=self.settings.scope_trigger_delay_s,
                average=self.settings.scope_average,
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
                        )
                    ch1, ch2 = self.rp.read_fast(
                        decimation=self.settings.decimation,
                        read_ch1=self.settings.read_ch1,
                        read_ch2=self.settings.read_ch2,
                    )

                    timestamp = time.time()
                    fs = 125e6 / self.settings.decimation
                    dt_acq = time.time() - t0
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

                elapsed = time.time() - t0
                wait_s = max(0.0, (self.settings.update_ms / 1000.0) - elapsed)
                self._interval_event.clear()
                while wait_s > 0 and not self._stop_event.is_set() and not self._interval_event.wait(
                    min(0.01, wait_s)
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
        port: int = 5000,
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
        self.rp: RedPitaya | None = None

    @pyqtSlot(float)
    def set_poll_hz(self, poll_hz: float) -> None:
        self.poll_hz = self._clamp_poll_hz(poll_hz)
        self._interval_event.set()
        logger.info("slow monitor poll rate changed poll_hz=%.3f", self.poll_hz)

    @pyqtSlot()
    def run(self) -> None:
        self._stop_event.clear()
        try:
            self.rp = RedPitaya(self.host, port=self.port, timeout=self.timeout_s)
            self.rp.connect()
            self.status.emit(f"Slow monitor running at {self.poll_hz:.1f} Hz")
            logger.info("slow monitor start host=%s port=%s poll_hz=%.3f", self.host, self.port, self.poll_hz)
            while not self._stop_event.is_set():
                t0 = time.time()
                try:
                    ain0 = self.rp.read_slow(0)
                    ain1 = self.rp.read_slow(1)
                    timestamp = time.time()
                    self.time_buffer.append(timestamp)
                    self.ain0_buffer.append(ain0)
                    self.ain1_buffer.append(ain1)
                    self.data_ready.emit(
                        {
                            "timestamp": timestamp,
                            "ain0": ain0,
                            "ain1": ain1,
                            "poll_hz": self.poll_hz,
                            "buffer": {
                                "time": list(self.time_buffer),
                                "ain0": list(self.ain0_buffer),
                                "ain1": list(self.ain1_buffer),
                            },
                        }
                    )
                    logger.debug(
                        "slow monitor frame ain0=%.6g ain1=%.6g dt=%.3f ms",
                        ain0,
                        ain1,
                        (time.time() - t0) * 1000.0,
                    )
                except Exception as exc:
                    self.status.emit(f"Slow monitor error: {exc}")
                    logger.exception("slow monitor exception")

                wait_s = max(0.0, (1.0 / self.poll_hz) - (time.time() - t0))
                self._interval_event.clear()
                while wait_s > 0 and not self._stop_event.is_set() and not self._interval_event.wait(
                    min(0.01, wait_s)
                ):
                    wait_s -= 0.01
        finally:
            if self.rp is not None:
                self.rp.close()
                self.rp = None
            self.finished.emit()
            logger.info("slow monitor stopped")

    @pyqtSlot()
    def stop(self) -> None:
        self._stop_event.set()
        self._interval_event.set()

    @staticmethod
    def _clamp_poll_hz(poll_hz: float) -> float:
        return max(1.0, min(100.0, float(poll_hz)))
