from __future__ import annotations

import time
from dataclasses import dataclass
from threading import Event

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from diamondlev.hardware.redpitaya import RedPitaya


@dataclass(slots=True)
class AcquisitionSettings:
    decimation: int = 8192
    update_s: float = 0.5
    read_ch1: bool = True
    read_ch2: bool = True
    read_ain: bool = True
    ain_index: int = 0


class AcquisitionWorker(QObject):
    data_ready = pyqtSignal(dict)
    status = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, rp: RedPitaya, settings: AcquisitionSettings) -> None:
        super().__init__()
        self.rp = rp
        self.settings = settings
        self._stop_event = Event()

    @pyqtSlot()
    def run(self) -> None:
        self._stop_event.clear()
        try:
            while not self._stop_event.is_set():
                t0 = time.time()
                try:
                    ch1, ch2 = self.rp.read_fast(
                        decimation=self.settings.decimation,
                        read_ch1=self.settings.read_ch1,
                        read_ch2=self.settings.read_ch2,
                    )
                    ain = np.nan
                    if self.settings.read_ain:
                        ain = self.rp.read_slow(self.settings.ain_index)

                    self.data_ready.emit(
                        {
                            "timestamp": time.time(),
                            "ch1": ch1,
                            "ch2": ch2,
                            "ain": ain,
                            "decimation": self.settings.decimation,
                            "fs": 125e6 / self.settings.decimation,
                            "dt_acq": time.time() - t0,
                        }
                    )
                except Exception as exc:
                    self.status.emit(f"Acquisition error: {exc}")

                elapsed = time.time() - t0
                self._stop_event.wait(max(0.02, self.settings.update_s - elapsed))
        finally:
            self.finished.emit()

    @pyqtSlot()
    def stop(self) -> None:
        self._stop_event.set()
