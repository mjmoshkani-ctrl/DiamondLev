from __future__ import annotations

import socket
import time
from types import TracebackType

import numpy as np
from numpy.typing import NDArray


DEFAULT_HOST = "169.254.73.4"
DEFAULT_PORT = 5000


class RedPitaya:
    """Small SCPI socket client for a Red Pitaya."""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        timeout: float = 3.0,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self.sock: socket.socket | None = None

    def __enter__(self) -> "RedPitaya":
        self.connect()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def is_connected(self) -> bool:
        return self.sock is not None

    def connect(self) -> None:
        self.close()
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self.sock.settimeout(self.timeout)

    def close(self) -> None:
        if self.sock is None:
            return
        try:
            self.sock.close()
        finally:
            self.sock = None

    def cmd(self, command: str) -> None:
        if self.sock is None:
            raise RuntimeError("Red Pitaya is not connected")
        self.sock.sendall((command + "\r\n").encode("ascii"))

    def query(self, command: str) -> str:
        if self.sock is None:
            raise RuntimeError("Red Pitaya is not connected")

        self.cmd(command)
        data = b""
        while not data.endswith(b"\r\n"):
            chunk = self.sock.recv(65536)
            if not chunk:
                break
            data += chunk
        return data.decode(errors="ignore").strip()

    def identify(self) -> str:
        return self.query("*IDN?")

    def read_fast(
        self,
        decimation: int = 8192,
        read_ch1: bool = True,
        read_ch2: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        self.cmd("ACQ:RST")
        self.cmd(f"ACQ:DEC {decimation}")
        self.cmd("ACQ:START")
        time.sleep(0.01)
        self.cmd("ACQ:TRIG NOW")
        time.sleep(0.01)

        ch1 = np.array([], dtype=float)
        ch2 = np.array([], dtype=float)
        if read_ch1:
            ch1 = self._parse_waveform(self.query("ACQ:SOUR1:DATA?"))
        if read_ch2:
            ch2 = self._parse_waveform(self.query("ACQ:SOUR2:DATA?"))
        return ch1, ch2

    def read_slow(self, ain: int = 0) -> float:
        return float(self.query(f"ANALOG:PIN? AIN{ain}"))

    def configure_dio_output(self, pin: str = "DIO0_P") -> None:
        self.cmd(f"DIG:PIN:DIR OUT,{pin}")

    def set_dio(self, pin: str = "DIO0_P", state: bool = False) -> None:
        self.cmd(f"DIG:PIN {pin},{1 if state else 0}")

    @staticmethod
    def _parse_waveform(text: str) -> NDArray[np.float64]:
        cleaned = text.replace("{", "").replace("}", "")
        return np.fromstring(cleaned, sep=",", dtype=float)

