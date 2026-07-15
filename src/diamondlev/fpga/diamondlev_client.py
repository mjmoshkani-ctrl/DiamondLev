from __future__ import annotations

import logging
import socket
import struct
from threading import RLock

import numpy as np
from numpy.typing import NDArray

from diamondlev.fpga.registers import DEFAULT_MONITOR_PORT

logger = logging.getLogger("diamondlev")

DLV_MAGIC = b"DLV1"
DLV_HEADER = struct.Struct("<4sII")


class DiamondLevFpgaProtocolError(RuntimeError):
    """Raised when the DiamondLev board server returns an invalid frame."""


class DiamondLevFpgaClient:
    """PC-side client for the DiamondLev-native Red Pitaya server.

    This is the single low-level protocol client.  It handles fast scope
    frames, DIO, slow analog inputs, and generator commands through port 2222.
    """

    def __init__(
        self,
        host: str,
        port: int = DEFAULT_MONITOR_PORT,
        timeout_s: float = 1.0,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        self.sock: socket.socket | None = None
        self._lock = RLock()

    @property
    def is_connected(self) -> bool:
        return self.sock is not None

    def connect(self) -> None:
        with self._lock:
            self.close()
            self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
            self.sock.settimeout(self.timeout_s)
            logger.info("diamondlev fpga server connected host=%s port=%s", self.host, self.port)

    def close(self) -> None:
        with self._lock:
            if self.sock is None:
                return
            try:
                self.sock.close()
            finally:
                self.sock = None

    def ping(self) -> bool:
        return self.query_text("PING") == "PONG"

    def identify(self) -> str:
        return self.query_text("IDN")

    def status(self) -> str:
        return self.query_text("STATUS")

    def query_text(self, command: str) -> str:
        with self._lock:
            sock = self._require_socket()
            sock.sendall((command.rstrip() + "\n").encode("ascii"))
            response = self._recv_line().decode(errors="replace").strip()
            if response.startswith("ERR"):
                raise DiamondLevFpgaProtocolError(response)
            return response

    def read_scope(
        self,
        decimation: int,
        length: int = 16_384,
        channels: int = 3,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        channels &= 0x3
        if channels == 0:
            return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
        return self._read_binary_frame(f"READ_SCOPE {int(decimation)} {int(length)} {int(channels)}")

    def read_triggered_scope(
        self,
        decimation: int,
        length: int = 2_048,
        channels: int = 3,
        source: str = "ch1_positive_edge",
        level_v: float = 0.0,
        pretrigger: float = 0.30,
        timeout_ms: int = 1_000,
        mode: str = "auto",
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        channels &= 0x3
        if channels == 0:
            return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

        command = (
            f"READ_TRIGGERED_SCOPE {int(decimation)} {int(length)} "
            f"{int(channels)} {source} {float(level_v):.12g} "
            f"{float(pretrigger):.6g} {int(timeout_ms)} {mode}"
        )
        with self._lock:
            sock = self._require_socket()
            previous_timeout = sock.gettimeout()
            try:
                sock.settimeout(
                    max(self.timeout_s, timeout_ms / 1000.0 + 1.0)
                )
                return self._read_binary_frame(command)
            finally:
                sock.settimeout(previous_timeout)

    def start_stream(self, decimation: int, channels: int = 3, chunk_length: int = 2_048) -> str:
        return self.query_text(
            f"START_STREAM {int(decimation)} {int(channels) & 0x3} {int(chunk_length)}"
        )

    def stop_stream(self) -> str:
        return self.query_text("STOP_STREAM")

    def read_stream(
        self,
        chunk_length: int = 2_048,
        channels: int = 3,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        channels &= 0x3
        if channels == 0:
            return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
        return self._read_binary_frame(f"READ_STREAM {int(chunk_length)} {int(channels)}")

    def read_fft(
        self,
        length: int = 16_384,
        channels: int = 3,
        window: str = "hann",
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        channels &= 0x3
        if channels == 0:
            empty = np.array([], dtype=np.float64)
            return empty, empty, empty

        command = f"READ_FFT {int(length)} {int(channels)} {window}"
        with self._lock:
            sock = self._require_socket()
            sock.sendall((command.rstrip() + "\n").encode("ascii"))
            prefix = self._recv_exact(4)
            if prefix.startswith(b"ERR "):
                message = prefix + self._recv_line()
                raise DiamondLevFpgaProtocolError(
                    message.decode(errors="replace").strip()
                )
            if prefix != b"DLF1":
                remainder = self._recv_line()
                text = (prefix + remainder).decode(errors="replace").strip()
                raise DiamondLevFpgaProtocolError(
                    f"Unexpected FFT response: {text!r}"
                )

            rest = self._recv_exact(12)
            bins, frame_channels, df_hz = struct.unpack("<IIf", rest)
            if frame_channels & ~0x3:
                raise DiamondLevFpgaProtocolError(
                    f"Invalid FFT channel mask: {frame_channels}"
                )

            channel_count = int(bool(frame_channels & 0x1)) + int(
                bool(frame_channels & 0x2)
            )
            payload = self._recv_exact(int(bins) * channel_count * 4)
            values = np.frombuffer(payload, dtype="<f4").astype(
                np.float64, copy=False
            )

            offset = 0
            if frame_channels & 0x1:
                amp1 = values[offset : offset + bins].copy()
                offset += bins
            else:
                amp1 = np.array([], dtype=np.float64)

            if frame_channels & 0x2:
                amp2 = values[offset : offset + bins].copy()
            else:
                amp2 = np.array([], dtype=np.float64)

            frequency = np.arange(int(bins), dtype=np.float64) * float(df_hz)
            return frequency, amp1, amp2

    def set_dio(self, pin: str, state: bool) -> str:
        return self.query_text(f"SET_DIO {pin} {1 if state else 0}")

    def get_dio(self, pin: str) -> bool:
        response = self.query_text(f"GET_DIO {pin}")
        parts = response.split()
        if len(parts) != 3 or parts[0] != "DIO":
            raise DiamondLevFpgaProtocolError(f"Unexpected GET_DIO response: {response!r}")
        return parts[2] == "1"

    def get_ain(self, channel: int | str = 0) -> float:
        response = self.query_text(f"GET_AIN {channel}")
        parts = response.split()
        if len(parts) < 2 or not parts[0].startswith("AIN"):
            raise DiamondLevFpgaProtocolError(f"Unexpected GET_AIN response: {response!r}")
        return float(parts[1])

    def set_asg(
        self,
        output: str = "out1",
        waveform: str = "sin",
        frequency_hz: float = 1000.0,
        amplitude_v: float = 0.1,
        offset_v: float = 0.0,
        phase_deg: float = 0.0,
    ) -> str:
        return self.query_text(
            f"SET_ASG {output} {waveform} {float(frequency_hz):.12g} "
            f"{float(amplitude_v):.12g} {float(offset_v):.12g} {float(phase_deg):.12g}"
        )

    def stop_asg(self, output: str = "out1") -> str:
        return self.query_text(f"STOP_ASG {output}")

    def _read_binary_frame(self, command: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        with self._lock:
            sock = self._require_socket()
            sock.sendall((command.rstrip() + "\n").encode("ascii"))
            prefix = self._recv_exact(4)
            if prefix.startswith(b"ERR "):
                message = prefix + self._recv_line()
                raise DiamondLevFpgaProtocolError(message.decode(errors="replace").strip())
            if prefix != DLV_MAGIC:
                remainder = self._recv_line()
                text = (prefix + remainder).decode(errors="replace").strip()
                raise DiamondLevFpgaProtocolError(f"Unexpected binary-frame response: {text!r}")

            rest = self._recv_exact(DLV_HEADER.size - 4)
            magic, frame_length, frame_channels = DLV_HEADER.unpack(prefix + rest)
            if magic != DLV_MAGIC:
                raise DiamondLevFpgaProtocolError("Invalid DLV1 frame magic")
            if frame_channels & ~0x3:
                raise DiamondLevFpgaProtocolError(f"Invalid channel mask: {frame_channels}")

            channel_count = int(bool(frame_channels & 0x1)) + int(bool(frame_channels & 0x2))
            sample_count = int(frame_length) * channel_count
            payload = self._recv_exact(sample_count * 4)
            values = np.frombuffer(payload, dtype="<f4").astype(np.float64, copy=False)

            offset = 0
            if frame_channels & 0x1:
                ch1 = values[offset : offset + frame_length].copy()
                offset += frame_length
            else:
                ch1 = np.array([], dtype=np.float64)

            if frame_channels & 0x2:
                ch2 = values[offset : offset + frame_length].copy()
            else:
                ch2 = np.array([], dtype=np.float64)
            return ch1, ch2

    def _require_socket(self) -> socket.socket:
        if self.sock is None:
            raise RuntimeError("DiamondLev FPGA client is not connected")
        return self.sock

    def _recv_exact(self, length: int) -> bytes:
        sock = self._require_socket()
        data = b""
        while len(data) < length:
            chunk = sock.recv(length - len(data))
            if not chunk:
                raise RuntimeError("DiamondLev FPGA server connection closed")
            data += chunk
        return data

    def _recv_line(self) -> bytes:
        sock = self._require_socket()
        data = b""
        while not data.endswith(b"\n"):
            chunk = sock.recv(1)
            if not chunk:
                raise RuntimeError("DiamondLev FPGA server connection closed")
            data += chunk
        return data
