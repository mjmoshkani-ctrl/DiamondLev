from __future__ import annotations

import logging
import os
import socket
import struct
import time
from dataclasses import dataclass
from threading import RLock

import numpy as np
from numpy.typing import NDArray

from diamondlev.fpga.registers import DEFAULT_MONITOR_PORT

logger = logging.getLogger("diamondlev")

DLV_MAGIC = b"DLV1"
DLV_HEADER = struct.Struct("<4sII")
DLS_MAGIC = b"DLS1"
DLS_HEADER = struct.Struct("<4sIIQ")
LOCKIN_FRAME = struct.Struct("<4sdddddd")
LOCKIN_FRAME_V2 = struct.Struct("<4sdddddddQI")

class DiamondLevFpgaProtocolError(RuntimeError):
    """Raised when the DiamondLev board server returns an invalid frame."""


@dataclass(frozen=True, slots=True)
class StreamFrame:
    ch1: NDArray[np.float64]
    ch2: NDArray[np.float64]
    end_sample_index: int | None = None

    @property
    def frame_length(self) -> int:
        return max(self.ch1.size, self.ch2.size)

    @property
    def start_sample_index(self) -> int | None:
        if self.end_sample_index is None or self.frame_length <= 0:
            return None
        return int(self.end_sample_index) - self.frame_length + 1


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
        bind_host: str | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        configured_bind = bind_host or os.environ.get("DIAMONDLEV_BIND_HOST")
        self.bind_host = configured_bind.strip() if configured_bind else None
        self.sock: socket.socket | None = None
        self._lock = RLock()
        self._stream_metadata_supported: bool | None = None
        self._stream_next_supported: bool | None = None
        self._ain_stats_supported: bool | None = None

    @property
    def is_connected(self) -> bool:
        return self.sock is not None

    def connect(self) -> None:
        with self._lock:
            self.close()
            source_address = (self.bind_host, 0) if self.bind_host else None
            attempted_bind = self.bind_host
            last_error: OSError | None = None
            for attempt in range(3):
                try:
                    sock = socket.create_connection(
                        (self.host, self.port),
                        timeout=max(1.0, self.timeout_s),
                        source_address=source_address,
                    )
                    sock.settimeout(self.timeout_s)
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.sock = sock
                    break
                except OSError as exc:
                    last_error = exc
                    if (
                        source_address is not None
                        and (
                            getattr(exc, "winerror", None) == 10049
                            or exc.errno == getattr(socket, "EADDRNOTAVAIL", 99)
                        )
                    ):
                        logger.warning(
                            "bind host %s is unavailable; retrying with OS route",
                            self.bind_host,
                        )
                        source_address = None
                    if attempt < 2:
                        time.sleep(0.15 * (attempt + 1))
            if self.sock is None:
                bind_detail = (
                    f"{attempted_bind}, then OS route"
                    if attempted_bind and source_address is None
                    else attempted_bind or "automatic route"
                )
                raise TimeoutError(
                    f"could not connect to {self.host}:{self.port} via "
                    f"{bind_detail} after 3 attempts: {last_error}"
                ) from last_error
            logger.info("diamondlev fpga server connected host=%s port=%s", self.host, self.port)

    def close(self) -> None:
        with self._lock:
            self._stream_metadata_supported = None
            self._stream_next_supported = None
            self._ain_stats_supported = None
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

    def version(self) -> str | None:
        try:
            response = self.query_text("VERSION")
        except DiamondLevFpgaProtocolError as exc:
            if "UNKNOWN_COMMAND" in str(exc):
                return None
            raise
        parts = response.split(maxsplit=1)
        return parts[1] if len(parts) == 2 else response

    def capabilities(self) -> set[str]:
        try:
            response = self.query_text("CAPABILITIES")
        except DiamondLevFpgaProtocolError as exc:
            if "UNKNOWN_COMMAND" in str(exc):
                return set()
            raise
        parts = response.split()
        return set(parts[1:] if parts and parts[0] == "CAPABILITIES" else parts)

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

    def safe_shutdown(self) -> str:
        """Atomically stop acquisition/outputs and lower the laser enable pin."""
        return self.query_text("SAFE_SHUTDOWN")

    def read_stream(
        self,
        chunk_length: int = 2_048,
        channels: int = 3,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        frame = self.read_stream_frame(
            chunk_length=chunk_length,
            channels=channels,
        )
        return frame.ch1, frame.ch2

    def read_stream_frame(
        self,
        chunk_length: int = 2_048,
        channels: int = 3,
    ) -> StreamFrame:
        channels &= 0x3
        if channels == 0:
            empty = np.array([], dtype=np.float64)
            return StreamFrame(empty, empty, None)
        next_command = f"READ_STREAM_NEXT {int(chunk_length)} {int(channels)}"
        metadata_command = (
            f"READ_STREAM_META {int(chunk_length)} {int(channels)}"
        )
        legacy_command = f"READ_STREAM {int(chunk_length)} {int(channels)}"
        # New servers retain a cursor for this TCP connection and return only
        # samples not delivered by its preceding READ_STREAM_NEXT request.
        # This removes repeated ring-buffer data from the network and makes a
        # packet boundary an actual adjacent FPGA sample boundary.
        if self._stream_next_supported is not False:
            try:
                ch1, ch2, end_sample_index = (
                    self._read_binary_frame_with_metadata(next_command)
                )
                self._stream_next_supported = True
                return StreamFrame(ch1, ch2, end_sample_index)
            except DiamondLevFpgaProtocolError as exc:
                if "UNKNOWN_COMMAND" not in str(exc):
                    raise
                self._stream_next_supported = False

        if self._stream_metadata_supported is not False:
            try:
                ch1, ch2, end_sample_index = (
                    self._read_binary_frame_with_metadata(metadata_command)
                )
                self._stream_metadata_supported = end_sample_index is not None
                return StreamFrame(ch1, ch2, end_sample_index)
            except DiamondLevFpgaProtocolError as exc:
                if "UNKNOWN_COMMAND" not in str(exc):
                    raise
                self._stream_metadata_supported = False

        ch1, ch2, end_sample_index = self._read_binary_frame_with_metadata(
            legacy_command
        )
        return StreamFrame(ch1, ch2, end_sample_index)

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

    def read_lockin(
        self,
        input_channel: int = 1,
        frequency_hz: float = 1_000.0,
        bandwidth_hz: float = 100.0,
        phase_deg: float = 0.0,
        gain: float = 1.0,
        reference_source: str = "internal",
        integration_cycles: float = 10.0,
    ) -> dict[str, float]:
        """Read one I/Q result from the board-side lock-in interface."""
        command = (
            f"READ_LOCKIN {int(input_channel)} {float(frequency_hz):.12g} "
            f"{float(bandwidth_hz):.12g} {float(phase_deg):.12g} "
            f"{float(gain):.12g} {str(reference_source).lower()} "
            f"{float(integration_cycles):.12g}"
        )
        with self._lock:
            sock = self._require_socket()
            sock.sendall((command + "\n").encode("ascii"))
            prefix = self._recv_exact(4)
            if prefix.startswith(b"ERR "):
                message = prefix + self._recv_line()
                raise DiamondLevFpgaProtocolError(
                    message.decode(errors="replace").strip()
                )
            if prefix not in (b"DLI1", b"DLI2"):
                remainder = self._recv_line()
                text = (prefix + remainder).decode(errors="replace").strip()
                raise DiamondLevFpgaProtocolError(
                    f"Unexpected lock-in response: {text!r}"
                )
            if prefix == b"DLI2":
                rest = self._recv_exact(LOCKIN_FRAME_V2.size - 4)
                (
                    _magic,
                    x,
                    y,
                    r_value,
                    measured_phase,
                    sample_rate,
                    duration,
                    reference_frequency,
                    end_sample_index,
                    timing_flags,
                ) = LOCKIN_FRAME_V2.unpack(prefix + rest)
            else:
                rest = self._recv_exact(LOCKIN_FRAME.size - 4)
                _magic, x, y, r_value, measured_phase, sample_rate, duration = (
                    LOCKIN_FRAME.unpack(prefix + rest)
                )
                reference_frequency = float(frequency_hz)
                end_sample_index = 0
                timing_flags = 0
            return {
                "x": x,
                "y": y,
                "r": r_value,
                "phase_deg": measured_phase,
                "sample_rate_hz": sample_rate,
                "duration_s": duration,
                "reference_frequency_hz": reference_frequency,
                "end_sample_index": int(end_sample_index),
                "fpga_sample_timed": bool(timing_flags & 0x1),
                "asg_coherent": bool(timing_flags & 0x2),
            }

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

    def get_ain_stats(
        self,
        channel: int | str = 0,
        samples: int = 64,
        interval_us: int = 312,
    ) -> dict[str, float | int]:
        if self._ain_stats_supported is not False:
            try:
                response = self.query_text(
                    f"GET_AIN_STATS {channel} {int(samples)} {int(interval_us)}"
                )
                parts = response.split()
                if len(parts) < 7 or parts[0] != "AIN_STATS":
                    raise DiamondLevFpgaProtocolError(
                        f"Unexpected GET_AIN_STATS response: {response!r}"
                    )
                self._ain_stats_supported = True
                return {
                    "channel": int(parts[1]),
                    "mean": float(parts[2]),
                    "minimum": float(parts[3]),
                    "maximum": float(parts[4]),
                    "samples": int(parts[5].split("=", 1)[1]),
                    "interval_us": int(parts[6].split("=", 1)[1]),
                    "averaged": True,
                }
            except DiamondLevFpgaProtocolError as exc:
                if "UNKNOWN_COMMAND" not in str(exc):
                    raise
                self._ain_stats_supported = False

        value = self.get_ain(channel)
        return {
            "channel": int(channel),
            "mean": value,
            "minimum": value,
            "maximum": value,
            "samples": 1,
            "interval_us": 0,
            "averaged": False,
        }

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
        ch1, ch2, _end_sample_index = self._read_binary_frame_with_metadata(command)
        return ch1, ch2

    def _read_binary_frame_with_metadata(
        self,
        command: str,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], int | None]:
        with self._lock:
            sock = self._require_socket()
            sock.sendall((command.rstrip() + "\n").encode("ascii"))
            prefix = self._recv_exact(4)
            if prefix.startswith(b"ERR "):
                message = prefix + self._recv_line()
                raise DiamondLevFpgaProtocolError(message.decode(errors="replace").strip())
            if prefix not in (DLV_MAGIC, DLS_MAGIC):
                remainder = self._recv_line()
                text = (prefix + remainder).decode(errors="replace").strip()
                raise DiamondLevFpgaProtocolError(f"Unexpected binary-frame response: {text!r}")

            if prefix == DLS_MAGIC:
                rest = self._recv_exact(DLS_HEADER.size - 4)
                magic, frame_length, frame_channels, end_sample_index = DLS_HEADER.unpack(
                    prefix + rest
                )
                if magic != DLS_MAGIC:
                    raise DiamondLevFpgaProtocolError("Invalid DLS1 frame magic")
                stream_end_sample_index: int | None = int(end_sample_index)
            else:
                rest = self._recv_exact(DLV_HEADER.size - 4)
                magic, frame_length, frame_channels = DLV_HEADER.unpack(prefix + rest)
                if magic != DLV_MAGIC:
                    raise DiamondLevFpgaProtocolError("Invalid DLV1 frame magic")
                stream_end_sample_index = None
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
            return ch1, ch2, stream_end_sample_index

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
