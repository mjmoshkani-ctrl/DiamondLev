from __future__ import annotations

import socket
import subprocess
import time
from threading import RLock
from types import TracebackType

import numpy as np
from numpy.typing import NDArray


DEFAULT_HOST = "169.254.73.4"
DEFAULT_PORT = 5000
DEFAULT_SCPI_START_COMMAND = "systemctl start redpitaya_scpi"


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
        self._lock = RLock()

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

    @staticmethod
    def test_port(host: str, port: int = DEFAULT_PORT, timeout: float = 1.0) -> bool:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    @staticmethod
    def start_redpitaya_scpi(
        host: str,
        username: str | None = None,
        password: str | None = None,
        key_filename: str | None = None,
        command: str = DEFAULT_SCPI_START_COMMAND,
        timeout: float = 8.0,
    ) -> tuple[bool, str]:
        """Start the Red Pitaya SCPI service over SSH.

        Uses paramiko when available and credentials are provided. Otherwise it
        falls back to the system ssh client, which can use local ssh config or
        agent-based authentication without hardcoded credentials.
        """
        try:
            import paramiko  # type: ignore[import-not-found]
        except ImportError:
            paramiko = None

        if paramiko is not None and (username or password or key_filename):
            try:
                client = paramiko.SSHClient()
                client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
                client.connect(
                    hostname=host,
                    username=username,
                    password=password,
                    key_filename=key_filename,
                    timeout=timeout,
                    banner_timeout=timeout,
                    auth_timeout=timeout,
                )
                _stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
                exit_status = stdout.channel.recv_exit_status()
                error_text = stderr.read().decode(errors="ignore").strip()
                client.close()
                if exit_status == 0:
                    return True, "SCPI start command completed"
                return False, error_text or f"SCPI start command exited with {exit_status}"
            except Exception as exc:
                return False, str(exc)

        target = f"{username}@{host}" if username else host
        ssh_cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={max(1, int(timeout))}",
        ]
        if key_filename:
            ssh_cmd.extend(["-i", key_filename])
        ssh_cmd.extend([target, command])

        try:
            result = subprocess.run(
                ssh_cmd,
                capture_output=True,
                text=True,
                timeout=timeout + 2,
                check=False,
            )
        except Exception as exc:
            return False, str(exc)

        if result.returncode == 0:
            return True, "SCPI start command completed"
        detail = (result.stderr or result.stdout).strip()
        return False, detail or f"ssh exited with {result.returncode}"

    def connect(self) -> None:
        with self._lock:
            self.close()
            self.sock = socket.create_connection(
                (self.host, self.port), timeout=self.timeout
            )
            self.sock.settimeout(self.timeout)

    def close(self) -> None:
        with self._lock:
            if self.sock is None:
                return
            try:
                self.sock.close()
            finally:
                self.sock = None

    def cmd(self, command: str) -> None:
        with self._lock:
            if self.sock is None:
                raise RuntimeError("Red Pitaya is not connected")
            self.sock.sendall((command + "\r\n").encode("ascii"))

    def query(self, command: str) -> str:
        with self._lock:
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
        with self._lock:
            self.cmd("ACQ:RST")
            self.cmd(f"ACQ:DEC {decimation}")
            self.cmd("ACQ:START")
            time.sleep(0.01)
            self.cmd("ACQ:TRIG NOW")
            self.wait_for_trigger(timeout_s=2.0)
            self.wait_for_buffer_fill(timeout_s=2.0)

            ch1 = np.array([], dtype=float)
            ch2 = np.array([], dtype=float)
            if read_ch1:
                ch1 = self._parse_waveform(self.query("ACQ:SOUR1:DATA?"))
            if read_ch2:
                ch2 = self._parse_waveform(self.query("ACQ:SOUR2:DATA?"))
            return ch1, ch2

    def wait_for_trigger(self, timeout_s: float = 2.0) -> None:
        """Wait until Red Pitaya reports trigger done (TD)."""
        deadline = time.monotonic() + timeout_s
        last_status = ""
        while time.monotonic() < deadline:
            last_status = self.query("ACQ:TRIG:STAT?").strip()
            if last_status.upper() == "TD":
                return
            time.sleep(0.01)
        raise RuntimeError(
            f"Timed out waiting for Red Pitaya trigger completion "
            f"(last status: {last_status or 'no response'})"
        )

    def wait_for_buffer_fill(self, timeout_s: float = 2.0) -> None:
        """Wait until Red Pitaya reports the acquisition buffer is full."""
        deadline = time.monotonic() + timeout_s
        last_status = ""
        while time.monotonic() < deadline:
            last_status = self.query("ACQ:TRIG:FILL?").strip()
            if last_status == "1":
                return
            time.sleep(0.01)
        raise RuntimeError(
            f"Timed out waiting for Red Pitaya acquisition buffer fill "
            f"(last status: {last_status or 'no response'})"
        )

    def read_slow(self, ain: int = 0) -> float:
        with self._lock:
            return float(self.query(f"ANALOG:PIN? AIN{ain}"))

    def configure_dio_output(self, pin: str = "DIO0_P") -> None:
        with self._lock:
            self.cmd(f"DIG:PIN:DIR OUT,{pin}")

    def set_dio(self, pin: str = "DIO0_P", state: bool = False) -> None:
        with self._lock:
            self.cmd(f"DIG:PIN {pin},{1 if state else 0}")

    @staticmethod
    def _parse_waveform(text: str) -> NDArray[np.float64]:
        cleaned = text.replace("{", "").replace("}", "")
        return np.fromstring(cleaned, sep=",", dtype=float)
