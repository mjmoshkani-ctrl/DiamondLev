from __future__ import annotations

import logging
import time

import numpy as np
from numpy.typing import NDArray

from diamondlev.fpga.diamondlev_client import DiamondLevFpgaClient
from diamondlev.fpga.registers import ADC_CLOCK_HZ, DEFAULT_MONITOR_PORT, nearest_decimation

logger = logging.getLogger("diamondlev")


class NativeFpgaError(RuntimeError):
    """Raised when the native FPGA backend cannot perform an operation."""


class NativeFpgaBackend:
    """DiamondLev-native Red Pitaya backend.

    This backend is now the single hardware path for DiamondLev:
    fast scope streaming, DIO laser enable, slow AIN monitor reads,
    ASG laser modulation, and future feedback/PID all go through the
    DiamondLev server on port 2222.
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
        self.startup_mode = "manual"
        self.startup_message = ""
        self.decimation = 64
        self.frame_length = 16_384
        self.stream_chunk_length = 2_048
        self.stream_running = False
        self.stream_decimation: int | None = None
        self.stream_channels: int | None = None
        self.last_stream_start_sample_index: int | None = None
        self.last_stream_end_sample_index: int | None = None
        self.last_stream_frame_length: int = 0
        self.trigger_source = "immediately"
        self.trigger_level_v = 0.0
        self.trigger_mode = "auto"
        self.trigger_pretrigger = 0.30
        self.trigger_timeout_ms = 1000
        self.average = False
        self.server_version: str | None = None
        self.server_capabilities: set[str] = set()
        self.client = DiamondLevFpgaClient(host, port=port, timeout_s=timeout_s)

    @property
    def is_connected(self) -> bool:
        return self.client.is_connected

    def connect(self) -> None:
        try:
            self.client.connect()
            if not self.client.ping():
                raise NativeFpgaError("DiamondLev FPGA server did not respond to PING")
            self.server_version = self.client.version()
            self.server_capabilities = self.client.capabilities()
            self.startup_message = (
                f"Native FPGA connected to DiamondLev board server on port {self.port}"
            )
            logger.info(
                "native fpga connected host=%s port=%s startup_mode=%s",
                self.host,
                self.port,
                self.startup_mode,
            )
        except Exception as exc:
            self.client.close()
            raise NativeFpgaError(f"Native FPGA connection failed: {exc}") from exc

    def close(self) -> None:
        try:
            if self.client.is_connected and self.stream_running:
                self.client.stop_stream()
        except Exception:
            logger.exception("native fpga stop_stream failed during close")
        finally:
            self.stream_running = False
            self.client.close()

    def safe_shutdown(self, laser_pin: str = "DIO1_P") -> None:
        """Put all DiamondLev-controlled hardware into its safe idle state.

        SAFE_SHUTDOWN is atomic on current board servers.  The legacy fallback
        deliberately attempts every output even when an earlier command fails.
        """
        errors: list[str] = []
        try:
            self.client.safe_shutdown()
            self.stream_running = False
            return
        except Exception as exc:
            if "UNKNOWN_COMMAND" not in str(exc):
                errors.append(str(exc))

        for description, command in (
            ("OUT1", lambda: self.client.stop_asg("out1")),
            ("OUT2", lambda: self.client.stop_asg("out2")),
            (laser_pin, lambda: self.client.set_dio(laser_pin, False)),
            ("stream", self.client.stop_stream),
        ):
            try:
                command()
            except Exception as exc:
                errors.append(f"{description}: {exc}")
        self.stream_running = False
        if errors:
            raise NativeFpgaError("Safe shutdown incomplete: " + "; ".join(errors))

    def recover_connection(self) -> None:
        """Reconnect after a transient native-server or TCP failure."""
        logger.info("native fpga recovery reconnect host=%s port=%s", self.host, self.port)
        self.stream_running = False
        self.stream_decimation = None
        self.stream_channels = None
        self.last_stream_start_sample_index = None
        self.last_stream_end_sample_index = None
        self.last_stream_frame_length = 0
        self.client.close()
        self.connect()

    def identify(self) -> str:
        if self.client.is_connected:
            return self.client.identify()
        return f"DiamondLev native FPGA backend on {self.host}:{self.port}"

    def status(self) -> str:
        return self.client.status()

    def configure_scope(
        self,
        trigger_source: str = "immediately",
        trigger_level_v: float = 0.0,
        hysteresis_v: float = 0.01,
        trigger_delay_s: float = 0.0,
        average: bool = False,
        trigger_mode: str = "auto",
        pretrigger: float = 0.30,
        timeout_ms: int = 1000,
    ) -> None:
        self.trigger_source = trigger_source
        self.trigger_level_v = float(trigger_level_v)
        self.trigger_mode = str(trigger_mode).lower()
        self.trigger_pretrigger = max(0.0, min(0.95, float(pretrigger)))
        self.trigger_timeout_ms = max(10, min(30000, int(timeout_ms)))
        self.average = bool(average)
        logger.debug(
            "native diamondlev scope settings trigger=%s level=%.6f hysteresis=%.6f delay=%.6f average=%s",
            trigger_source,
            self.trigger_level_v,
            float(hysteresis_v),
            float(trigger_delay_s),
            self.average,
        )

    def read_fast(
        self,
        decimation: int = 64,
        read_ch1: bool = True,
        read_ch2: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        t0 = time.perf_counter()
        decimation = nearest_decimation(decimation)
        channels = (1 if read_ch1 else 0) | (2 if read_ch2 else 0)
        if channels == 0:
            return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

        try:
            self.decimation = decimation
            if self.trigger_source != "immediately":
                if self.stream_running:
                    self.client.stop_stream()
                    self.stream_running = False
                self.last_stream_start_sample_index = None
                self.last_stream_end_sample_index = None
                self.last_stream_frame_length = 0
                ch1, ch2 = self.client.read_triggered_scope(
                    decimation=decimation,
                    length=self.stream_chunk_length,
                    channels=channels,
                    source=self.trigger_source,
                    level_v=self.trigger_level_v,
                    pretrigger=self.trigger_pretrigger,
                    timeout_ms=self.trigger_timeout_ms,
                    mode=self.trigger_mode,
                )
                mode = f"triggered:{self.trigger_mode}"
            else:
                self._ensure_stream(decimation=decimation, channels=channels)
                frame = self.client.read_stream_frame(
                    chunk_length=self.stream_chunk_length,
                    channels=channels,
                )
                ch1, ch2 = frame.ch1, frame.ch2
                if (
                    frame.end_sample_index is not None
                    and frame.frame_length > 0
                    and frame.start_sample_index is not None
                    and frame.start_sample_index < 0
                ):
                    # Immediately after START_STREAM the ring still contains
                    # samples from the previous scope epoch.  Keep only samples
                    # written since this stream started.
                    valid_length = max(
                        0,
                        min(frame.frame_length, frame.end_sample_index + 1),
                    )
                    if valid_length:
                        ch1 = ch1[-valid_length:] if ch1.size else ch1
                        ch2 = ch2[-valid_length:] if ch2.size else ch2
                    else:
                        ch1 = np.array([], dtype=np.float64)
                        ch2 = np.array([], dtype=np.float64)
                actual_length = max(ch1.size, ch2.size)
                self.last_stream_start_sample_index = (
                    frame.end_sample_index - actual_length + 1
                    if frame.end_sample_index is not None and actual_length > 0
                    else None
                )
                self.last_stream_end_sample_index = frame.end_sample_index
                self.last_stream_frame_length = actual_length
                mode = "stream"

            logger.debug(
                "native fpga frame mode=%s decimation=%s fs=%.3f "
                "duration=%.6f dt=%.3f ms",
                mode,
                decimation,
                ADC_CLOCK_HZ / decimation,
                self.stream_chunk_length / (ADC_CLOCK_HZ / decimation),
                (time.perf_counter() - t0) * 1000.0,
            )
            return ch1, ch2
        except Exception as exc:
            logger.exception("native fpga read_fast failed")
            self.stream_running = False
            self.stream_decimation = None
            self.stream_channels = None
            raise NativeFpgaError(
                f"Native FPGA acquisition failed: {exc}"
            ) from exc

    def read_scope_frame(
        self,
        decimation: int = 64,
        read_ch1: bool = True,
        read_ch2: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        channels = (1 if read_ch1 else 0) | (2 if read_ch2 else 0)
        if channels == 0:
            return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
        if self.stream_running:
            self.client.stop_stream()
            self.stream_running = False
        return self.client.read_scope(
            decimation=nearest_decimation(decimation),
            length=self.frame_length,
            channels=channels,
        )

    def read_live_fft(
        self,
        length: int = 16_384,
        read_ch1: bool = True,
        read_ch2: bool = True,
        window: str = "hann",
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        channels = (1 if read_ch1 else 0) | (2 if read_ch2 else 0)
        if channels == 0:
            empty = np.array([], dtype=np.float64)
            return empty, empty, empty
        try:
            return self.client.read_fft(
                length=length,
                channels=channels,
                window=window,
            )
        except Exception as exc:
            raise NativeFpgaError(
                f"Native live FFT read failed: {exc}"
            ) from exc

    def read_slow(self, channel: int = 0) -> float:
        try:
            return self.client.get_ain(channel)
        except Exception as exc:
            raise NativeFpgaError(f"Native AIN{channel} read failed: {exc}") from exc

    def read_slow_stats(
        self,
        channel: int = 0,
        samples: int = 64,
        interval_us: int = 312,
    ) -> dict[str, float | int]:
        try:
            return self.client.get_ain_stats(
                channel,
                samples=samples,
                interval_us=interval_us,
            )
        except Exception as exc:
            raise NativeFpgaError(
                f"Native AIN{channel} statistics read failed: {exc}"
            ) from exc

    def set_dio(self, pin: str, state: bool) -> None:
        try:
            self.client.set_dio(pin, state)
        except Exception as exc:
            raise NativeFpgaError(f"Native DIO write failed for {pin}: {exc}") from exc

    def get_dio(self, pin: str) -> bool:
        try:
            return self.client.get_dio(pin)
        except Exception as exc:
            raise NativeFpgaError(f"Native DIO read failed for {pin}: {exc}") from exc

    def set_laser(self, enabled: bool, pin: str = "DIO1_P") -> None:
        self.set_dio(pin, enabled)
        actual = self.get_dio(pin)
        if actual != enabled:
            expected = "high" if enabled else "low"
            observed = "high" if actual else "low"
            raise NativeFpgaError(
                f"Laser enable pin {pin} did not latch {expected}; read back {observed}"
            )

    def _ensure_stream(self, decimation: int, channels: int) -> None:
        if channels == 0:
            return
        if (
            self.stream_running
            and self.stream_decimation == decimation
            and self.stream_channels == channels
        ):
            return

        if self.stream_running:
            self.client.stop_stream()
            self.stream_running = False

        message = self.client.start_stream(
            decimation=decimation,
            channels=channels,
            chunk_length=self.stream_chunk_length,
        )
        logger.info(
            "native fpga start_stream decimation=%s channels=%s chunk_length=%s message=%s",
            decimation,
            channels,
            self.stream_chunk_length,
            message,
        )
        self.stream_running = True
        self.stream_decimation = decimation
        self.stream_channels = channels

    def configure_iq(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError("Native IQ support is planned for diamondlev.fpga")

    def read_lockin(
        self,
        input_signal: str = "in1",
        frequency_hz: float = 1_000.0,
        bandwidth_hz: float = 100.0,
        phase_deg: float = 0.0,
        gain: float = 1.0,
        reference_source: str = "internal",
        integration_cycles: float = 10.0,
    ) -> dict[str, float]:
        input_name = str(input_signal).lower()
        if input_name not in ("in1", "in2"):
            raise NativeFpgaError(f"Unsupported lock-in input: {input_signal}")
        try:
            return self.client.read_lockin(
                input_channel=1 if input_name == "in1" else 2,
                frequency_hz=frequency_hz,
                bandwidth_hz=bandwidth_hz,
                phase_deg=phase_deg,
                gain=gain,
                reference_source=reference_source,
                integration_cycles=integration_cycles,
            )
        except Exception as exc:
            raise NativeFpgaError(f"Native lock-in read failed: {exc}") from exc

    def configure_pid(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError("Native PID support is planned for diamondlev.fpga")

    def configure_asg(
        self,
        module: str = "asg0",
        waveform: str = "sin",
        frequency_hz: float = 1000.0,
        amplitude_v: float = 0.1,
        offset_v: float = 0.0,
        output_direct: str = "out1",
        trigger_source: str = "immediately",
        start_phase_deg: float = 0.0,
        **_: object,
    ) -> None:
        # The current board server supports immediate continuous output on OUT1/OUT2.
        # trigger_source is accepted for GUI compatibility and ignored until future
        # triggered/burst ASG support is added.
        if output_direct in ("", "off", None):
            output = "out1" if str(module).lower() in ("asg0", "out1") else "out2"
        else:
            output = str(output_direct).lower()
        if output == "both":
            output = "out1"

        message = self.client.set_asg(
            output=output,
            waveform=str(waveform).lower(),
            frequency_hz=float(frequency_hz),
            amplitude_v=float(amplitude_v),
            offset_v=float(offset_v),
            phase_deg=float(start_phase_deg),
        )
        logger.info(
            "native fpga asg configured output=%s waveform=%s frequency_hz=%s amplitude_v=%s offset_v=%s phase_deg=%s message=%s",
            output,
            waveform,
            frequency_hz,
            amplitude_v,
            offset_v,
            start_phase_deg,
            message,
        )

    def stop_asg(self, module: str = "asg0", output_direct: str | None = None, **_: object) -> None:
        output = output_direct or ("out1" if str(module).lower() in ("asg0", "out1") else "out2")
        message = self.client.stop_asg(str(output).lower())
        logger.info("native fpga asg stopped output=%s message=%s", output, message)
