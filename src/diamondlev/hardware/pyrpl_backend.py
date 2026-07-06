from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


DEFAULT_PYRPL_PATH = Path(r"E:\Projects\pyrpl")
PYRPL_SCOPE_LENGTH = 2**14
MAX_ANALOG_OUTPUT_V = 1.0
PYRPL_DECIMATIONS = tuple(2**n for n in range(17))


class PyrplUnavailableError(RuntimeError):
    """Raised when the optional PyRPL backend cannot be loaded."""


def _prepare_pyrpl_path(pyrpl_path: str | None = None) -> list[Path]:
    paths: list[Path] = []
    if pyrpl_path:
        paths.append(Path(pyrpl_path))
    env_path = os.environ.get("DIAMONDLEV_PYRPL_PATH")
    if env_path:
        paths.append(Path(env_path))
    paths.append(DEFAULT_PYRPL_PATH)

    for path in paths:
        if path.exists() and str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return paths


def _load_pyrpl(pyrpl_path: str | None = None) -> Any:
    paths = _prepare_pyrpl_path(pyrpl_path)

    try:
        from pyrpl import Pyrpl  # type: ignore[import-not-found]
    except Exception as exc:  # PyRPL can fail here if its Qt binding is missing.
        searched = ", ".join(str(path) for path in paths)
        raise PyrplUnavailableError(
            "PyRPL is not available. Install pyrpl or set DIAMONDLEV_PYRPL_PATH. "
            f"Searched: {searched}. Import error: {exc}"
        ) from exc
    return Pyrpl


def _load_pyrpl_redpitaya(pyrpl_path: str | None = None) -> Any:
    paths = _prepare_pyrpl_path(pyrpl_path)
    _patch_pyrpl_zero_minbw()

    try:
        from pyrpl.redpitaya import RedPitaya as PyrplRedPitaya  # type: ignore[import-not-found]
    except Exception as exc:
        searched = ", ".join(str(path) for path in paths)
        raise PyrplUnavailableError(
            "PyRPL RedPitaya backend is not available. Install pyrpl or set "
            f"DIAMONDLEV_PYRPL_PATH. Searched: {searched}. Import error: {exc}"
        ) from exc
    return PyrplRedPitaya


def _patch_pyrpl_zero_minbw() -> None:
    try:
        from pyrpl.attributes import FilterRegister  # type: ignore[import-not-found]
    except Exception:
        return
    if getattr(FilterRegister, "_diamondlev_zero_minbw_patch", False):
        return

    original_maxshift = FilterRegister._MAXSHIFT

    def safe_maxshift(self: Any, obj: Any) -> int:
        try:
            minbw = float(self._MINBW(obj))
        except Exception:
            minbw = 0.0
        if minbw <= 0.0:
            return 32
        return original_maxshift(self, obj)

    FilterRegister._MAXSHIFT = safe_maxshift
    FilterRegister._diamondlev_zero_minbw_patch = True


class PyrplFastBackend:
    """Optional PyRPL-backed fast scope and IQ lock-in bridge.

    This intentionally does not replace the SCPI control path. SCPI still owns
    DIO, laser safety, and AIN0 monitor reads; PyRPL owns fast In1/In2 data and
    FPGA DSP modules.
    """

    def __init__(
        self,
        host: str,
        config: str | None = "",
        pyrpl_path: str | None = None,
        reloadfpga: bool | str = "auto",
        reloadserver: bool = False,
        timeout_s: float = 3.0,
    ) -> None:
        self.host = host
        self.config = config
        self.pyrpl_path = pyrpl_path
        self.reloadfpga = reloadfpga
        self.reloadserver = reloadserver
        self.timeout_s = timeout_s
        self.pyrpl: Any | None = None
        self.rp: Any | None = None
        self.scope_trigger_source = "immediately"
        self.scope_trigger_level_v = 0.0
        self.scope_hysteresis_v = 0.01
        self.scope_trigger_delay_s = 0.0
        self.scope_average = False

    @property
    def is_connected(self) -> bool:
        return self.rp is not None

    @staticmethod
    def _valid_decimation(decimation: int | float | None, default: int = 64) -> int:
        try:
            value = int(decimation) if decimation is not None else default
        except (TypeError, ValueError):
            value = default
        if value <= 0:
            value = default
        return min(PYRPL_DECIMATIONS, key=lambda option: abs(option - value))

    def _sanitize_scope_timing(self, decimation: int | float | None = None) -> int:
        if self.rp is None:
            raise RuntimeError("PyRPL backend is not connected")
        valid_decimation = self._valid_decimation(decimation, default=64)
        scope = self.rp.scope

        # PyRPL's public scope properties can call _setup(), and _setup() divides
        # trigger_delay by sampling_time for edge-triggered modes. If a stale
        # scope state has zero sampling_time/decimation, set the raw FPGA-facing
        # state to a safe immediate trigger before touching setup properties.
        try:
            scope._write(0x14, valid_decimation)
        except Exception:
            pass
        try:
            scope._trigger_source_register = "immediately"
        except Exception:
            pass
        try:
            scope._trigger_delay_register = int(getattr(scope, "data_length", PYRPL_SCOPE_LENGTH))
        except Exception:
            pass
        return valid_decimation

    def connect(self) -> None:
        PyrplRedPitaya = _load_pyrpl_redpitaya(self.pyrpl_path)
        self.pyrpl = None
        self.rp = PyrplRedPitaya(
            config=None,
            hostname=self.host,
            gui=False,
            reloadfpga=self.reloadfpga,
            reloadserver=self.reloadserver,
            timeout=self.timeout_s,
            autostart=True,
            silence_env=True,
        )
        scope = self.rp.scope
        valid_decimation = self._sanitize_scope_timing(64)
        scope.decimation = valid_decimation
        scope.input1 = "in1"
        scope.input2 = "in2"
        scope.average = False
        scope.rolling_mode = False
        scope.trigger_source = "immediately"

    def configure_scope(
        self,
        trigger_source: str = "immediately",
        trigger_level_v: float = 0.0,
        hysteresis_v: float = 0.01,
        trigger_delay_s: float = 0.0,
        average: bool = False,
    ) -> None:
        self.scope_trigger_source = trigger_source
        self.scope_trigger_level_v = float(trigger_level_v)
        self.scope_hysteresis_v = float(hysteresis_v)
        self.scope_trigger_delay_s = float(trigger_delay_s)
        self.scope_average = bool(average)
        if self.rp is not None:
            scope = self.rp.scope
            self._sanitize_scope_timing(64)
            scope.trigger_source = self.scope_trigger_source
            scope.threshold = self.scope_trigger_level_v
            scope.hysteresis = self.scope_hysteresis_v
            scope.trigger_delay = self.scope_trigger_delay_s
            scope.average = self.scope_average

    def close(self) -> None:
        if self.rp is not None:
            try:
                self.rp.endclient()
            except Exception:
                pass
        self.rp = None
        self.pyrpl = None

    def identify(self) -> str:
        return f"PyRPL monitor_server on {self.host}"

    def read_fast(
        self,
        decimation: int = 64,
        read_ch1: bool = True,
        read_ch2: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self.rp is None:
            raise RuntimeError("PyRPL backend is not connected")
        valid_decimation = self._valid_decimation(decimation)
        self._sanitize_scope_timing(valid_decimation)
        scope = self.rp.scope
        scope.input1 = "in1"
        scope.input2 = "in2"
        scope.decimation = valid_decimation
        scope.trigger_source = self.scope_trigger_source
        scope.threshold = self.scope_trigger_level_v
        scope.hysteresis = self.scope_hysteresis_v
        scope.trigger_delay = self.scope_trigger_delay_s
        scope.average = self.scope_average
        scope.rolling_mode = False
        timeout = max(0.25, PYRPL_SCOPE_LENGTH * valid_decimation / 125e6 + 0.2)
        traces = np.asarray(scope.single(timeout=timeout), dtype=float)
        ch1 = traces[0].copy() if read_ch1 and traces.shape[0] >= 1 else np.array([], dtype=float)
        ch2 = traces[1].copy() if read_ch2 and traces.shape[0] >= 2 else np.array([], dtype=float)
        return ch1, ch2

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
    ) -> None:
        if self.rp is None:
            raise RuntimeError("PyRPL backend is not connected")
        asg = getattr(self.rp, module)
        amplitude = min(MAX_ANALOG_OUTPUT_V, max(0.0, abs(float(amplitude_v))))
        offset = min(MAX_ANALOG_OUTPUT_V, max(-MAX_ANALOG_OUTPUT_V, float(offset_v)))
        asg.setup(
            waveform=waveform,
            frequency=float(frequency_hz),
            amplitude=amplitude,
            offset=offset,
            trigger_source=trigger_source,
            output_direct=output_direct,
            start_phase=float(start_phase_deg),
        )

    def stop_asg(self, module: str = "asg0") -> None:
        if self.rp is None:
            raise RuntimeError("PyRPL backend is not connected")
        asg = getattr(self.rp, module)
        asg.output_direct = "off"
        asg.trigger_source = "off"
        asg.amplitude = 0.0

    def configure_lockin(
        self,
        module: str = "iq0",
        input_signal: str = "in1",
        frequency_hz: float = 1000.0,
        bandwidth_hz: float = 100.0,
        phase_deg: float = 0.0,
        gain: float = 1.0,
        output_signal: str = "quadrature",
        output_direct: str = "off",
        amplitude_v: float = 0.0,
    ) -> None:
        if self.rp is None:
            raise RuntimeError("PyRPL backend is not connected")
        iq = getattr(self.rp, module)
        iq.input = input_signal
        iq.frequency = float(frequency_hz)
        iq.bandwidth = [float(bandwidth_hz), float(bandwidth_hz)]
        iq.phase = float(phase_deg)
        iq.gain = float(gain)
        iq.output_signal = output_signal
        iq.output_direct = output_direct
        iq.amplitude = float(amplitude_v)

    def configure_pid(
        self,
        module: str = "pid0",
        input_signal: str = "in1",
        output_direct: str = "off",
        setpoint_v: float = 0.0,
        p_gain: float = 0.0,
        i_hz: float = 0.0,
        min_voltage_v: float = -1.0,
        max_voltage_v: float = 1.0,
        paused: bool = True,
    ) -> None:
        if self.rp is None:
            raise RuntimeError("PyRPL backend is not connected")
        pid = getattr(self.rp, module)
        min_voltage = max(-MAX_ANALOG_OUTPUT_V, min(MAX_ANALOG_OUTPUT_V, float(min_voltage_v)))
        max_voltage = max(-MAX_ANALOG_OUTPUT_V, min(MAX_ANALOG_OUTPUT_V, float(max_voltage_v)))
        if min_voltage > max_voltage:
            min_voltage, max_voltage = max_voltage, min_voltage
        pid.setup(
            input=input_signal,
            output_direct=output_direct,
            setpoint=float(setpoint_v),
            p=float(p_gain),
            i=float(i_hz),
            min_voltage=min_voltage,
            max_voltage=max_voltage,
            paused=bool(paused),
        )

    def read_lockin_trace(
        self,
        iq_module: str = "iq0",
        decimation: int = 8192,
        duration_s: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self.rp is None:
            raise RuntimeError("PyRPL backend is not connected")
        scope = self.rp.scope
        scope.input1 = iq_module
        scope.input2 = "off"
        if duration_s is not None:
            scope.duration = max(1e-6, float(duration_s))
        else:
            scope.decimation = self._valid_decimation(decimation, default=8192)
        scope.trigger_source = "immediately"
        scope.rolling_mode = False
        timeout = max(0.5, max(1e-6, float(scope.duration)) + 0.2)
        trace = np.asarray(scope.single(timeout=timeout), dtype=float)
        return np.asarray(scope.times, dtype=float), trace[0].copy()
