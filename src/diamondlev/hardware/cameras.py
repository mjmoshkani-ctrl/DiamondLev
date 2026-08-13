"""Vendor-neutral camera capture backends for the Loading workspace.

Third-party camera SDKs are imported lazily.  DiamondLev therefore starts even
when no camera package is installed, and each camera pane can use a different
backend in the same process.
"""

from __future__ import annotations

import platform
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any, Callable

import numpy as np
from PyQt6.QtCore import QThread


@dataclass(frozen=True)
class CameraDescriptor:
    backend: str
    device_id: str
    label: str


@dataclass(frozen=True)
class CameraSettings:
    exposure_us: float = 10_000.0
    gain_db: float = 0.0
    frame_rate_hz: float = 30.0
    auto_exposure: bool = False


class CameraBackend(ABC):
    """Small common interface implemented by optional vendor SDK adapters."""

    backend_name = "Unknown"

    @classmethod
    @abstractmethod
    def discover(cls) -> list[CameraDescriptor]:
        raise NotImplementedError

    @abstractmethod
    def open(self, device_id: str, settings: CameraSettings) -> None:
        raise NotImplementedError

    @abstractmethod
    def read(self) -> np.ndarray | None:
        """Return a uint8 mono/RGB/BGR frame, or None on a transient timeout."""

    @abstractmethod
    def apply_settings(self, settings: CameraSettings) -> None:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError


class OpenCvBackend(CameraBackend):
    backend_name = "OpenCV / UVC"

    @staticmethod
    def _cv2() -> Any:
        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "OpenCV camera support is not installed. Run: "
                "python -m pip install opencv-python"
            ) from exc
        return cv2

    @classmethod
    def discover(cls) -> list[CameraDescriptor]:
        cv2 = cls._cv2()
        devices: list[CameraDescriptor] = []
        api = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        # Camera enumeration is not portable in OpenCV. A bounded probe is the
        # most reliable cross-vendor fallback and runs only on Refresh.
        for index in range(8):
            if QThread.currentThread().isInterruptionRequested():
                break
            capture = cv2.VideoCapture(index, api)
            try:
                if capture.isOpened():
                    devices.append(
                        CameraDescriptor(cls.backend_name, str(index), f"USB camera {index}")
                    )
            finally:
                capture.release()
        return devices

    def __init__(self) -> None:
        self.capture: Any = None
        self._settings = CameraSettings()

    def open(self, device_id: str, settings: CameraSettings) -> None:
        cv2 = self._cv2()
        api = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        self.capture = cv2.VideoCapture(int(device_id), api)
        if not self.capture.isOpened():
            self.close()
            raise RuntimeError(f"Could not open OpenCV camera {device_id}")
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            self.capture.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 500)
        self.apply_settings(settings)

    def apply_settings(self, settings: CameraSettings) -> None:
        if self.capture is None:
            return
        cv2 = self._cv2()
        self.capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75 if settings.auto_exposure else 0.25)
        if not settings.auto_exposure:
            # DirectShow commonly uses log2(seconds); other drivers often
            # accept microseconds. Try the platform convention first.
            exposure = settings.exposure_us
            if platform.system() == "Windows":
                exposure = float(np.log2(max(settings.exposure_us, 1.0) / 1_000_000.0))
            self.capture.set(cv2.CAP_PROP_EXPOSURE, exposure)
        self.capture.set(cv2.CAP_PROP_GAIN, settings.gain_db)
        self.capture.set(cv2.CAP_PROP_FPS, settings.frame_rate_hz)
        self._settings = settings

    def read(self) -> np.ndarray | None:
        if self.capture is None:
            return None
        ok, frame = self.capture.read()
        return frame if ok else None

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None


class XimeaBackend(CameraBackend):
    backend_name = "Ximea xiAPI"

    @staticmethod
    def _xiapi() -> Any:
        try:
            from ximea import xiapi  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Ximea xiAPI Python support is unavailable. Install the Ximea "
                "Windows Software Package and its Python API."
            ) from exc
        return xiapi

    @classmethod
    def discover(cls) -> list[CameraDescriptor]:
        xiapi = cls._xiapi()
        probe = xiapi.Camera()
        count = int(probe.get_number_devices())
        return [
            CameraDescriptor(cls.backend_name, str(index), f"Ximea camera {index}")
            for index in range(count)
        ]

    def __init__(self) -> None:
        self.camera: Any = None
        self.image: Any = None

    def open(self, device_id: str, settings: CameraSettings) -> None:
        xiapi = self._xiapi()
        try:
            self.camera = xiapi.Camera(dev_id=int(device_id))
        except TypeError:
            if int(device_id) != 0:
                raise RuntimeError(
                    "This xiAPI version cannot select Ximea devices by index. "
                    "Use camera 0 or update the Ximea Python package."
                )
            self.camera = xiapi.Camera()
        self.camera.open_device()
        self.image = xiapi.Image()
        self.apply_settings(settings)
        self.camera.start_acquisition()

    def apply_settings(self, settings: CameraSettings) -> None:
        if self.camera is None:
            return
        try:
            self.camera.set_aeag(int(settings.auto_exposure))
        except Exception:
            pass
        if not settings.auto_exposure:
            self.camera.set_exposure(int(settings.exposure_us))
            self.camera.set_gain(float(settings.gain_db))
        try:
            self.camera.set_framerate(float(settings.frame_rate_hz))
        except Exception:
            pass

    def read(self) -> np.ndarray | None:
        if self.camera is None or self.image is None:
            return None
        try:
            self.camera.get_image(self.image, timeout=500)
            return np.asarray(self.image.get_image_data_numpy()).copy()
        except Exception as exc:
            if "timeout" in str(exc).lower():
                return None
            raise

    def close(self) -> None:
        if self.camera is None:
            return
        try:
            self.camera.stop_acquisition()
        except Exception:
            pass
        try:
            self.camera.close_device()
        finally:
            self.camera = None
            self.image = None


class BaslerBackend(CameraBackend):
    backend_name = "Basler pypylon"

    @staticmethod
    def _pylon() -> Any:
        try:
            from pypylon import pylon  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Basler support is unavailable. Install pylon, then run: "
                "python -m pip install pypylon"
            ) from exc
        return pylon

    @classmethod
    def discover(cls) -> list[CameraDescriptor]:
        pylon = cls._pylon()
        devices = pylon.TlFactory.GetInstance().EnumerateDevices()
        return [
            CameraDescriptor(
                cls.backend_name,
                str(device.GetSerialNumber()),
                f"{device.GetModelName()} ({device.GetSerialNumber()})",
            )
            for device in devices
        ]

    def __init__(self) -> None:
        self.camera: Any = None
        self._pylon_module: Any = None

    def open(self, device_id: str, settings: CameraSettings) -> None:
        pylon = self._pylon()
        self._pylon_module = pylon
        devices = pylon.TlFactory.GetInstance().EnumerateDevices()
        selected = next(
            (device for device in devices if str(device.GetSerialNumber()) == device_id),
            None,
        )
        if selected is None:
            raise RuntimeError(f"Basler camera {device_id} was not found")
        self.camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateDevice(selected))
        self.camera.Open()
        self.apply_settings(settings)
        self.camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

    @staticmethod
    def _set_node(camera: Any, name: str, value: Any) -> None:
        node = getattr(camera, name, None)
        if node is None:
            return
        try:
            node.SetValue(value)
        except Exception:
            # GenICam node names and availability differ by camera family.
            # Unsupported optional settings must not prevent image streaming.
            pass

    def apply_settings(self, settings: CameraSettings) -> None:
        if self.camera is None:
            return
        self._set_node(self.camera, "ExposureAuto", "Continuous" if settings.auto_exposure else "Off")
        if not settings.auto_exposure:
            self._set_node(self.camera, "ExposureTime", float(settings.exposure_us))
            self._set_node(self.camera, "Gain", float(settings.gain_db))
        self._set_node(self.camera, "AcquisitionFrameRateEnable", True)
        self._set_node(self.camera, "AcquisitionFrameRate", float(settings.frame_rate_hz))

    def read(self) -> np.ndarray | None:
        if self.camera is None:
            return None
        result = self.camera.RetrieveResult(
            500, self._pylon_module.TimeoutHandling_Return
        )
        try:
            if not result or not result.GrabSucceeded():
                return None
            return np.asarray(result.Array).copy()
        finally:
            if result is not None:
                result.Release()

    def close(self) -> None:
        if self.camera is None:
            return
        try:
            if self.camera.IsGrabbing():
                self.camera.StopGrabbing()
            self.camera.Close()
        finally:
            self.camera = None
            self._pylon_module = None


BACKENDS: dict[str, type[CameraBackend]] = {
    backend.backend_name: backend
    for backend in (OpenCvBackend, XimeaBackend, BaslerBackend)
}


def discover_backend(name: str) -> tuple[list[CameraDescriptor], str | None]:
    """Discover one backend without allowing an absent SDK to break the GUI."""
    backend = BACKENDS[name]
    try:
        return backend.discover(), None
    except Exception as exc:
        return [], str(exc)


class CameraCaptureThread(QThread):
    """Capture thread with a one-frame mailbox polled by the GUI timer."""

    def __init__(
        self,
        backend_name: str,
        device_id: str,
        settings: CameraSettings,
        backend_factory: Callable[[], CameraBackend] | None = None,
    ) -> None:
        super().__init__()
        self.backend_name = backend_name
        self.device_id = device_id
        self._settings = settings
        self._backend_factory = backend_factory or BACKENDS[backend_name]
        self._lock = threading.Lock()
        self._stop_requested = threading.Event()
        self._pending_settings: CameraSettings | None = None
        self._latest_frame: np.ndarray | None = None
        self._latest_sequence = 0
        self._consumed_sequence = 0
        self._status = "Starting"
        self._error = ""
        self._frames = 0
        self._dropped_mailbox_frames = 0
        self._started_at = 0.0

    def run(self) -> None:
        backend = self._backend_factory()
        try:
            backend.open(self.device_id, self._settings)
            self._started_at = time.monotonic()
            with self._lock:
                self._status = "Streaming"
            while not self._stop_requested.is_set():
                with self._lock:
                    pending = self._pending_settings
                    self._pending_settings = None
                if pending is not None:
                    backend.apply_settings(pending)
                    self._settings = pending
                frame = backend.read()
                if frame is None:
                    continue
                with self._lock:
                    if self._latest_sequence != self._consumed_sequence:
                        self._dropped_mailbox_frames += 1
                    self._latest_frame = frame
                    self._latest_sequence += 1
                    self._frames += 1
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
                self._status = "Error"
        finally:
            backend.close()
            with self._lock:
                if self._status != "Error":
                    self._status = "Stopped"

    def request_stop(self) -> None:
        self._stop_requested.set()

    def update_settings(self, settings: CameraSettings) -> None:
        with self._lock:
            self._pending_settings = replace(settings)

    def take_latest(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            if self._latest_sequence == self._consumed_sequence:
                return None, self._latest_sequence
            frame = self._latest_frame
            self._consumed_sequence = self._latest_sequence
            return frame, self._latest_sequence

    def health(self) -> dict[str, Any]:
        with self._lock:
            elapsed = max(time.monotonic() - self._started_at, 1e-9) if self._started_at else 0.0
            return {
                "status": self._status,
                "error": self._error,
                "fps": self._frames / elapsed if elapsed else 0.0,
                "frames": self._frames,
                "dropped": self._dropped_mailbox_frames,
            }
