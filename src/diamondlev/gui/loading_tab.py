"""Dual-camera Loading workspace for trap alignment and particle loading."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import Qt, QSettings, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from diamondlev.hardware.cameras import (
    BACKENDS,
    CameraCaptureThread,
    CameraDescriptor,
    CameraSettings,
    discover_backend,
)


class CameraDiscoveryThread(QThread):
    completed = pyqtSignal(str, object, object)

    def __init__(self, pane_id: str, backend_name: str) -> None:
        super().__init__()
        self.pane_id = pane_id
        self.backend_name = backend_name

    def run(self) -> None:
        devices, error = discover_backend(self.backend_name)
        self.completed.emit(self.pane_id, devices, error)


class CameraImageLabel(QLabel):
    clicked = pyqtSignal()

    def mousePressEvent(self, event: Any) -> None:
        self.clicked.emit()
        super().mousePressEvent(event)


class CameraView(QFrame):
    selected = pyqtSignal(str)
    backend_changed = pyqtSignal(str)
    start_requested = pyqtSignal(str)
    stop_requested = pyqtSignal(str)

    def __init__(self, pane_id: str, title: str) -> None:
        super().__init__()
        self.pane_id = pane_id
        self.setObjectName("cameraPane")
        self.setProperty("selected", False)
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(7)

        header = QHBoxLayout()
        name = QLabel(title)
        name.setObjectName("cameraTitle")
        self.status = QLabel("Stopped")
        self.status.setObjectName("mutedLabel")
        header.addWidget(name)
        header.addStretch()
        header.addWidget(self.status)
        root.addLayout(header)

        selectors = QHBoxLayout()
        self.backend_box = QComboBox()
        self.backend_box.addItems(BACKENDS)
        self.device_box = QComboBox()
        self.device_box.setEditable(True)
        self.device_box.addItem("Camera 0", "0")
        self.refresh_btn = QPushButton("Refresh")
        selectors.addWidget(self.backend_box, stretch=1)
        selectors.addWidget(self.device_box, stretch=2)
        selectors.addWidget(self.refresh_btn)
        root.addLayout(selectors)

        self.image_label = CameraImageLabel(
            "Select a backend and camera, then press Start"
        )
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(360, 300)
        self.image_label.setObjectName("cameraImage")
        self.image_label.setStyleSheet("background: #05080d; color: #7d8998;")
        root.addWidget(self.image_label, stretch=1)

        footer = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.start_btn.setObjectName("startButton")
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("stopButton")
        self.health = QLabel("0.0 fps | display skips 0")
        self.health.setObjectName("mutedLabel")
        footer.addWidget(self.start_btn)
        footer.addWidget(self.stop_btn)
        footer.addStretch()
        footer.addWidget(self.health)
        root.addLayout(footer)

        self.backend_box.currentTextChanged.connect(
            lambda _text: self.backend_changed.emit(self.pane_id)
        )
        self.refresh_btn.clicked.connect(lambda: self.backend_changed.emit(self.pane_id))
        self.start_btn.clicked.connect(lambda: self.start_requested.emit(self.pane_id))
        self.stop_btn.clicked.connect(lambda: self.stop_requested.emit(self.pane_id))
        self.image_label.clicked.connect(lambda: self.selected.emit(self.pane_id))
        self.backend_box.activated.connect(
            lambda _index: self.selected.emit(self.pane_id)
        )
        self.device_box.activated.connect(
            lambda _index: self.selected.emit(self.pane_id)
        )

    def mousePressEvent(self, event: Any) -> None:
        self.selected.emit(self.pane_id)
        super().mousePressEvent(event)

    def set_selected(self, selected: bool) -> None:
        self.setProperty("selected", selected)
        self.style().unpolish(self)
        self.style().polish(self)

    def selected_device_id(self) -> str:
        data = self.device_box.currentData()
        return str(data if data is not None else self.device_box.currentText()).strip()

    def set_devices(self, devices: list[CameraDescriptor]) -> None:
        previous = self.selected_device_id()
        self.device_box.clear()
        for descriptor in devices:
            self.device_box.addItem(descriptor.label, descriptor.device_id)
        if not devices:
            self.device_box.addItem("Camera 0 (manual)", "0")
        index = self.device_box.findData(previous)
        if index >= 0:
            self.device_box.setCurrentIndex(index)


@dataclass
class DisplaySettings:
    rotation: int = 0
    mirror_horizontal: bool = False
    mirror_vertical: bool = False
    crosshair: bool = True
    roi_enabled: bool = False
    roi_x_percent: int = 0
    roi_y_percent: int = 0
    roi_width_percent: int = 100
    roi_height_percent: int = 100


class LoadingTab(QWidget):
    """Two independent camera streams with one-frame display mailboxes."""

    def __init__(self, settings: QSettings | None = None) -> None:
        super().__init__()
        self.settings_store = settings or QSettings("DiamondLev", "DiamondLev")
        self.views = {
            "camera_1": CameraView("camera_1", "Camera 1"),
            "camera_2": CameraView("camera_2", "Camera 2"),
        }
        self.active_pane = "camera_1"
        self.capture_threads: dict[str, CameraCaptureThread | None] = {
            key: None for key in self.views
        }
        self.discovery_threads: dict[str, CameraDiscoveryThread | None] = {
            key: None for key in self.views
        }
        self.latest_images: dict[str, QImage | None] = {key: None for key in self.views}
        self.display_settings: dict[str, DisplaySettings] = {
            key: DisplaySettings() for key in self.views
        }
        self._build_ui()
        self._restore_settings()
        self._select_pane("camera_1")
        self.display_timer = QTimer(self)
        self.display_timer.setInterval(66)  # capped at about 15 GUI updates/s
        self.display_timer.timeout.connect(self._update_displays)
        self.display_timer.start()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        toolbar = QFrame()
        toolbar.setObjectName("plotPanel")
        bar = QHBoxLayout(toolbar)
        title = QLabel("Trap Loading Cameras")
        title.setObjectName("cameraTitle")
        self.start_both_btn = QPushButton("Start Both")
        self.start_both_btn.setObjectName("startButton")
        self.stop_both_btn = QPushButton("Stop Both")
        self.stop_both_btn.setObjectName("stopButton")
        self.snapshot_btn = QPushButton("Save Both Snapshots...")
        bar.addWidget(title)
        bar.addStretch()
        bar.addWidget(self.start_both_btn)
        bar.addWidget(self.stop_both_btn)
        bar.addWidget(self.snapshot_btn)
        root.addWidget(toolbar)

        body = QHBoxLayout()
        camera_area = QHBoxLayout()
        for view in self.views.values():
            camera_area.addWidget(view, stretch=1)
            view.selected.connect(self._select_pane)
            view.backend_changed.connect(self._discover)
            view.start_requested.connect(self.start_camera)
            view.stop_requested.connect(self.stop_camera)
        body.addLayout(camera_area, stretch=1)
        body.addWidget(self._build_settings_panel())
        root.addLayout(body, stretch=1)

        self.start_both_btn.clicked.connect(self.start_both)
        self.stop_both_btn.clicked.connect(self.stop_both)
        self.snapshot_btn.clicked.connect(self.save_snapshots)

    def _build_settings_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("rightPanel")
        panel.setFixedWidth(290)
        layout = QVBoxLayout(panel)
        layout.addWidget(QLabel("Selected camera"))
        self.active_box = QComboBox()
        self.active_box.addItem("Camera 1", "camera_1")
        self.active_box.addItem("Camera 2", "camera_2")
        self.active_box.currentIndexChanged.connect(
            lambda: self._select_pane(str(self.active_box.currentData()))
        )
        layout.addWidget(self.active_box)

        acquisition = QGroupBox("Acquisition")
        grid = QGridLayout(acquisition)
        self.auto_exposure_check = QCheckBox("Auto exposure")
        self.exposure_box = QDoubleSpinBox()
        self.exposure_box.setRange(1.0, 10_000_000.0)
        self.exposure_box.setDecimals(0)
        self.exposure_box.setSuffix(" us")
        self.exposure_box.setValue(10_000.0)
        self.gain_box = QDoubleSpinBox()
        self.gain_box.setRange(-20.0, 60.0)
        self.gain_box.setSuffix(" dB")
        self.fps_box = QDoubleSpinBox()
        self.fps_box.setRange(0.5, 500.0)
        self.fps_box.setValue(30.0)
        self.fps_box.setSuffix(" fps")
        grid.addWidget(self.auto_exposure_check, 0, 0, 1, 2)
        grid.addWidget(QLabel("Exposure"), 1, 0)
        grid.addWidget(self.exposure_box, 1, 1)
        grid.addWidget(QLabel("Gain"), 2, 0)
        grid.addWidget(self.gain_box, 2, 1)
        grid.addWidget(QLabel("Frame rate"), 3, 0)
        grid.addWidget(self.fps_box, 3, 1)
        layout.addWidget(acquisition)

        display = QGroupBox("Display")
        display_grid = QGridLayout(display)
        self.rotation_box = QComboBox()
        self.rotation_box.addItems(["0 deg", "90 deg", "180 deg", "270 deg"])
        self.mirror_h_check = QCheckBox("Mirror horizontal")
        self.mirror_v_check = QCheckBox("Mirror vertical")
        self.crosshair_check = QCheckBox("Crosshair")
        self.crosshair_check.setChecked(True)
        self.roi_check = QCheckBox("Crop to display ROI")
        self.roi_x_box = QSpinBox()
        self.roi_y_box = QSpinBox()
        self.roi_width_box = QSpinBox()
        self.roi_height_box = QSpinBox()
        for box in (
            self.roi_x_box,
            self.roi_y_box,
            self.roi_width_box,
            self.roi_height_box,
        ):
            box.setRange(0, 100)
            box.setSuffix(" %")
        self.roi_width_box.setValue(100)
        self.roi_height_box.setValue(100)
        display_grid.addWidget(QLabel("Rotation"), 0, 0)
        display_grid.addWidget(self.rotation_box, 0, 1)
        display_grid.addWidget(self.mirror_h_check, 1, 0, 1, 2)
        display_grid.addWidget(self.mirror_v_check, 2, 0, 1, 2)
        display_grid.addWidget(self.crosshair_check, 3, 0, 1, 2)
        display_grid.addWidget(self.roi_check, 4, 0, 1, 2)
        display_grid.addWidget(QLabel("ROI x / y"), 5, 0)
        roi_xy = QHBoxLayout()
        roi_xy.addWidget(self.roi_x_box)
        roi_xy.addWidget(self.roi_y_box)
        display_grid.addLayout(roi_xy, 5, 1)
        display_grid.addWidget(QLabel("ROI width / height"), 6, 0)
        roi_size = QHBoxLayout()
        roi_size.addWidget(self.roi_width_box)
        roi_size.addWidget(self.roi_height_box)
        display_grid.addLayout(roi_size, 6, 1)
        layout.addWidget(display)

        self.apply_btn = QPushButton("Apply to Selected Camera")
        self.apply_btn.setObjectName("startButton")
        self.status_label = QLabel(
            "Camera settings are independent. Vendor SDK controls are applied "
            "inside the camera capture thread."
        )
        self.status_label.setWordWrap(True)
        self.status_label.setObjectName("mutedLabel")
        layout.addWidget(self.apply_btn)
        layout.addWidget(self.status_label)
        layout.addStretch()
        self.apply_btn.clicked.connect(self.apply_selected_settings)
        self.auto_exposure_check.toggled.connect(
            lambda checked: self.exposure_box.setEnabled(not checked)
        )
        return panel

    def _select_pane(self, pane_id: str) -> None:
        if pane_id not in self.views:
            return
        self.active_pane = pane_id
        for key, view in self.views.items():
            view.set_selected(key == pane_id)
        index = self.active_box.findData(pane_id)
        if index >= 0 and self.active_box.currentIndex() != index:
            self.active_box.blockSignals(True)
            self.active_box.setCurrentIndex(index)
            self.active_box.blockSignals(False)
        self._load_controls_from_pane(pane_id)

    def _camera_settings_from_controls(self) -> CameraSettings:
        return CameraSettings(
            exposure_us=self.exposure_box.value(),
            gain_db=self.gain_box.value(),
            frame_rate_hz=self.fps_box.value(),
            auto_exposure=self.auto_exposure_check.isChecked(),
        )

    def _display_settings_from_controls(self) -> DisplaySettings:
        return DisplaySettings(
            rotation=self.rotation_box.currentIndex() * 90,
            mirror_horizontal=self.mirror_h_check.isChecked(),
            mirror_vertical=self.mirror_v_check.isChecked(),
            crosshair=self.crosshair_check.isChecked(),
            roi_enabled=self.roi_check.isChecked(),
            roi_x_percent=self.roi_x_box.value(),
            roi_y_percent=self.roi_y_box.value(),
            roi_width_percent=max(self.roi_width_box.value(), 1),
            roi_height_percent=max(self.roi_height_box.value(), 1),
        )

    def _load_controls_from_pane(self, pane_id: str) -> None:
        prefix = f"loading/{pane_id}"
        self.auto_exposure_check.setChecked(
            self.settings_store.value(f"{prefix}/auto_exposure", False, type=bool)
        )
        self.exposure_box.setValue(float(self.settings_store.value(f"{prefix}/exposure_us", 10_000.0)))
        self.gain_box.setValue(float(self.settings_store.value(f"{prefix}/gain_db", 0.0)))
        self.fps_box.setValue(float(self.settings_store.value(f"{prefix}/fps", 30.0)))
        display = self.display_settings[pane_id]
        self.rotation_box.setCurrentIndex(display.rotation // 90)
        self.mirror_h_check.setChecked(display.mirror_horizontal)
        self.mirror_v_check.setChecked(display.mirror_vertical)
        self.crosshair_check.setChecked(display.crosshair)
        self.roi_check.setChecked(display.roi_enabled)
        self.roi_x_box.setValue(display.roi_x_percent)
        self.roi_y_box.setValue(display.roi_y_percent)
        self.roi_width_box.setValue(display.roi_width_percent)
        self.roi_height_box.setValue(display.roi_height_percent)

    def _restore_settings(self) -> None:
        backend_names = list(BACKENDS)
        for pane_id, view in self.views.items():
            prefix = f"loading/{pane_id}"
            backend = str(self.settings_store.value(f"{prefix}/backend", backend_names[0]))
            if backend in BACKENDS:
                view.backend_box.setCurrentText(backend)
            device_id = str(self.settings_store.value(f"{prefix}/device", "0"))
            view.device_box.setItemData(0, device_id)
            view.device_box.setEditText(device_id)
            self.display_settings[pane_id] = DisplaySettings(
                rotation=int(self.settings_store.value(f"{prefix}/rotation", 0)),
                mirror_horizontal=self.settings_store.value(f"{prefix}/mirror_h", False, type=bool),
                mirror_vertical=self.settings_store.value(f"{prefix}/mirror_v", False, type=bool),
                crosshair=self.settings_store.value(f"{prefix}/crosshair", True, type=bool),
                roi_enabled=self.settings_store.value(f"{prefix}/roi_enabled", False, type=bool),
                roi_x_percent=int(self.settings_store.value(f"{prefix}/roi_x", 0)),
                roi_y_percent=int(self.settings_store.value(f"{prefix}/roi_y", 0)),
                roi_width_percent=int(self.settings_store.value(f"{prefix}/roi_width", 100)),
                roi_height_percent=int(self.settings_store.value(f"{prefix}/roi_height", 100)),
            )

    def _persist_pane(self, pane_id: str, camera: CameraSettings) -> None:
        prefix = f"loading/{pane_id}"
        view = self.views[pane_id]
        display = self.display_settings[pane_id]
        values = {
            "backend": view.backend_box.currentText(),
            "device": view.selected_device_id(),
            "auto_exposure": camera.auto_exposure,
            "exposure_us": camera.exposure_us,
            "gain_db": camera.gain_db,
            "fps": camera.frame_rate_hz,
            "rotation": display.rotation,
            "mirror_h": display.mirror_horizontal,
            "mirror_v": display.mirror_vertical,
            "crosshair": display.crosshair,
            "roi_enabled": display.roi_enabled,
            "roi_x": display.roi_x_percent,
            "roi_y": display.roi_y_percent,
            "roi_width": display.roi_width_percent,
            "roi_height": display.roi_height_percent,
        }
        for key, value in values.items():
            self.settings_store.setValue(f"{prefix}/{key}", value)

    def _discover(self, pane_id: str) -> None:
        existing = self.discovery_threads.get(pane_id)
        if existing is not None and existing.isRunning():
            return
        view = self.views[pane_id]
        view.refresh_btn.setEnabled(False)
        view.status.setText("Discovering...")
        worker = CameraDiscoveryThread(pane_id, view.backend_box.currentText())
        self.discovery_threads[pane_id] = worker
        worker.completed.connect(self._discovery_complete)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _discovery_complete(
        self, pane_id: str, devices: list[CameraDescriptor], error: str | None
    ) -> None:
        view = self.views[pane_id]
        view.refresh_btn.setEnabled(True)
        view.set_devices(devices)
        if error:
            view.status.setText("SDK unavailable")
            self.status_label.setText(error)
        else:
            view.status.setText(f"{len(devices)} camera(s) found")
            self.status_label.setText(
                f"{view.backend_box.currentText()}: found {len(devices)} camera(s)."
            )
        self.discovery_threads[pane_id] = None

    def apply_selected_settings(self) -> None:
        pane_id = self.active_pane
        camera = self._camera_settings_from_controls()
        self.display_settings[pane_id] = self._display_settings_from_controls()
        self._persist_pane(pane_id, camera)
        worker = self.capture_threads.get(pane_id)
        if worker is not None and worker.isRunning():
            worker.update_settings(camera)
            self.status_label.setText(f"Settings queued for {self.views[pane_id].status.text()}.")
        else:
            self.status_label.setText("Settings saved; they will apply when the camera starts.")

    def _stored_camera_settings(self, pane_id: str) -> CameraSettings:
        if pane_id == self.active_pane:
            return self._camera_settings_from_controls()
        prefix = f"loading/{pane_id}"
        return CameraSettings(
            exposure_us=float(self.settings_store.value(f"{prefix}/exposure_us", 10_000.0)),
            gain_db=float(self.settings_store.value(f"{prefix}/gain_db", 0.0)),
            frame_rate_hz=float(self.settings_store.value(f"{prefix}/fps", 30.0)),
            auto_exposure=self.settings_store.value(f"{prefix}/auto_exposure", False, type=bool),
        )

    def start_camera(self, pane_id: str) -> None:
        existing = self.capture_threads.get(pane_id)
        if existing is not None and existing.isRunning():
            return
        view = self.views[pane_id]
        camera_settings = self._stored_camera_settings(pane_id)
        self._persist_pane(pane_id, camera_settings)
        worker = CameraCaptureThread(
            view.backend_box.currentText(), view.selected_device_id(), camera_settings
        )
        self.capture_threads[pane_id] = worker
        view.status.setText("Starting...")
        worker.finished.connect(
            lambda pane=pane_id, finished_worker=worker: self._capture_finished(
                pane, finished_worker
            )
        )
        worker.start()

    def stop_camera(self, pane_id: str, wait: bool = False) -> None:
        worker = self.capture_threads.get(pane_id)
        if worker is None:
            return
        worker.request_stop()
        if wait:
            worker.wait(2000)
        self.views[pane_id].status.setText("Stopping...")

    def _capture_finished(
        self, pane_id: str, finished_worker: CameraCaptureThread
    ) -> None:
        worker = self.capture_threads.get(pane_id)
        if worker is None or worker is not finished_worker:
            return
        health = worker.health()
        self.views[pane_id].status.setText(str(health["status"]))
        if health["error"]:
            self.status_label.setText(f"{pane_id}: {health['error']}")
        self.capture_threads[pane_id] = None

    def start_both(self) -> None:
        for pane_id in self.views:
            self.start_camera(pane_id)

    def stop_both(self, wait: bool = False) -> None:
        for pane_id in self.views:
            self.stop_camera(pane_id, wait=wait)

    @staticmethod
    def _to_qimage(frame: np.ndarray, backend_name: str, display: DisplaySettings) -> QImage:
        array = np.asarray(frame)
        if display.roi_enabled and array.ndim >= 2:
            full_height, full_width = array.shape[:2]
            x0 = int(full_width * min(display.roi_x_percent, 99) / 100)
            y0 = int(full_height * min(display.roi_y_percent, 99) / 100)
            x1 = int(
                full_width
                * min(display.roi_x_percent + max(display.roi_width_percent, 1), 100)
                / 100
            )
            y1 = int(
                full_height
                * min(display.roi_y_percent + max(display.roi_height_percent, 1), 100)
                / 100
            )
            array = array[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
        if display.rotation:
            array = np.rot90(array, k=display.rotation // 90)
        if display.mirror_horizontal:
            array = np.flip(array, axis=1)
        if display.mirror_vertical:
            array = np.flip(array, axis=0)
        array = np.ascontiguousarray(array)
        if array.dtype != np.uint8:
            finite = array[np.isfinite(array)]
            low = float(np.percentile(finite, 1)) if finite.size else 0.0
            high = float(np.percentile(finite, 99)) if finite.size else 1.0
            array = np.clip((array - low) * 255.0 / max(high - low, 1e-12), 0, 255).astype(np.uint8)
        height, width = array.shape[:2]
        if array.ndim == 2:
            image = QImage(array.data, width, height, array.strides[0], QImage.Format.Format_Grayscale8)
        elif array.shape[2] == 4:
            image = QImage(array.data, width, height, array.strides[0], QImage.Format.Format_RGBA8888)
        else:
            fmt = (
                QImage.Format.Format_BGR888
                if backend_name == "OpenCV / UVC"
                else QImage.Format.Format_RGB888
            )
            image = QImage(array.data, width, height, array.strides[0], fmt)
        return image.copy()

    def _render_image(self, pane_id: str, image: QImage) -> None:
        view = self.views[pane_id]
        target = view.image_label.size()
        pixmap = QPixmap.fromImage(image).scaled(
            target,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        if self.display_settings[pane_id].crosshair:
            painter = QPainter(pixmap)
            painter.setPen(QPen(QColor(60, 255, 145, 190), 1))
            cx, cy = pixmap.width() // 2, pixmap.height() // 2
            painter.drawLine(cx, 0, cx, pixmap.height())
            painter.drawLine(0, cy, pixmap.width(), cy)
            painter.end()
        view.image_label.setPixmap(pixmap)

    def _update_displays(self) -> None:
        for pane_id, worker in self.capture_threads.items():
            if worker is None:
                continue
            frame, _sequence = worker.take_latest()
            health = worker.health()
            view = self.views[pane_id]
            view.status.setText(str(health["status"]))
            view.health.setText(
                f"{health['fps']:.1f} fps | display skips {health['dropped']}"
            )
            if frame is None:
                continue
            image = self._to_qimage(
                frame, view.backend_box.currentText(), self.display_settings[pane_id]
            )
            self.latest_images[pane_id] = image
            self._render_image(pane_id, image)

    def save_snapshots(self) -> None:
        if not any(image is not None for image in self.latest_images.values()):
            self.status_label.setText("No camera frames are available to save.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Save loading snapshots")
        if not folder:
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved: list[str] = []
        for pane_id, image in self.latest_images.items():
            if image is None:
                continue
            path = Path(folder) / f"diamondlev_loading_{pane_id}_{stamp}.png"
            if image.save(str(path), "PNG"):
                saved.append(path.name)
        self.status_label.setText(f"Saved {len(saved)} snapshot(s): {', '.join(saved)}")

    def shutdown(self) -> None:
        """Stop both SDK streams and wait for device handles to close."""
        self.display_timer.stop()
        self.stop_both(wait=False)
        for worker in self.capture_threads.values():
            if worker is not None:
                worker.request_stop()
                worker.wait(2500)
        for worker in self.discovery_threads.values():
            if worker is not None and worker.isRunning():
                worker.requestInterruption()
                worker.wait(5000)
