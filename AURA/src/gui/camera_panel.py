"""Live camera preview panel.

Polls the agent's frame buffer on a Qt timer (never blocks the pipeline) and
flags the known "privacy shutter / black frames" failure mode loudly.  When
depth estimation is enabled the colourized Depth-Anything map is shown
beside the RGB preview, and the latest depth map is handed to the VLM.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSplitter, QVBoxLayout, QWidget

from src.gui.bridge import frame_to_pixmap

_BLANK_WARN_AFTER = 15


class CameraPanel(QFrame):
    def __init__(self, agent: Any, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._agent = agent
        self._blank_streak = 0
        self._warned = False
        self._latest_pixmap = None
        self._depth_pixmap = None
        self._depth = None
        self._depth_frame_id = None
        self._depth_frame_count = 0
        self._depth_fps = 0.0
        self._depth_fps_start = time.monotonic()
        self._last_preview_id = None

        self.setObjectName("CameraPanel")
        self.setStyleSheet(
            "#CameraPanel { border: 1px solid #2c3140; border-radius: 8px; }"
        )

        title = QLabel("Camera")
        title.setStyleSheet("font-weight: 600; color: #d5d9e0;")

        self.view = QLabel("starting camera…")
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view.setMinimumSize(200, 150)
        self.view.setStyleSheet("background: #10131a; color: #7f8798; border-radius: 6px;")

        self.depth_view = QLabel("depth off")
        self.depth_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.depth_view.setMinimumSize(200, 150)
        self.depth_view.setStyleSheet("background: #10131a; color: #7f8798; border-radius: 6px;")
        self.depth_view.setVisible(False)

        self.depth_title = QLabel("Depth")
        self.depth_title.setStyleSheet("font-weight: 600; color: #d5d9e0;")
        self.depth_title.setVisible(False)

        self.meta = QLabel("—")
        self.meta.setStyleSheet("color: #7f8798; font-size: 11px;")

        self.depth_meta = QLabel("")
        self.depth_meta.setStyleSheet("color: #7f8798; font-size: 11px;")

        self.warn = QLabel("")
        self.warn.setWordWrap(True)
        self.warn.setStyleSheet("color: #f2b544; font-size: 11px;")
        self.warn.setVisible(False)

        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        self._splitter.addWidget(self.view)
        self._splitter.addWidget(self.depth_view)
        self._splitter.setChildrenCollapsible(False)

        head = QHBoxLayout()
        head.addWidget(title)
        head.addWidget(self.depth_title)
        head.addStretch(1)
        head.addWidget(self.meta)
        head.addWidget(self.depth_meta)

        layout = QVBoxLayout(self)
        layout.addLayout(head)
        layout.addWidget(self._splitter, 1)
        layout.addWidget(self.warn)

        from src.gui.robot_navigation import RoverNavigator
        import os
        self.navigator = RoverNavigator(None, os.environ.get('VBMD_ROBOT_URL', 'http://192.168.1.89'))
        controls = QHBoxLayout()
        self.nav_start = QPushButton('Start rover navigation')
        self.nav_stop = QPushButton('STOP rover')
        self.nav_status = QLabel('Navigation stopped')
        self.nav_start.clicked.connect(self.navigator.start)
        self.nav_stop.clicked.connect(self.navigator.stop)
        controls.addWidget(self.nav_start)
        controls.addWidget(self.nav_stop)
        layout.addLayout(controls)
        layout.addWidget(self.nav_status)

        self._depth_service = None
        self._depth_loading = False
        self._init_depth()
        self.navigator.depth_service = self._depth_service

        self._face_overlay = None
        self._init_face_overlay()

        self._timer = QTimer(self)
        self._timer.setInterval(66)  # responsive preview without repainting every incoming frame
        self._timer.timeout.connect(self.refresh)
        self._timer.start()

    # ------------------------------------------------------------------
    def _init_depth(self) -> None:
        """Start the background depth worker if enabled."""
        cam = getattr(self._agent, "camera", None)
        if cam is None:
            return
        try:
            from config.settings import get_settings

            if not get_settings().depth.enabled:
                return
            from src.perception.depth_service import get_depth_service

            self._depth_service = get_depth_service(cam)
            self._depth_service.start()
            self.depth_view.setVisible(True)
            self.depth_title.setVisible(True)
        except Exception as exc:  # noqa: BLE001 - depth is optional
            print(f"[CameraPanel] depth disabled: {exc}")
            self._depth_service = None
            self.depth_view.setVisible(False)
            self.depth_title.setVisible(False)

    # ------------------------------------------------------------------
    def _init_face_overlay(self) -> None:
        """Start the background face detect/match worker if available."""
        cam = getattr(self._agent, "camera", None)
        engine = getattr(self._agent, "memory_engine", None)
        face_service = getattr(engine, "face_service", None) if engine else None
        if cam is None or face_service is None:
            return
        try:
            from src.perception.face_overlay_service import get_face_overlay_service

            face_fps = 5.0 if getattr(cam.settings, 'source', '') == 'phone' else 10.0
            self._face_overlay = get_face_overlay_service(cam, face_service, max_fps=face_fps)
            self._face_overlay.start()
        except Exception as exc:  # noqa: BLE001 - the overlay is cosmetic
            print(f"[CameraPanel] face overlay disabled: {exc}")
            self._face_overlay = None

    def refresh(self) -> None:
        try:
            self._refresh_safe()
        except Exception as exc:  # noqa: BLE001 - one bad frame must not spam
            self._timer.stop()
            self.view.setText("camera preview stopped (see terminal)")
            print(f"[CameraPanel] preview halted: {exc}")

    def _refresh_safe(self) -> None:
        cam = getattr(self._agent, "camera", None)
        if cam is None:
            self.view.setText("camera disabled")
            self.view.setPixmap(None)  # type: ignore[arg-type]
            return
        try:
            frame = cam.buffer.get(copy=True)
        except Exception:
            return
        if frame is None:
            self.view.setText("waiting for frames…")
            return
        if frame.frame_id == self._last_preview_id:
            self._refresh_depth(frame)
            return
        self._last_preview_id = frame.frame_id

        image = self._annotated(frame)
        self._latest_pixmap = frame_to_pixmap(image, self.view.width() or 320, self.view.height() or 240)
        if not self._latest_pixmap.isNull():
            self.view.setPixmap(self._latest_pixmap)

        faces = ""
        overlay = self._face_overlay.latest() if self._face_overlay else None
        if overlay is not None and self._face_overlay.running and overlay.faces and overlay.drawable():
            matched = sum(1 for f in overlay.faces if f.matched)
            faces = f" · {len(overlay.faces)} face(s)"
            if matched:
                faces += f", {matched} known"
        self.meta.setText(
            f"{frame.width}×{frame.height} · {frame.fps:.0f} fps · "
            f"age {frame.age_s:.2f}s · {frame.tag}{faces}"
        )

        self._refresh_depth(frame)

        # blank-frame heuristic: a solid-black image is almost always the
        # hardware privacy shutter being engaged, not a dark room.
        if frame.image.size and not frame.image.max():
            self._blank_streak += 1
            if self._blank_streak >= _BLANK_WARN_AFTER and not self._warned:
                self.warn.setText(
                    "Frames are uniformly black. The laptop camera privacy "
                    "shutter is likely engaged — toggle the physical switch."
                )
                self.warn.setVisible(True)
                self._warned = True
        else:
            self._blank_streak = 0
            self._warned = False
            self.warn.setVisible(False)

    def _annotated(self, frame: Any) -> Any:
        """Preview image with face boxes + names stamped on (best effort)."""
        if self._face_overlay is None or not self._face_overlay.running:
            return frame.image
        overlay = self._face_overlay.latest()
        if overlay is None or not overlay.faces or not overlay.drawable():
            return frame.image
        try:
            from src.perception.face_overlay_service import draw_face_boxes

            return draw_face_boxes(frame.image, overlay.faces)
        except Exception:  # noqa: BLE001 - never lose the preview
            return frame.image

    def _refresh_depth(self, frame: Any) -> None:
        """Pull the newest colourized depth map and render it beside RGB."""
        if self._depth_service is None:
            return
        if not self._depth_service.running:
            # The view can be toggled at runtime ("hide the depth map").
            self.depth_view.setText("depth off")
            self.depth_meta.setText("")
            return
        st = self._depth_service.status()
        if not st.get("loaded") and not self._depth_loading:
            self._depth_loading = True
            self.depth_view.setText("loading depth model…")
        depth = self._depth_service.latest()
        if depth is None:
            if st.get("last_error"):
                self.depth_view.setText(f"depth error:\n{st['last_error'][:60]}")
            return
        self._depth = depth
        if depth.frame_id != self._depth_frame_id:
            self._depth_frame_id = depth.frame_id
            grid = self.navigator.preview(depth)
            self._depth_frame_count += 1
            elapsed = time.monotonic() - self._depth_fps_start
            if elapsed >= 1.0:
                self._depth_fps = self._depth_frame_count / elapsed
                self._depth_frame_count = 0
                self._depth_fps_start = time.monotonic()
            import cv2
            overlay = depth.viz.copy()
            h, w = overlay.shape[:2]
            for index, (left, right, label) in enumerate(((.06,.34,'LEFT'),(.34,.66,'CENTER'),(.66,.94,'RIGHT'))):
                x1, x2 = int(left*w), int(right*w)
                color = (55,220,55) if grid.usable and index == grid.chosen else (220,220,220)
                cv2.rectangle(overlay, (x1,int(.20*h)), (x2,int(.70*h)), color, 2)
                score = f'{grid.costs[index]:.2f}' if grid.usable else '?'
                cv2.putText(overlay, f'{label} {score}', (x1+4,int(.20*h)+20),
                            cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)
            self._depth_pixmap = frame_to_pixmap(
                overlay, self.depth_view.width() or 320, self.depth_view.height() or 240
            )
            if not self._depth_pixmap.isNull():
                self.depth_view.setPixmap(self._depth_pixmap)
        self.depth_meta.setText(
            f"depth {self._depth_fps:.1f} fps · {depth.inference_ms:.0f}ms · {st.get('device', '')} · "
            f"age {depth.age_s:.2f}s"
        )
        state, grid = self.navigator.snapshot()
        scores = ' | '.join(f'{v:.2f}' for v in grid.costs) if grid.usable else 'waiting for usable depth'
        self.nav_status.setText(f'{state} · grid L/C/R: {scores}')

    # ------------------------------------------------------------------
    @property
    def latest_depth(self) -> Any:
        """Newest :class:`DepthFrame` (or None) — fed to the VLM."""
        return self._depth

    def shutdown(self) -> None:
        self._timer.stop()
        self.navigator.close()
        if self._depth_service is not None:
            try:
                self._depth_service.stop()
            except Exception:  # noqa: BLE001
                pass
        if self._face_overlay is not None:
            try:
                self._face_overlay.stop()
            except Exception:  # noqa: BLE001
                pass
