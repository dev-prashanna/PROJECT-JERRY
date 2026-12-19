"""Phone speaker, face, flashlight and GPS; network work stays off Qt's UI thread."""
from __future__ import annotations

from PySide6.QtCore import QThread, QTimer, Signal, Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFrame,
                              QHBoxLayout, QLabel, QPushButton, QVBoxLayout)
from phone_camera.performance import EMOTIONS


class _PhoneOperation(QThread):
    result = Signal(object)
    failed = Signal(str)

    def __init__(self, operation, parent):
        super().__init__(parent)
        self.operation = operation

    def run(self):
        try:
            self.result.emit(self.operation())
        except Exception as exc:
            self.failed.emit(str(exc))


class PhonePanel(QFrame):
    test_reply_requested = Signal(str)

    def __init__(self, agent, parent=None):
        super().__init__(parent)
        self.agent = agent
        self.client = getattr(agent, 'phone_client', None)
        self._worker = None
        self._state = {}
        self._closed = False
        self.setObjectName('PhonePanel')
        self.setStyleSheet('#PhonePanel { border: 1px solid #2c3140; border-radius: 8px; }')
        title = QLabel('Phone & face')
        title.setStyleSheet('font-weight: 600')
        self.speaker = QComboBox()
        self.speaker.addItem('Phone speaker', 'phone')
        self.speaker.addItem('Computer speaker', 'computer')
        player = getattr(agent, 'player', None)
        self.speaker.setCurrentIndex(0 if getattr(player, 'output_target', '') == 'phone' else 1)
        self.speaker.currentIndexChanged.connect(self._speaker_changed)
        self.llm_emotions = QCheckBox('LLM expressions')
        self.llm_emotions.setChecked(bool(getattr(agent, 'phone_face_emotions', True)))
        self.llm_emotions.setToolTip('The main reply model chooses facial emotion in the same response. Off uses text/emoji rules. Changes apply to new replies.')
        self.llm_emotions.toggled.connect(lambda enabled: setattr(self.agent, 'phone_face_emotions', enabled))
        self.visual_emotions = QCheckBox('Camera emotion')
        self.visual_emotions.setChecked(bool(getattr(agent, 'face_emotion_enabled', True)))
        self.visual_emotions.setToolTip('Use a fresh, confident facial-expression cue from the front camera in replies.')
        self.visual_emotions.toggled.connect(lambda enabled: setattr(self.agent, 'face_emotion_enabled', enabled))
        self.torch = QPushButton('Flashlight on')
        self.torch.clicked.connect(lambda: self._start(lambda: self.client.set_torch(not self._state.get('torch_on', False))))
        self.gps = QPushButton('Enable GPS')
        self.gps.clicked.connect(lambda: self._start(lambda: self.client.set_location(not self._state.get('location_enabled', False))))
        self.status = QLabel('Connecting to phone…' if self.client else 'Phone not configured')
        self.status.setWordWrap(True)
        self.location = QLabel('GPS: off')
        self.location.setWordWrap(True)
        self.location.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.face_status = QLabel('Face: waiting for connection')
        self.face_status.setWordWrap(True)
        self.delivery_status = QLabel('Replies use the selected speaker. Enable Speak replies in Voice controls.')
        self.delivery_status.setWordWrap(True)
        self.delivery_status.setStyleSheet('color: #7f8798; font-size: 11px;')
        self.visual_status = QLabel('Observed face: starting…')
        self.visual_status.setWordWrap(True)
        self.visual_status.setStyleSheet('color: #7f8798; font-size: 11px;')
        self.emotion = QComboBox()
        for emotion in EMOTIONS: self.emotion.addItem(emotion.capitalize(), emotion)
        self.emotion.setToolTip('Manual expression; the next spoken reply applies its own expression.')
        self.intensity = self._amount(.7, 'Expression intensity, 0–1')
        self.blush = self._amount(0., 'Blush amount, 0–1')
        self.apply_face = QPushButton('Apply face')
        self.apply_face.clicked.connect(self._apply_expression)
        self.blink = QPushButton('Blink')
        self.blink.clicked.connect(lambda: self._start(lambda: self.client.gesture('blink')))
        self.wink = QPushButton('Wink')
        self.wink.clicked.connect(lambda: self._start(lambda: self.client.gesture('wink_left')))
        self.reset_face = QPushButton('Reset face')
        self.reset_face.clicked.connect(lambda: self._start(self.client.reset_face))
        self.test_reply = QPushButton('Test LLM reply')
        self.test_reply.setToolTip('Ask the main conversational LLM for a short greeting, with phone speech and expression enabled.')
        self.test_reply.clicked.connect(lambda: self.test_reply_requested.emit(
            'Give me one short, cheerful greeting as Jerry and choose a happy facial expression.'))
        self._face_widgets = (self.emotion, self.intensity, self.blush, self.apply_face, self.blink, self.wink, self.reset_face)
        row = QHBoxLayout()
        for widget in (title, self.speaker, self.llm_emotions, self.visual_emotions): row.addWidget(widget)
        hardware = QHBoxLayout()
        hardware.addWidget(self.torch); hardware.addWidget(self.gps); hardware.addStretch()
        expression_row = QHBoxLayout()
        for widget in (self.emotion, QLabel('Intensity'), self.intensity, QLabel('Blush'), self.blush, self.apply_face):
            expression_row.addWidget(widget)
        gestures = QHBoxLayout()
        for widget in (self.blink, self.wink, self.reset_face, self.test_reply): gestures.addWidget(widget)
        layout = QVBoxLayout(self)
        layout.addLayout(row)
        layout.addWidget(self.status)
        layout.addWidget(self.face_status)
        layout.addWidget(self.visual_status)
        layout.addWidget(self.delivery_status)
        layout.addLayout(expression_row)
        layout.addLayout(gestures)
        layout.addLayout(hardware)
        layout.addWidget(self.location)
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._poll)
        self._timer.start()
        self._enable_controls()
        QTimer.singleShot(0, self._poll)

    def _amount(self, value, tooltip):
        spin = QDoubleSpinBox()
        spin.setRange(0., 1.); spin.setSingleStep(.1); spin.setDecimals(1); spin.setValue(value)
        spin.setToolTip(tooltip)
        return spin

    def _enable_controls(self):
        ready = not self._closed and self._worker is None
        face_ready = ready and self._state.get('face_api_version') == 1
        for widget in self._face_widgets: widget.setEnabled(face_ready)
        self.torch.setEnabled(ready and bool(self._state.get('torch_available')))
        self.gps.setEnabled(ready and bool(self._state))
        player = getattr(self.agent, 'player', None)
        self.speaker.setEnabled(ready and player is not None and hasattr(player, 'set_output_target'))
        self.llm_emotions.setEnabled(ready and player is not None)
        self.visual_emotions.setEnabled(getattr(self.agent, 'face_emotion', None) is not None)
        self.test_reply.setEnabled(face_ready and getattr(player, 'output_target', '') == 'phone')

    def _start(self, operation):
        if self._closed or self._worker is not None:
            return
        worker = _PhoneOperation(operation, self)
        worker.result.connect(self._apply)
        worker.failed.connect(self._error)
        worker.finished.connect(self._finished)
        self._worker = worker
        self._enable_controls()
        worker.start()

    def _poll(self):
        self._update_visual_status()
        if self.client:
            self._start(self.client.status)

    def _update_visual_status(self):
        service = getattr(self.agent, 'face_emotion', None)
        if service is None:
            self.visual_status.setText('Observed face: unavailable')
            return
        info = service.status()
        if not info['enabled']:
            self.visual_status.setText('Observed face: off')
        elif info['label']:
            self.visual_status.setText(
                f"Observed face: {info['label']} · {info['confidence']:.2f} confidence · {info['inference_ms']:.0f} ms")
        elif info['last_error']:
            self.visual_status.setText('Observed face: unavailable · ' + info['last_error'])
        else:
            self.visual_status.setText('Observed face: ' + info['state'])

    def _apply(self, state):
        if 'output_target' in state:
            self.status.setText('Speech output: ' + state['output_target'])
            return
        from phone_camera.control import location_summary
        self._state = state
        audio = state.get('audio_state', 'unknown')
        route = state.get('audio_route', 'unknown')
        self.status.setText(f"Connected · {state.get('camera_facing', 'unknown')} camera · audio {audio} · route {route} · volume {state.get('media_volume', '?')}"
            + (f" · {state['audio_error']}" if state.get('audio_error') else ''))
        face = state.get('face') or {}
        if state.get('face_api_version') == 1:
            text = f"Face: {face.get('emotion', 'neutral')} · {face.get('mode', 'idle')}"
            if face.get('mode') == 'speaking': text += f" · {face.get('playback_s', 0):.1f}s"
            self.face_status.setText(text)
        else:
            self.face_status.setText('Install phone app 1.4 for face controls and lip sync')
        self.location.setText(location_summary(state))
        self.torch.setText('Flashlight off' if state.get('torch_on') else 'Flashlight on')
        self.gps.setText('Disable GPS' if state.get('location_enabled') else 'Enable GPS')

    def show_delivery(self, metadata):
        delivery = metadata.get('phone_face_delivery') or {}
        if not delivery: return
        pose = delivery.get('expression') or {}
        source = 'main LLM' if delivery.get('source') == 'main_llm' else 'text rules'
        sync = 'phoneme lip sync' if delivery.get('timing_source') == 'kokoro_durations' else 'audio mouth motion'
        self.delivery_status.setText(f"Last reply: {pose.get('emotion', 'neutral')} · {source} · {sync}")
        observation = metadata.get('face_observation') or {}
        if observation.get('label'):
            self.delivery_status.setText(self.delivery_status.text() + f" · camera saw {observation['label']}")

    def _apply_expression(self):
        emotion, intensity, blush = self.emotion.currentData(), self.intensity.value(), self.blush.value()
        self._start(lambda: self.client.set_expression(emotion, intensity=intensity, blush=blush))

    def _error(self, message):
        self._state = {}
        self.status.setText(message)
        self.face_status.setText('Face: unavailable')
        self.location.setText('GPS: unavailable; no current phone location')

    def _finished(self):
        worker = self._worker
        self._worker = None
        if worker: worker.deleteLater()
        self._enable_controls()

    def _speaker_changed(self):
        target = self.speaker.currentData()
        def change():
            self.agent.player.set_output_target(target)
            return {'output_target': target}
        self._start(change)

    def shutdown(self):
        self._closed = True
        self._timer.stop()
        if self._worker:
            self._worker.wait(8000)
