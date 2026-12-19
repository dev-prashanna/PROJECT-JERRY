"""Low-latency, local facial-expression cue for conversation turns.

The worker reuses exact-frame crops from the face overlay when available. It
keeps only a short, fresh label in memory; camera images never enter prompts.
"""
from __future__ import annotations

import threading
import time
import hashlib
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.utils.logger import get_logger

log = get_logger('face.emotion')

MODEL_NAME = 'enet_b0_8_best_afew'
MODEL_SHA256 = '7aa2ea31c1311f4f8aa9d3fdb085d418dd4e7a48c4b9ed41df8c044f91d0213f'
MODEL_URL = ('https://github.com/HSE-asavchenko/face-emotion-recognition/blob/main/'
             'models/affectnet_emotions/onnx/' + MODEL_NAME + '.onnx?raw=true')
LABELS = ('anger', 'contempt', 'disgust', 'fear', 'happiness', 'neutral', 'sadness', 'surprise')
WORDS = {
    'anger': 'angry', 'contempt': 'contemptuous', 'disgust': 'disgusted',
    'fear': 'fearful', 'happiness': 'happy', 'neutral': 'neutral',
    'sadness': 'sad', 'surprise': 'surprised',
}
PHONE_FACES = {
    'anger': 'angry', 'contempt': 'annoyed', 'disgust': 'annoyed',
    'fear': 'confused', 'happiness': 'happy', 'neutral': 'neutral',
    'sadness': 'sad', 'surprise': 'surprised',
}


class HSEmotionOnnxFast:
    """Official HSEmotion weights/preprocessing with a small CPU ORT session."""

    def __init__(self, model_dir: str | Path):
        import onnxruntime as ort
        self.path = self._model_path(Path(model_dir).expanduser())
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.path), sess_options=options,
                                            providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name

    @staticmethod
    def _valid(path: Path) -> bool:
        if not path.is_file():
            return False
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b''):
                digest.update(chunk)
        return digest.hexdigest() == MODEL_SHA256

    @classmethod
    def _model_path(cls, directory: Path) -> Path:
        target = directory / (MODEL_NAME + '.onnx')
        legacy = Path.home() / '.hsemotion' / (MODEL_NAME + '.onnx')
        if cls._valid(target):
            return target
        if cls._valid(legacy):
            return legacy
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        temp = target.with_suffix('.onnx.part')
        try:
            with urllib.request.urlopen(MODEL_URL, timeout=30) as source, temp.open('wb') as output:
                while chunk := source.read(1 << 20):
                    output.write(chunk)
            if not cls._valid(temp):
                raise ValueError('HSEmotion model checksum did not match the pinned weights')
            temp.replace(target)
            return target
        finally:
            temp.unlink(missing_ok=True)

    def predict_emotions(self, face_img, logits=False):
        import cv2
        image = cv2.resize(face_img, (224, 224)).astype(np.float32) / 255.
        image = (image - np.array([.485, .456, .406], dtype=np.float32)) / np.array(
            [.229, .224, .225], dtype=np.float32)
        tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None])
        scores = np.asarray(self.session.run(None, {self.input_name: tensor})[0][0], dtype=np.float32)
        if not logits:
            scores = np.exp(scores - np.max(scores))
            scores /= scores.sum()
        return LABELS[int(np.argmax(scores))], scores


def prompt_hint(observation: dict | None) -> str:
    """Only a whitelisted few-word cue reaches the response model."""
    label = (observation or {}).get('label')
    return f"The visible face appears {WORDS[label]}." if label in WORDS else ''


def phone_pose(observation: dict | None) -> dict | None:
    label = (observation or {}).get('label')
    if label not in PHONE_FACES:
        return None
    from phone_camera.performance import expression
    strength = max(.45, min(.8, float(observation.get('confidence', .6))))
    return expression(PHONE_FACES[label], strength)


class FaceEmotionService:
    def __init__(self, camera: Any, *, overlay: Any = None,
                 model_factory: Callable[[], Any] | None = None,
                 enabled: Callable[[], bool] = lambda: True,
                 model_dir: str | Path = '~/.aura/models/face', max_fps: float = 4.):
        self.camera, self.overlay = camera, overlay
        self.enabled, self.model_factory = enabled, model_factory
        self.model_dir = Path(model_dir).expanduser()
        self.min_interval = 1. / max(.5, min(float(max_fps), 10.))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._model = None
        self._detector = None
        self._latest: dict | None = None
        self._history: deque[np.ndarray] = deque(maxlen=3)
        self._last_frame_id = -1
        self._last_run = 0.
        self._state = 'starting'
        self._candidate: dict | None = None
        self.last_error: str | None = None
        self.frames_processed = 0
        self.last_inference_ms = 0.

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name='aura-face-emotion', daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 2.):
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)
        self._thread = None

    def snapshot(self, max_age_s: float = 1.5) -> dict | None:
        with self._lock:
            value = dict(self._latest) if self._latest is not None else None
        if value is None or time.monotonic() - value['observed_at'] > max_age_s:
            return None
        value['age_s'] = round(time.monotonic() - value['observed_at'], 3)
        return value

    def status(self) -> dict:
        value = self.snapshot()
        return {
            'running': self._thread is not None and self._thread.is_alive(),
            'enabled': bool(self.enabled()), 'model_ready': self._model is not None,
            'state': self._state if value is None else 'observed',
            'label': value['label'] if value else None,
            'confidence': value['confidence'] if value else None,
            'age_s': value['age_s'] if value else None,
            'frames': self.frames_processed,
            'inference_ms': round(self.last_inference_ms, 1),
            'candidate': self._candidate,
            'last_error': self.last_error,
        }

    def _clear(self, state: str):
        self._history.clear()
        with self._lock:
            self._latest = None
        self._state = state
        self._candidate = None

    def _load_model(self):
        if self._model is None:
            if self.model_factory is not None:
                self._model = self.model_factory()
            else:
                self._model = HSEmotionOnnxFast(self.model_dir)
            log.info('facial expression model ready (%s, CPU)', MODEL_NAME)

    def _next_crop(self):
        if self.overlay is not None:
            frame = self.overlay.latest()
            if frame is None or frame.age_s > .75:
                return None, None, 'no fresh face'
            if len(frame.faces) != 1 or len(frame.face_crops_rgb) != 1:
                return None, frame.frame_id, 'multiple faces' if len(frame.faces) > 1 else 'no face'
            crop = frame.face_crops_rgb[0]
            return crop, frame.frame_id, 'ready'

        # Headless / face-memory-disabled fallback: the same YuNet detector,
        # without allocating an SFace recognizer or another camera stream.
        frame = self.camera.buffer.latest_fresh(max_age_s=.75)
        if frame is None:
            return None, None, 'no fresh face'
        if frame.frame_id == self._last_frame_id:
            return None, frame.frame_id, 'unchanged'
        if self._detector is None:
            import cv2
            from src.memory.face_memory import YUNET_URL, _download
            path = self.model_dir / 'face_detection_yunet_2023mar.onnx'
            _download(YUNET_URL, path)
            self._detector = cv2.FaceDetectorYN.create(str(path), '',
                (frame.width, frame.height), score_threshold=.6, nms_threshold=.3, top_k=20)
        self._detector.setInputSize((frame.width, frame.height))
        _, faces = self._detector.detect(frame.image)
        if faces is None or len(faces) != 1:
            return None, frame.frame_id, 'multiple faces' if faces is not None and len(faces) > 1 else 'no face'
        from src.perception.face_overlay_service import _face_crop_rgb
        x, y, w, h = faces[0][:4]
        if min(w, h) < 40:
            return None, frame.frame_id, 'face too small'
        return _face_crop_rgb(frame.image, (x, y, x+w, y+h)), frame.frame_id, 'ready'

    def _process(self, crop: np.ndarray, frame_id: int):
        started = time.perf_counter()
        _, scores = self._model.predict_emotions(crop, logits=False)
        self.last_inference_ms = (time.perf_counter() - started) * 1000
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)[:len(LABELS)]
        if scores.size != len(LABELS) or not np.all(np.isfinite(scores)):
            self._clear('invalid prediction')
            return
        self._history.append(scores.copy())
        mean = np.mean(self._history, axis=0)
        order = np.argsort(mean)
        index = int(order[-1])
        confidence = float(mean[index])
        margin = confidence - float(mean[int(order[-2])])
        self._candidate = {'label': LABELS[index], 'confidence': round(confidence, 3),
                           'margin': round(margin, 3)}
        # A strong single frame reacts immediately; weaker evidence needs two.
        enough = (confidence >= .60 and margin >= .18) or (
            len(self._history) >= 2 and confidence >= .35 and margin >= .10)
        self.frames_processed += 1
        if not enough:
            with self._lock:
                self._latest = None
            self._state = 'uncertain'
            return
        with self._lock:
            self._latest = {
                'label': LABELS[index], 'confidence': round(confidence, 3),
                'frame_id': frame_id, 'observed_at': time.monotonic(),
            }
        self._state = 'observed'

    def _loop(self):
        while not self._stop.is_set():
            if not self.enabled():
                self._clear('disabled')
                self._stop.wait(.1)
                continue
            try:
                self._load_model()
                if time.monotonic() - self._last_run < self.min_interval:
                    self._stop.wait(.02)
                    continue
                crop, frame_id, state = self._next_crop()
                if state == 'unchanged':
                    self._stop.wait(.02)
                    continue
                if state != 'ready' or crop is None or crop.size == 0:
                    self._clear(state)
                    self._stop.wait(.05)
                    continue
                if frame_id == self._last_frame_id:
                    self._stop.wait(.02)
                    continue
                self._last_frame_id = frame_id
                self._last_run = time.monotonic()
                self._process(crop, frame_id)
                self.last_error = None
            except Exception as exc:
                self.last_error = str(exc)
                self._clear('error')
                log.warning('face emotion inference unavailable: %s', exc)
                self._stop.wait(1.)
