"""Continuous full-duplex microphone listener with barge-in.

Push-to-talk opens the microphone for exactly one utterance.  A full-duplex
assistant keeps it open and watches the room all the time::

    mic ─► 30 ms frames ─► VAD onset (180 ms) ─► buffer ─► configurable silence
                                                            │
                                          agent.handle_recording(...)

While AURA is generating, a new utterance cancels the unfinished reply. During
actual speaker playback, the listener uses a higher threshold to reject echo;
sustained speech (360 ms) then interrupts playback.

1. ``agent.interrupt()`` — playback drained, token generation cancelled,
   state moved straight to ``LISTENING``.
2. The utterance is captured from the pre-roll buffer, so the beginning of
   the user's sentence is never clipped.

Design rules (mirrors the rest of ``src/gui`` / ``src/speech``):

* The listener owns exactly one background thread and never blocks it on the
  pipeline — utterances are handed to ``dispatch`` (the agent's scheduler).
* Every timing is expressed in seconds and derived from the frame size, so
  the thresholds survive a different sample rate.
* ``start`` / ``stop`` / ``pause`` / ``resume`` are idempotent and safe to
  call from any thread.
"""

from __future__ import annotations

import threading
import time
import math
from typing import Any, Callable, Optional

import numpy as np

from config.settings import get_settings
from src.speech.audio_capture import Recording
from src.speech.vad import EnergyVAD, VADConfig
from src.utils.logger import get_logger

log = get_logger("duplex")

FRAME_MS = 30
#: Speech must be sustained this long before an utterance starts.
ONSET_S = 0.18
#: Onset while AURA is talking (higher bar: echo rejection).
BARGE_ONSET_S = 0.36
#: Multiplier applied to the VAD threshold while AURA is talking.
BARGE_THRESHOLD_GAIN = 3.0
#: Audio kept before the detected onset so the first word is not clipped.
PRE_ROLL_S = 0.35

class _MicSource:
    """Owns the ``sounddevice`` input stream and yields 30 ms frames."""

    def __init__(self, sample_rate: int):
        self.sample_rate = int(sample_rate)
        self._stream = None
        self._lock = threading.Lock()
        self.device_name = ""
        self.overflows = 0

    @property
    def frame_len(self) -> int:
        return max(1, int(self.sample_rate * FRAME_MS / 1000))

    def open(self) -> None:
        import sounddevice as sd

        with self._lock:
            if self._stream is not None:
                return
            from src.speech.audio_capture import AudioCapture

            index = AudioCapture().resolve_device()
            self.device_name = str(sd.query_devices(index)["name"])
            self._stream = sd.InputStream(
                device=index,
                channels=1,
                samplerate=self.sample_rate,
                dtype="float32",
                blocksize=0,
            )
            self._stream.start()

    def close(self) -> None:
        with self._lock:
            stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # pragma: no cover - device unplugged
                pass

    def read(self) -> np.ndarray:
        stream = self._stream
        if stream is None:
            return np.zeros(0, dtype=np.float32)
        block, overflowed = stream.read(self.frame_len)
        if overflowed:
            self.overflows += 1
        return np.asarray(block, dtype=np.float32).reshape(-1)


class DuplexListener:
    """Always-on microphone watcher that turns speech into agent turns."""

    def __init__(
        self,
        agent: Any,
        *,
        source: Any = None,
        dispatch: Optional[Callable[[Recording], Any]] = None,
        sample_rate: Optional[int] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._agent = agent
        self._clock = clock
        self._settings = get_settings().stt
        sr = int(sample_rate or self._settings.sample_rate)
        self.sample_rate = sr
        self.frame_s = FRAME_MS / 1000.0
        self.end_silence_s = max(self.frame_s, float(self._settings.silence_timeout_s))
        self.max_utterance_s = max(1.0, float(self._settings.max_utterance_s))
        self._source = source if source is not None else _MicSource(sr)
        self._dispatch = dispatch

        # Two detectors: normal listen, and a stricter one used while AURA is
        # talking so its own voice does not count as a user interruption.
        self._vad = EnergyVAD(
            VADConfig(
                threshold=max(0.012, self._settings.vad_threshold * 0.02),
                silence_frames_required=max(1, math.ceil(self.end_silence_s / self.frame_s)),
                min_speech_frames=max(1, int(ONSET_S / self.frame_s)),
                frame_ms=FRAME_MS,
            )
        )
        base_threshold = self._vad.config.threshold
        self._vad_barge = EnergyVAD(
            VADConfig(
                threshold=base_threshold * BARGE_THRESHOLD_GAIN,
                silence_frames_required=max(1, math.ceil(self.end_silence_s / self.frame_s)),
                min_speech_frames=max(1, int(BARGE_ONSET_S / self.frame_s)),
                frame_ms=FRAME_MS,
            )
        )

        self._thread: Optional[threading.Thread] = None
        self._run = threading.Event()      # thread alive
        self._paused = threading.Event()   # alive but not reading audio
        self._lock = threading.Lock()

        self._preroll: list[np.ndarray] = []
        self._buffer: list[np.ndarray] = []
        self._in_utterance = False
        self._speech_run = 0
        self._silence_run = 0
        self._speech_frames = 0
        self._was_speaking = False

        self.utterances = 0
        self.barges = 0
        self.dispatched = 0
        self.last_dispatch_at = 0.0
        self.last_error: Optional[str] = None
        self.last_level = 0.0
        self.last_duration_s = 0.0
        self.last_truncated = False

    # -- lifecycle -------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._run.is_set() and self._thread is not None and self._thread.is_alive()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    def start(self) -> None:
        with self._lock:
            if self.running:
                self._paused.clear()
                return
            try:
                self._source.open()
            except Exception as exc:  # noqa: BLE001 - surfaced, never fatal
                self.last_error = str(exc)
                log.warning("duplex microphone unavailable: %s", exc)
                return
            self._reset_utterance_state()
            self.last_error = None
            self._paused.clear()
            self._run.set()
            self._thread = threading.Thread(
                target=self._loop, name="aura-duplex", daemon=True
            )
            self._thread.start()
            log.info("duplex listener started (%d Hz)", self.sample_rate)

    def stop(self, timeout_s: float = 2.0) -> None:
        with self._lock:
            self._run.clear()
            self._paused.clear()
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)
        try:
            self._source.close()
        except Exception:  # pragma: no cover
            pass
        self._reset_utterance_state()
        log.info("duplex listener stopped (%d utterances)", self.utterances)

    def pause(self) -> None:
        """Stop reading audio but keep the thread and device open."""
        if self.running:
            self._paused.set()

    def resume(self) -> None:
        if self.running:
            self._paused.clear()

    # -- main loop -------------------------------------------------------
    def _loop(self) -> None:
        frame_len = getattr(self._source, "frame_len", self.sample_rate * FRAME_MS // 1000)
        while self._run.is_set():
            if self._paused.is_set():
                self._reset_utterance_state()
                time.sleep(0.05)
                continue
            try:
                frame = self._source.read()
            except Exception as exc:  # noqa: BLE001 - device gone
                self.last_error = str(exc)
                log.warning("duplex read failed: %s", exc)
                time.sleep(0.2)
                continue
            if frame.size == 0:
                time.sleep(0.01)
                continue
            if frame.size < frame_len:
                # partial block: pad so every VAD decision uses a full frame
                frame = np.pad(frame, (0, frame_len - frame.size))
            try:
                self._on_frame(frame)
            except Exception as exc:  # noqa: BLE001 - never kill the listener
                self.last_error = str(exc)
                log.exception("duplex frame handling failed")

    def _on_frame(self, frame: np.ndarray) -> None:
        player = getattr(self._agent, "player", None)
        agent_state = self._agent_state()
        speaking_state = (
            agent_state == "SPEAKING"
            and bool(getattr(player, "is_playing", False))
        )
        vad = self._vad_barge if speaking_state else self._vad
        self.last_level = vad.rms(frame)
        # Use the shared VAD's adaptive noise floor and optional WebRTC check.
        # The old OR condition treated ordinary mic noise as speech whenever it
        # exceeded the fixed threshold, so an utterance often ran to its 20 s
        # hard limit and ambient noise repeatedly interrupted Codex/TTS.
        speech = vad.frame_is_speech(frame, self.sample_rate)

        # --- barge-in: AURA is talking and the user talks over it --------
        if speaking_state and not self._in_utterance:
            if self._count_speech(speech) * self.frame_s >= BARGE_ONSET_S:
                self.barges += 1
                log.info("barge-in after %.2fs of user speech", BARGE_ONSET_S)
                self._interrupt_agent()
                # fall through: start collecting immediately, pre-roll keeps
                # the very beginning of the interrupting sentence.
                self._begin_utterance(frame, speech)
            return

        if not self._in_utterance:
            if self._count_speech(speech) * self.frame_s >= ONSET_S:
                if agent_state in {"GENERATING", "SPEAKING"}:
                    # A new user utterance supersedes an unfinished Codex reply.
                    self.barges += 1
                    self._interrupt_agent()
                self._begin_utterance(frame, speech)
            else:
                self._push_preroll(frame)
            return

        # --- inside an utterance ----------------------------------------
        self._buffer.append(frame)
        if speech:
            self._silence_run = 0
            self._speech_frames += 1
        else:
            self._silence_run += 1

        duration = len(self._buffer) * self.frame_s
        if self._silence_run * self.frame_s >= self.end_silence_s and self._speech_frames > 0:
            self._finish_utterance(truncated=False)
        elif duration >= self.max_utterance_s:
            self._finish_utterance(truncated=True)

    # -- utterance bookkeeping -------------------------------------------
    def _count_speech(self, speech: bool) -> int:
        if speech:
            self._speech_run += 1
        else:
            self._speech_run = 0
        return self._speech_run

    def _push_preroll(self, frame: np.ndarray) -> None:
        self._preroll.append(frame)
        keep = max(1, int(PRE_ROLL_S / self.frame_s))
        while len(self._preroll) > keep:
            self._preroll.pop(0)

    def _begin_utterance(self, frame: np.ndarray, speech: bool) -> None:
        self._in_utterance = True
        self._buffer = [*self._preroll, frame]
        self._preroll = []
        self._silence_run = 0
        self._speech_frames = 1 if speech else 0
        self._speech_run = 0
        self.utterances += 1

    def _finish_utterance(self, truncated: bool) -> None:
        frames, self._buffer = self._buffer, []
        self._in_utterance = False
        self._speech_run = 0
        self._silence_run = 0
        self._speech_frames = 0
        samples = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
        if samples.size == 0:
            return
        peak = float(np.max(np.abs(samples)))
        rms = float(np.sqrt(np.mean(np.square(samples))))
        recording = Recording(
            samples=samples,
            sample_rate=self.sample_rate,
            duration_s=samples.size / max(1, self.sample_rate),
            peak=peak,
            rms=rms,
            truncated=truncated,
            device="duplex",
            started_at=time.time() - samples.size / max(1, self.sample_rate),
        )
        self.last_duration_s = recording.duration_s
        self.last_truncated = truncated
        log.info("duplex captured %.2fs (truncated=%s, rms=%.4f)",
                 recording.duration_s, truncated, rms)
        if recording.is_effectively_empty:
            return
        self._dispatch_recording(recording)

    def _reset_utterance_state(self) -> None:
        self._preroll = []
        self._buffer = []
        self._in_utterance = False
        self._speech_run = 0
        self._silence_run = 0
        self._speech_frames = 0

    # -- agent plumbing ---------------------------------------------------
    def _agent_state(self) -> str:
        sm = getattr(self._agent, "sm", None)
        state = getattr(sm, "state", None)
        return getattr(state, "value", str(state or "IDLE"))

    def _interrupt_agent(self) -> None:
        interrupt = getattr(self._agent, "interrupt", None)
        if callable(interrupt):
            interrupt()

    def _dispatch_recording(self, recording: Recording) -> None:
        target = self._dispatch or getattr(self._agent, "submit_recording", None)
        if target is None:
            target = getattr(self._agent, "handle_recording", None)
        if target is None:  # pragma: no cover - agent always provides one
            return
        self.dispatched += 1
        self.last_dispatch_at = self._clock()
        try:
            target(recording)
        except Exception as exc:  # noqa: BLE001 - one bad turn must not kill us
            self.last_error = str(exc)
            log.warning("duplex dispatch failed: %s", exc)

    # -- status -----------------------------------------------------------
    def status(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "paused": self.paused,
            "utterances": self.utterances,
            "dispatched": self.dispatched,
            "barges": self.barges,
            "frame_ms": FRAME_MS,
            "onset_s": ONSET_S,
            "barge_onset_s": BARGE_ONSET_S,
            "end_silence_s": self.end_silence_s,
            "max_utterance_s": self.max_utterance_s,
            "last_error": self.last_error,
            "input_device": getattr(self._source, "device_name", ""),
            "input_level": round(self.last_level, 4),
            "last_duration_s": round(self.last_duration_s, 2),
            "last_truncated": self.last_truncated,
            "input_overflows": getattr(self._source, 'overflows', 0),
        }
