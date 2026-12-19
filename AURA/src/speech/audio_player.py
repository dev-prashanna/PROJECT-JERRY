"""Speaker playback worker.

* Non-blocking: synthesis results are queued and played on a dedicated
  thread so the pipeline never blocks on the sound card.
* Bounded queue (2 chunks) — stale speech is dropped rather than piling up.
* ``stop()`` cancels pending chunks immediately (barge-in / interruption).
* ``is_playing`` drives the half-duplex rule: AURA does not listen while it
  is speaking, so its own voice is never mistaken for a user command.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from src.utils.logger import get_logger

log = get_logger("player")


@dataclass
class PlaybackJob:
    audio: np.ndarray
    sample_rate: int
    tag: str = ""
    on_done: Optional[Any] = None
    generation: int = 0
    performance: Optional[dict] = None


class AudioPlayer:
    def __init__(self, device: Optional[int] = None, queue_size: int = 4,
                 phone_client=None, output_target: str = "computer"):
        if output_target not in {"phone", "computer"}:
            raise ValueError('Speech output must be phone or computer')
        self._phone_client = phone_client
        self._output_target = output_target
        self._phone_cancel = threading.Event()
        self._phone_upload_lock = threading.Lock()
        self._phone_base = None
        self._generation = 0
        self._device = device if device is not None else -1
        self._queue: "queue.Queue[Optional[PlaybackJob]]" = queue.Queue(maxsize=queue_size)
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._stop_requested = threading.Event()
        self._playing = False
        self._chunks_played = 0
        self._last_error: Optional[str] = None
        self._started_at = 0.0

    # -- lifecycle -------------------------------------------------------
    def _ensure_thread(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_requested.clear()
        self._thread = threading.Thread(target=self._run, name="audio-playback", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_requested.is_set():
            try:
                job = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if job is None:
                self._queue.task_done()
                break
            try:
                if job.generation == self._generation:
                    self._play_job(job)
            except Exception as exc:  # noqa: BLE001
                self._last_error = str(exc)
                log.warning("playback failed: %s", exc)
            finally:
                self._queue.task_done()

    def _play_job(self, job: PlaybackJob) -> None:
        if self._output_target == "phone":
            self._play_phone_job(job)
            return
        audio = np.asarray(job.audio, dtype=np.float32)
        if audio.size == 0:
            if job.on_done:
                job.on_done(True)
            return
        # Guard against accidental stereo (2,N) / (N,2) shapes.
        if audio.ndim == 2:
            audio = audio.mean(axis=0) if audio.shape[0] <= 8 else audio.mean(axis=1)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1.0:
            audio = audio / peak

        self._playing = True
        self._started_at = time.perf_counter()
        ok = False
        try:
            import sounddevice as sd

            with sd.OutputStream(
                samplerate=job.sample_rate,
                channels=1,
                dtype="float32",
                device=None if self._device in (-1, None) else self._device,
            ) as stream:
                # OutputStream opened without `blocksize` is blocking already;
                # write() has no `blocking=` kwarg (that belongs to sd.play()).
                stream.write(audio)
            ok = True
            self._chunks_played += 1
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            log.warning("sounddevice playback failed (%s); falling back to aplay", exc)
            ok = self._play_via_cli(audio, job.sample_rate)
        finally:
            self._playing = False
            if job.on_done:
                try:
                    job.on_done(ok)
                except Exception:  # pragma: no cover
                    pass

    @staticmethod
    def _play_via_cli(audio: np.ndarray, sample_rate: int) -> bool:
        import shutil
        import subprocess
        import tempfile
        from pathlib import Path

        for player, args in (
            ("aplay", ["-q"]),
            ("paplay", []),
            ("ffplay", ["-nodisp", "-autoexit", "-loglevel", "quiet"]),
        ):
            if not shutil.which(player):
                continue
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
                path = Path(fh.name)
            try:
                import wave

                pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
                with wave.open(str(path), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(sample_rate)
                    w.writeframes(pcm.tobytes())
                subprocess.run([player, *args, str(path)], check=False, timeout=60)
                return True
            except Exception as exc:  # noqa: BLE001
                log.debug("%s failed: %s", player, exc)
            finally:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
        return False

    # -- public API ------------------------------------------------------
    @property
    def output_target(self) -> str:
        return self._output_target

    def set_output_target(self, target: str) -> None:
        if target not in {"phone", "computer"}:
            raise ValueError('Speech output must be phone or computer')
        self.stop()
        self._output_target = target

    def _play_phone_job(self, job: PlaybackJob) -> None:
        with self._lock:
            if job.generation != self._generation:
                return
            self._playing = True
            self._started_at = time.perf_counter()
            self._phone_cancel.clear()
        ok = False
        try:
            if self._phone_client is None:
                raise RuntimeError('Phone speaker is not configured')
            audio = np.asarray(job.audio, dtype=np.float32)
            if audio.size == 0:
                ok = True
                return
            if audio.ndim == 2:
                audio = audio.mean(axis=0) if audio.shape[0] <= 8 else audio.mean(axis=1)
            # Pin this utterance to one app session, including cancellation.
            base = self._phone_client.base_url()
            with self._phone_upload_lock:
                self._phone_base = base
                if self._phone_cancel.is_set():
                    return
                if job.performance is not None:
                    state = self._phone_client.play_speech(audio, job.sample_rate, job.performance, base=base)
                else:
                    state = self._phone_client.play_audio(audio, job.sample_rate, base=base)
            identity = state['audio_id']
            deadline = time.monotonic() + audio.size / job.sample_rate + 8
            while not self._phone_cancel.is_set():
                if state.get('audio_id') != identity:
                    raise RuntimeError('Phone speech was interrupted')
                if state.get('audio_state') == 'completed':
                    if state.get('audio_route') != 'phone_speaker':
                        raise RuntimeError('Phone speaker routing was not confirmed')
                    ok = True
                    self._chunks_played += 1
                    self._last_error = None
                    break
                if state.get('audio_state') in {'failed', 'stopped'}:
                    raise RuntimeError(state.get('audio_error') or 'Phone playback stopped')
                if time.monotonic() >= deadline:
                    raise TimeoutError('Phone did not confirm speech completion')
                if self._phone_cancel.wait(0.12):
                    break
                state = self._phone_client.status(base=base)
        except Exception as exc:
            self._last_error = str(exc)
            log.warning('phone playback failed: %s', exc)
        finally:
            if not ok and self._phone_base is not None:
                try:
                    self._phone_client.stop_audio(base=self._phone_base)
                except Exception:
                    pass
            self._phone_base = None
            self._playing = False
            if job.on_done:
                try:
                    job.on_done(ok)
                except Exception:
                    pass

    def play(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        blocking: bool = False,
        tag: str = "",
        on_done: Optional[Any] = None,
        timeout_s: float = 120.0,
        performance: Optional[dict] = None,
    ) -> bool:
        """Queue audio for playback; returns False if the queue rejected it."""
        self._ensure_thread()
        job = PlaybackJob(audio=np.asarray(audio, dtype=np.float32), sample_rate=sample_rate,
            tag=tag, on_done=on_done, generation=self._generation, performance=performance)
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            # Drop the oldest queued chunk to make room for the newest.
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(job)
            except queue.Full:
                log.warning("playback queue full; chunk dropped")
                return False
        if blocking:
            deadline = time.perf_counter() + timeout_s
            while self._playing or not self._queue.empty():
                if time.perf_counter() > deadline:
                    return False
                time.sleep(0.02)
        return True

    def stop(self) -> None:
        """Cancel pending and in-flight playback (speech interruption)."""
        dropped = 0
        with self._lock:
            self._generation += 1
            self._phone_cancel.set()
        while True:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
                dropped += 1
            except queue.Empty:
                break
        # The blocking `stream.write` can not be aborted mid-buffer; we wait
        # for the current chunk to finish while suppressing new ones.
        if self._phone_client is not None and self._phone_base is not None:
            base = self._phone_base
            try:
                with self._phone_upload_lock:
                    self._phone_client.stop_audio(base=base)
            except Exception as exc:
                self._last_error = str(exc)
        deadline = time.perf_counter() + 2.0
        while self._playing and time.perf_counter() < deadline:
            time.sleep(0.02)
        if dropped:
            log.info("playback stopped (%d queued chunk(s) cancelled)", dropped)

    def close(self) -> None:
        self.stop()
        self._stop_requested.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=2.0)

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def status(self) -> dict[str, Any]:
        return {
            "playing": self._playing,
            "output_target": self._output_target,
            "pending": self.pending,
            "chunks_played": self._chunks_played,
            "last_error": self._last_error,
            "elapsed_s": round(time.perf_counter() - self._started_at, 2) if self._playing else 0.0,
        }
