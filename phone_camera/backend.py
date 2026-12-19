"""Bounded asynchronous Kokoro -> phone performance queue shared by MCP tools."""
from __future__ import annotations

import queue
import os
import threading
import time
import uuid
from pathlib import Path
import sys

import numpy as np

from .control import PhoneClient
from .performance import expression, finite, infer_expression

TERMINAL = {'completed', 'cancelled', 'failed'}


def load_engine():
    aura = str(Path(__file__).resolve().parents[1] / 'AURA')
    if aura not in sys.path:
        sys.path.insert(0, aura)
    from src.speech.kokoro_engine import get_tts_engine
    return get_tts_engine()


class FaceBackend:
    def __init__(self, phone=None, engine_factory=load_engine):
        self.phone = phone or PhoneClient(os.environ.get('JERRY_PHONE_URL') or None, timeout=8)
        self.engine_factory = engine_factory
        self.engine = None
        self._lock = threading.RLock()
        self._upload = threading.Lock()
        self._jobs = {}
        self._queue = queue.Queue(maxsize=4)
        self._generation = 0
        self._closed = False
        self._stopping = False
        self._active_base = None
        self._worker = threading.Thread(target=self._run, name='face-synthesis', daemon=True)
        self._worker.start()

    def speak(self, text='', emotion=None, intensity=.65, blush=0., voice=None, speed=1., segments=None):
        if not isinstance(text, str): raise ValueError("Speech text must be a string")
        speed = finite(speed, .5, 2, 'speed')
        if voice is not None and (not isinstance(voice, str) or not 1 <= len(voice) <= 100):
            raise ValueError('Invalid voice name')
        if segments is not None and text.strip():
            raise ValueError('Provide text or segments, not both')
        pieces = segments if segments is not None else [dict(text=text, emotion=emotion, intensity=intensity, blush=blush)]
        if not isinstance(pieces, list) or not 1 <= len(pieces) <= 32:
            raise ValueError('Provide 1-32 speech segments')
        checked = []
        for piece in pieces:
            if not isinstance(piece, dict) or set(piece) - {'text', 'emotion', 'intensity', 'blush'}:
                raise ValueError('Segments accept text, emotion, intensity and blush')
            line = piece.get('text', '')
            if not isinstance(line, str) or not line.strip():
                raise ValueError('Speech text must not be empty')
            feeling = piece.get('emotion', emotion)
            pose = (expression(feeling, piece.get('intensity', intensity), piece.get('blush', blush))
                    if feeling is not None else infer_expression(line))
            if feeling is None:
                # Explicit blush/intensity remain useful with automatic emotion selection.
                if piece.get('blush', blush): pose['blush'] = finite(piece.get('blush', blush), 0, 1, 'blush')
                pose['intensity'] = finite(piece.get('intensity', intensity), 0, 1, 'intensity')
            checked.append({'text': line.strip(), 'expression': pose})
        if sum(len(piece['text']) for piece in checked) > 2000:
            raise ValueError('Speech request exceeds 2000 characters')
        with self._lock:
            if self._closed: raise RuntimeError('Backend is closed')
            if self._stopping: raise RuntimeError('Speech cancellation is in progress')
            identity = uuid.uuid4().hex
            job = dict(utterance_id=identity, state='queued', error=None, generation=self._generation,
                       segments=checked, voice=voice, speed=speed, created_at=time.time())
            self._queue.put_nowait(job)
            self._jobs[identity] = job
            while len(self._jobs) > 64:
                old = next((key for key, value in self._jobs.items() if value['state'] in TERMINAL), None)
                if old is None: break
                del self._jobs[old]
            return self._public(job)

    @staticmethod
    def _public(job):
        return {key: job[key] for key in ('utterance_id', 'state', 'error', 'created_at')}

    def status(self, utterance_id=''):
        with self._lock:
            if utterance_id:
                if utterance_id not in self._jobs: raise ValueError('Unknown or expired utterance id')
                jobs = [self._public(self._jobs[utterance_id])]
            else:
                jobs = [self._public(job) for job in list(self._jobs.values())[-12:]]
        try:
            phone = self.phone.status()
            return dict(connected=True, phone=phone, jobs=jobs)
        except Exception as exc:
            return dict(connected=False, error=str(exc), jobs=jobs)

    def _valid(self, job):
        return not self._closed and job['generation'] == self._generation

    def _state(self, job, state, error=None):
        with self._lock:
            # A late synthesis/transport result cannot resurrect cancelled work.
            if job['state'] == 'cancelled': return
            job['state'], job['error'] = state, error

    def _perform(self, job):
        self._state(job, 'preparing')
        base = self.phone.base_url()  # Pin the complete job to one phone session.
        state = self.phone.status(base=base)
        if state.get('face_api_version') != 1:
            raise RuntimeError('Install Jerry Phone Camera 1.4 for animated speech')
        if self.engine is None: self.engine = self.engine_factory()
        chunks, cues, expressions, sources = [], [], [], set()
        offset = 0.
        for piece in job['segments']:
            if not self._valid(job): return
            result = self.engine.synthesize_performance(piece['text'], voice=job['voice'], speed=job['speed'])
            if not self._valid(job): return
            duration = result.audio.size / result.sample_rate
            if not duration: raise RuntimeError('Kokoro returned no speech')
            if offset + duration > 120: raise ValueError('Speech exceeds the 120-second phone limit')
            perf = result.performance
            if not perf: raise RuntimeError('Speech timing is unavailable')
            for cue in perf['cues']:
                cues.append(dict(cue, start=round(cue['start']+offset, 4), end=round(cue['end']+offset, 4)))
            expressions.append(dict(piece['expression'], start=round(offset, 4), end=round(offset+duration, 4)))
            sources.add(perf['timing_source'])
            offset += duration
            chunks.append(result.audio)
        metadata = dict(utterance_id=job['utterance_id'], expression=job['segments'][0]['expression'],
                        cues=cues, expressions=expressions,
                        timing_source='kokoro_durations' if sources == {'kokoro_durations'} else 'audio_energy')
        with self._upload:
            if not self._valid(job): return
            self._active_base = base
            state = self.phone.play_speech(np.concatenate(chunks), result.sample_rate, metadata, base=base)
        deadline = time.monotonic() + offset + 10
        audio_id = state['audio_id']
        while self._valid(job):
            if state.get('audio_id') != audio_id:
                raise RuntimeError('Speech was superseded by another controller')
            if state.get('audio_state') == 'completed':
                if state.get('audio_route') != 'phone_speaker': raise RuntimeError('Phone speaker route was not confirmed')
                self._state(job, 'completed'); return
            if state.get('audio_state') in {'stopped', 'failed'}:
                raise RuntimeError(state.get('audio_error') or 'Phone playback stopped')
            if time.monotonic() > deadline: raise TimeoutError('Phone speech completion timed out')
            self._state(job, 'playing' if state.get('audio_state') == 'playing' else 'preparing')
            time.sleep(.08)
            if not self._valid(job): return
            state = self.phone.status(base=base)

    def _run(self):
        while True:
            job = self._queue.get()
            try:
                if job is None: return
                if self._valid(job): self._perform(job)
                if not self._valid(job): self._state(job, 'cancelled')
            except Exception as exc:
                # Cancel only this utterance; do not stop audio from another controller.
                try:
                    if self._valid(job) and self._active_base:
                        current = self.phone.status(base=self._active_base)
                        if current.get('face', {}).get('utterance_id') == job['utterance_id']:
                            self.phone.stop_audio(base=self._active_base)
                except Exception:
                    pass
                self._state(job, 'failed', str(exc))
            finally:
                self._active_base = None
                self._queue.task_done()

    def stop(self):
        with self._lock:
            self._stopping = True
            self._generation += 1
            for job in self._jobs.values():
                if job['state'] not in TERMINAL: job['state'] = 'cancelled'
        while True:
            try: self._queue.get_nowait(); self._queue.task_done()
            except queue.Empty: break
        try:
            with self._upload:
                state = self.phone.stop_audio(base=self._active_base)
            return dict(state='cancelled', phone=state)
        finally:
            with self._lock: self._stopping = False

    def close(self):
        with self._lock: self._closed = True
        try: self.stop()
        except Exception: pass
        self._queue.put_nowait(None)
        self._worker.join(timeout=2)
