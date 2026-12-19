"""Bounded LAN controls for Jerry Phone Camera 1.3 and later."""
from __future__ import annotations

import io
import json
import math
import struct
import uuid
from pathlib import Path
import urllib.error
import urllib.request
from urllib.parse import urlsplit, urlunsplit
import wave

import numpy as np

from .reader import DEFAULT_URL_FILE, stream_url


class PhoneControlError(RuntimeError):
    pass


def location_summary(state: dict) -> str:
    if not state.get('location_permission'):
        return 'GPS: open the phone app and tap Enable GPS to allow location.'
    if not state.get('location_enabled'):
        return 'GPS: ' + (state.get('location_error') or 'off')
    fix = state.get('location')
    if not isinstance(fix, dict):
        return 'GPS: waiting for a location fix; a clear view of the sky can help.'
    try:
        lat, lon, age = float(fix['latitude']), float(fix['longitude']), float(fix['age_s'])
        if not all(math.isfinite(v) for v in (lat, lon, age)) or not (-90 <= lat <= 90 and -180 <= lon <= 180 and age >= 0):
            raise ValueError('Invalid coordinates')
        accuracy = fix.get('accuracy_m')
        precision = f" · accuracy ±{float(accuracy):.0f} m" if accuracy is not None else ' · accuracy unknown'
        label = 'STALE location' if age > 15 else 'Location'
        mock = ' · MOCK location' if fix.get('mock') else ''
        return f'{label}: {lat:.6f}, {lon:.6f}{precision} · {age:.0f}s old · {fix.get("provider", "unknown")}{mock}'
    except (KeyError, ValueError, TypeError):
        return 'GPS: invalid location response; no usable fix.'


class PhoneClient:
    def __init__(self, url: str | None = None, *, url_file=DEFAULT_URL_FILE, timeout=3.0):
        self.url = url
        self.url_file = Path(url_file)
        self.timeout = timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def base_url(self) -> str:
        try:
            parsed = urlsplit(stream_url(self.url or self.url_file.read_text()))
            return urlunsplit((parsed.scheme, parsed.netloc, parsed.path[:-6], parsed.query, ''))
        except (OSError, ValueError) as exc:
            raise PhoneControlError('Set the current phone link in url.txt') from exc

    def _request(self, route: str, data: bytes | None = None, *, base: str | None = None,
                 content_type='application/octet-stream') -> dict:
        parsed = urlsplit(base or self.base_url())
        target = urlunsplit((parsed.scheme, parsed.netloc, parsed.path + route, parsed.query, ''))
        request = urllib.request.Request(target, data=data,
            headers={'X-Jerry-Control': '1', 'Content-Type': content_type})
        try:
            # Upload + AudioTrack preparation can exceed a status poll's short
            # deadline while the phone is also encoding its live camera feed.
            request_timeout = max(self.timeout, 15.) if route in {'speech', 'audio'} else self.timeout
            with self._opener.open(request, timeout=request_timeout) as response:
                body = response.read(65537)
                if len(body) > 65536:
                    raise PhoneControlError('Oversized phone control response')
                result = json.loads(body)
                if not isinstance(result, dict) or result.get('api_version') != 1:
                    raise PhoneControlError('Install Jerry Phone Camera 1.3 or later')
                return result
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 501):
                message = ('Install Jerry Phone Camera 1.4, start streaming, and update url.txt'
                           if route in {'face', 'speech'} else
                           'Install Jerry Phone Camera 1.3, start streaming, and update url.txt')
            elif exc.code == 409:
                message = 'Phone rejected this action; check permissions and hardware in the phone app'
            else:
                message = f'Phone control request failed (HTTP {exc.code})'
            raise PhoneControlError(message) from None
        except (OSError, ValueError) as exc:
            raise PhoneControlError('Phone is unreachable or returned an invalid response') from exc

    def status(self, *, base=None):
        return self._request('controls', base=base)

    def set_torch(self, enabled: bool):
        return self._request('torch/on' if enabled else 'torch/off', b'')

    def set_location(self, enabled: bool):
        return self._request('location/on' if enabled else 'location/off', b'')

    def stop_audio(self, *, base=None):
        return self._request('audio/stop', b'', base=base)

    def set_expression(self, emotion='neutral', intensity=.65, blush=0., duration_s=0.,
                       gaze_x=0., gaze_y=0., *, base=None):
        from .performance import expression
        return self.face_command(expression(emotion, intensity, blush, duration_s, gaze_x, gaze_y), base=base)

    def face_command(self, command, *, base=None):
        return self._request('face', json.dumps(command, allow_nan=False).encode(),
                             base=base, content_type='application/json')

    def gesture(self, name, *, base=None):
        from .performance import GESTURES
        if name not in GESTURES:
            raise ValueError('Unknown gesture')
        return self.face_command({'gesture': name}, base=base)

    def reset_face(self, *, base=None):
        return self.face_command({'reset': True}, base=base)

    def play_speech(self, audio, sample_rate: int, performance: dict, *, base=None):
        metadata = dict(performance)
        metadata.setdefault('utterance_id', uuid.uuid4().hex)
        encoded = json.dumps(metadata, allow_nan=False, separators=(',', ':')).encode()
        if len(encoded) > 1024 * 1024:
            raise ValueError('Speech timeline exceeds 1 MiB')
        packet = struct.pack('>I', len(encoded)) + encoded + self._wav(audio, sample_rate)
        return self._request('speech', packet, base=base, content_type='application/x-jerry-speech')

    def play_audio(self, audio, sample_rate: int, *, base=None):
        return self._request('audio', self._wav(audio, sample_rate), base=base, content_type='audio/wav')

    @staticmethod
    def _wav(audio, sample_rate: int):
        if not 8000 <= sample_rate <= 48000:
            raise ValueError('Phone playback supports 8–48 kHz PCM audio')
        signal = np.asarray(audio, dtype=np.float32)
        if signal.ndim != 1 or not 0 < signal.size <= sample_rate * 120:
            raise ValueError('Phone playback requires mono audio of at most 120 seconds')
        pcm = (np.clip(np.nan_to_num(signal), -1, 1) * 32767).astype('<i2')
        output = io.BytesIO()
        with wave.open(output, 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(pcm.tobytes())
        return output.getvalue()
