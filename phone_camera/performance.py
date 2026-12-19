"""Speech animation metadata; no model or Android dependency."""
from __future__ import annotations

import math
import re
import numpy as np

EMOTIONS = ('neutral', 'happy', 'excited', 'sad', 'crying', 'angry', 'annoyed',
            'surprised', 'confused', 'shy', 'affectionate', 'sleepy', 'thinking')
GESTURES = ('blink', 'wink_left', 'wink_right', 'blush', 'look_left', 'look_right', 'look_up', 'look_center')


def finite(value, low, high, name):
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{name} must be between {low} and {high}')
    return value


def expression(emotion='neutral', intensity=.65, blush=0., duration_s=0., gaze_x=0., gaze_y=0.):
    if emotion not in EMOTIONS:
        raise ValueError(f'Unknown emotion. Choose from {", ".join(EMOTIONS)}')
    return dict(emotion=emotion, intensity=finite(intensity, 0, 1, 'intensity'),
                blush=finite(blush, 0, 1, 'blush'), duration_s=finite(duration_s, 0, 300, 'duration_s'),
                gaze_x=finite(gaze_x, -1, 1, 'gaze_x'), gaze_y=finite(gaze_y, -1, 1, 'gaze_y'))


def infer_expression(text):
    """Conservative offline fallback. Explicit tool emotion always takes priority.

    This is a phrase heuristic, not a claim to understand sarcasm or context.
    """
    text = text.lower()
    choices = (
        ('crying', r'😭|heartbroken|can.t stop crying'),
        ('sad', r'😢|😞|\bi.m sorry\b|\bsad\b|\bmiss you\b|unfortunately|my condolences'),
        ('affectionate', r'❤|🥰|\blove you\b|\blovely\b'),
        ('shy', r'😳|☺|\bembarrassed\b|\bblushing\b|\bshy\b'),
        ('angry', r'😡|🤬|\bfurious\b|\bangry\b'),
        ('annoyed', r'🙄|😒|\bannoying\b|\bannoyed\b'),
        ('sleepy', r'😴|🥱|\bsleepy\b|\bgood night\b|\btired\b'),
        ('confused', r'🤔|😕|\bconfused\b|\bnot sure\b|\bi wonder\b'),
        ('surprised', r'😮|😲|\bwow\b|\bunbelievable\b'),
        ('excited', r'🤩|🎉|\bexcited\b|\bamazing\b|\bhooray\b'),
        ('happy', r'😊|😄|\bhappy\b|\bglad\b|\bthank you\b|\bgreat\b|\bwelcome\b'),
    )
    # Avoid obvious negated emotion words; ambiguity should stay neutral.
    if re.search(r'\b(not|never|isn.t|aren.t) (very |really )?(happy|sad|angry|excited|tired)\b', text):
        return expression('neutral', .4)
    for emotion, pattern in choices:
        if re.search(pattern, text):
            return expression(emotion, .65, .35 if emotion in ('shy', 'affectionate') else 0.)
    return expression('neutral', .4)


def viseme(phoneme):
    if phoneme in 'mbp': return 'closed'
    if phoneme in 'fv': return 'teeth'
    if phoneme in 'uʊoɔwʋɒ': return 'round'
    if phoneme in 'iɪeɛæjy': return 'wide'
    if phoneme in 'ɑaʌəɐɜɚɝ': return 'open'
    if phoneme.isspace() or phoneme in '.,!?;:—…': return 'rest'
    return 'small'


def mouth_cues(audio, sample_rate, phonemes='', durations=None, vocab=None):
    """Map Kokoro's 25ms duration frames to visemes, gated by actual PCM energy.

    BOS offset follows KPipeline.join_timestamps. Unknown vocabulary characters
    are removed before indexing durations, just as KModel does. A clearly marked
    energy fallback supports engines without phoneme duration output.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    spans = []
    if durations is not None:
        if hasattr(durations, 'detach'):
            durations = durations.detach().cpu().numpy()
        durations = np.asarray(durations).reshape(-1)
        symbols = [p for p in phonemes if vocab is None or p in vocab]
        if len(durations) == len(symbols) + 2 and np.all(np.isfinite(durations)) and np.all(durations >= 0):
            position = max(0., float(durations[0]) - 3) / 40
            for symbol, frames in zip(symbols, durations[1:-1]):
                end = position + float(frames) / 40
                spans.append((position, end, viseme(symbol)))
                position = end
    step = max(1, round(sample_rate * .04))
    peak = float(np.max(np.abs(audio))) if audio.size else 0.
    threshold = max(.004, peak * .018)
    cues, index = [], 0
    for start in range(0, len(audio), step):
        end = min(len(audio), start + step)
        rms = float(np.sqrt(np.mean(audio[start:end] ** 2)))
        midpoint = (start + end) / (2 * sample_rate)
        while index < len(spans) and spans[index][1] <= midpoint:
            index += 1
        shape = spans[index][2] if index < len(spans) and spans[index][0] <= midpoint else 'rest'
        if not spans: shape = 'open'
        if rms < threshold: shape = 'rest'
        opening = 0. if shape in ('rest', 'closed') else round(min(1., max(.15, rms / max(.04, peak * .22))), 2)
        cue = dict(start=round(start / sample_rate, 4), end=round(end / sample_rate, 4), viseme=shape, open=opening)
        # Preserve amplitude changes while merging long silences / identical poses.
        if cues and cues[-1]['viseme'] == shape and cues[-1]['open'] == opening:
            cues[-1]['end'] = cue['end']
        else:
            cues.append(cue)
    return cues, 'kokoro_durations' if spans else 'audio_energy'
