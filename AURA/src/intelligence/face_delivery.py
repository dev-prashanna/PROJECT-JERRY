"""Bounded, split-safe delivery metadata from the main reply model.

The model emits one short prefix with its spoken reply, using the same request
and provider. The prefix is never shown in chat, saved in memory, or synthesized.
"""
from __future__ import annotations

import re
import sys
from config.settings import WORKSPACE_ROOT
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.append(str(WORKSPACE_ROOT))
from phone_camera.performance import EMOTIONS, expression

FACE_DELIVERY_PROMPT = (
    "Your reply is spoken by Kokoro through Jerry's animated phone face. "
    "Choose a facial expression appropriate to your own reply and the conversation. "
    "Begin with exactly one delivery prefix [face:EMOTION:INTENSITY:BLUSH], then the natural spoken answer. "
    "EMOTION must be one of: " + ', '.join(EMOTIONS) + ". "
    "INTENSITY and BLUSH are decimal numbers from 0 to 1. Use restrained expressions and neutral for factual replies. "
    "Example: [face:happy:0.7:0.2]I'm glad you're here! "
    "The prefix is control metadata, never describe or explain it. "
    "Do not add more prefixes or put them in quotes/code blocks. "
    "Facial expression does not grant physical actions or imply visual evidence."
)

_MARKER = '[face:'
_VALID = re.compile(r'\[face:([a-z]+):([0-9.]+):([0-9.]+)\]', re.ASCII)


class FaceDeliveryDecoder:
    """Remove delivery prefixes across arbitrary token boundaries, bounded to 128 chars.

    The first valid directive wins. Missing/malformed directives leave expression
    selection to the existing local fallback. Unterminated control text is dropped.
    Ordinary bracketed text passes through unchanged.
    """
    def __init__(self):
        self.pending = ''
        self.pose = None
        self.discarding = False

    def feed(self, chunk, final=False):
        self.pending += chunk or ''
        output = []
        while self.pending:
            if self.discarding:
                end = self.pending.find(']')
                if end < 0:
                    self.pending = ''
                    break
                self.pending = self.pending[end+1:]
                self.discarding = False
                continue
            start = self.pending.find(_MARKER)
            if start >= 0:
                output.append(self.pending[:start])
                self.pending = self.pending[start:]
                end = self.pending.find(']')
                if end < 0:
                    if len(self.pending) > 128:
                        self.pending = ''
                        self.discarding = True
                    elif final:
                        self.pending = ''
                    break
                token, self.pending = self.pending[:end+1], self.pending[end+1:]
                match = _VALID.fullmatch(token) if len(token) <= 128 else None
                if match and self.pose is None:
                    try:
                        self.pose = expression(match[1], float(match[2]), float(match[3]))
                    except ValueError:
                        pass
                continue
            # Keep a possible partial marker until the next token arrives.
            retained = 0
            if not final:
                for count in range(1, min(len(self.pending), len(_MARKER)-1)+1):
                    if self.pending.endswith(_MARKER[:count]): retained = count
            elif self.pending.startswith('[face') and _MARKER.startswith(self.pending):
                self.pending = ''
                break
            if retained:
                output.append(self.pending[:-retained])
                self.pending = self.pending[-retained:]
            else:
                output.append(self.pending)
                self.pending = ''
            break
        return ''.join(output)

    def finish(self):
        return self.feed('', final=True)


def record_delivery(record, decoder):
    if decoder.pose is not None:
        record.metadata['face_expression'] = dict(decoder.pose)
        record.metadata['face_expression_source'] = 'main_llm'
