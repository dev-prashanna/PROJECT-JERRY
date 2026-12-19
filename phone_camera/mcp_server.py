"""Real MCP stdio server for the Android face. Start with run_phone_face_mcp.sh."""
from __future__ import annotations

import queue
from contextlib import asynccontextmanager
from typing import Annotated, Literal
from pydantic import Field, BaseModel, ConfigDict
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from .backend import FaceBackend

Emotion = Literal['neutral','happy','excited','sad','crying','angry','annoyed','surprised','confused','shy','affectionate','sleepy','thinking']
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
backend = None
READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)


@asynccontextmanager
async def lifespan(server):
    global backend
    backend = FaceBackend()
    try:
        yield {}
    finally:
        backend.close()
        backend = None


mcp = FastMCP('jerry_phone_face', lifespan=lifespan, log_level='WARNING', instructions=
    'Control Jerry’s phone face and Kokoro speech. Call get_status first. '
    'speak accepts plain text with automatic phrase-based emotion, explicit emotion, or timed-by-speech segments. '
    'Prefer explicit emotion when context matters. A queued utterance is not completed speech: poll get_status(utterance_id). '
    'set_expression controls facial emotion; Kokoro voice and speed do not guarantee emotional acting. '
    'stop_speaking cancels all speech queued by this server and current phone playback. '
    'Camera and face controls require the phone app to be streaming on the same trusted LAN.')


class Segment(BaseModel):
    model_config = ConfigDict(extra='forbid')
    text: Annotated[str, Field(min_length=1, max_length=2000)]
    emotion: Emotion | None = None
    intensity: Unit = .65
    blush: Unit = 0.


def current():
    if backend is None: raise RuntimeError('Backend not initialized')
    return backend


@mcp.tool(annotations=WRITE)
def speak(text: Annotated[str, Field(max_length=2000)] = '', emotion: Emotion | None = None,
          intensity: Unit = .65, blush: Unit = 0.,
          voice: Annotated[str, Field(min_length=1, max_length=100)] | None = None,
          speed: Annotated[float, Field(ge=.5, le=2, allow_inf_nan=False)] = 1.,
          segments: Annotated[list[Segment], Field(min_length=1, max_length=32)] | None = None) -> dict:
    """Queue Kokoro speech with synchronized face. Provide text OR emotion-tagged segments. Poll returned utterance_id."""
    try:
        return current().speak(text, emotion, intensity, blush, voice, speed,
            [segment.model_dump(exclude_unset=True) for segment in segments] if segments is not None else None)
    except queue.Full:
        raise ValueError('Speech queue is full; wait or call stop_speaking') from None


@mcp.tool(annotations=WRITE)
def set_expression(emotion: Emotion = 'neutral', intensity: Unit = .65, blush: Unit = 0.,
                   duration_s: Annotated[float, Field(ge=0, le=300, allow_inf_nan=False)] = 0.,
                   gaze_x: Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)] = 0.,
                   gaze_y: Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)] = 0.) -> dict:
    """Set an expression immediately, including while speaking. duration_s=0 holds until replaced."""
    return current().phone.set_expression(emotion, intensity, blush, duration_s, gaze_x, gaze_y)


@mcp.tool(annotations=WRITE)
def gesture(name: Literal['blink','wink_left','wink_right','blush','look_left','look_right','look_up','look_center']) -> dict:
    """Play a brief facial gesture without interrupting speech."""
    return current().phone.gesture(name)


@mcp.tool(annotations=WRITE)
def stop_speaking() -> dict:
    """Cancel pending synthesis, queued speech, phone playback and speaking-mouth animation."""
    return current().stop()


@mcp.tool(annotations=READ)
def get_status(utterance_id: Annotated[str, Field(max_length=128)] = '') -> dict:
    """Get connection, camera, face/playback state and retained speech job results."""
    return current().status(utterance_id)


@mcp.tool(annotations=WRITE)
def reset_face() -> dict:
    """Reset facial expression and idle mode. Use stop_speaking to also cancel speech."""
    return current().phone.reset_face()


def main():
    # Reserve stdout for MCP before importing speech code. Third-party model
    # libraries and AURA loggers may print; their output must go to stderr.
    import sys
    import anyio
    from mcp.server.stdio import stdio_server
    protocol = sys.stdout
    sys.stdout = sys.stderr

    async def run():
        async with stdio_server(stdout=anyio.wrap_file(protocol)) as (reader, writer):
            await mcp._mcp_server.run(reader, writer, mcp._mcp_server.create_initialization_options())
    anyio.run(run)


if __name__ == '__main__':
    main()
