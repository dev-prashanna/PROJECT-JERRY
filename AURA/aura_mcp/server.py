"""Stdio MCP tools for the running JERRY dashboard (Codex and OpenCode)."""
from __future__ import annotations

import json
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from .ipc import call
from .service import BridgeError
import robot_http_mcp as robot_tools
from jerry_codex.exploration import Exploration, ExplorationError

READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
DELETE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)
Limit = Annotated[int, Field(ge=1, le=100, strict=True)]

mcp = FastMCP('aura', log_level='WARNING', instructions=(
    'Control the local JERRY multimodal dashboard through a private Unix socket. '
    'Start with aura_get_status. Captures are temporary local files. Depth is relative inverse depth, not meters. '
    'Hardware telemetry fields are unavailable unless AURA directly exposes them. '
    'Memory writes and persona changes affect the running AURA instance. '
    'aura_robot_* tools control the PHYSICAL ESP32 through its HTTP webserver. '
    'Only move with operator authorization. Movement is limited by the ESP32 motion lease and sends STOP; '
    'HTTP acknowledgements do not verify physical motion or stopping. Never retry uncertain movement automatically.'))

_exploration = Exploration()


def _explore_call(method: str, *args) -> dict:
    try:
        return getattr(_exploration, method)(*args)
    except ExplorationError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(annotations=WRITE)
def aura_explore_start() -> dict:
    """Start one operator-authorized physical exploration session (60 s, at most 20 short moves). No motion occurs yet."""
    return _explore_call('start')


@mcp.tool(annotations=READ)
def aura_explore_inspect(session_id: str) -> dict:
    """Require fresh ESP32 sensors, camera and 3x4 depth grid; return a single-use inspection ID."""
    return _explore_call('inspect', session_id)


@mcp.tool(annotations=WRITE)
def aura_explore_move(session_id: str, inspection_id: str,
                      direction: Literal['forward', 'backward', 'left', 'right']) -> dict:
    """Use a fresh inspection for one 350 ms PWM 60 motion lease, then request STOP. Re-inspect before another move."""
    return _explore_call('move', session_id, inspection_id, direction)


@mcp.tool(annotations=WRITE)
def aura_explore_stop() -> dict:
    """End the physical exploration session and request STOP immediately. An acknowledgement is not physical verification."""
    return _explore_call('stop')


def request(method: str, **params) -> dict:
    try:
        return call(method, **params)
    except BridgeError as exc:
        raise ToolError(json.dumps({'code': exc.code, 'message': str(exc)})) from exc


@mcp.tool(annotations=READ)
def aura_get_status() -> dict:
    """Read AURA lifecycle, model, queue, camera and memory status."""
    return request('get_status')


@mcp.tool(annotations=READ)
def aura_get_camera_frame(save_image: bool = True) -> dict:
    """Capture the latest fresh RGB camera frame to a temporary PNG."""
    return request('get_camera_frame', save_image=save_image)


@mcp.tool(annotations=READ)
def aura_sample_camera_stream(
    count: Annotated[int, Field(ge=1, le=8, strict=True)] = 3,
    interval_s: Annotated[float, Field(ge=0.05, le=1.0)] = 0.2,
    save_images: bool = True,
) -> dict:
    """Sample up to eight recent stream frames as local images over a bounded interval."""
    return request('sample_camera_stream', count=count, interval_s=interval_s,
                   save_images=save_images)


@mcp.tool(annotations=READ)
def aura_get_depth_map(save_image: bool = True) -> dict:
    """Read relative inverse depth summary and optionally save its color map."""
    return request('get_depth_map', save_image=save_image)


@mcp.tool(annotations=READ)
def aura_get_sensor_readings() -> dict:
    """Read AURA system telemetry and explicit hardware availability flags."""
    return request('get_sensor_readings')


@mcp.tool(annotations=READ)
def aura_get_recent_interactions(limit: Limit = 10) -> dict:
    """Read recent transcripts, replies, visual observations and timestamps."""
    return request('get_recent_interactions', limit=limit)


@mcp.tool(annotations=WRITE)
def aura_send_prompt(prompt: str, speak_response: bool = False,
                     timeout_s: Annotated[float, Field(ge=1, le=300)] = 120.0) -> dict:
    """Queue text through AURA's LLM/VLM pipeline and wait for the reply."""
    return request('send_prompt', prompt=prompt, speak_response=speak_response, timeout_s=timeout_s)


@mcp.tool(annotations=WRITE)
def aura_set_system_state(action: Literal['pause_listening', 'resume_listening', 'set_duplex',
                                           'set_persona', 'stop_speech', 'cancel_active'],
                          value: str = '') -> dict:
    """Control duplex listening, persona, active speech or pending requests."""
    return request('set_system_state', action=action, value=value)


@mcp.tool(annotations=READ)
def aura_memory_list(limit: Limit = 50, include_working: bool = True) -> dict:
    """List persistent facts, short term turns and pinned context."""
    return request('memory_list', limit=limit, include_working=include_working)


@mcp.tool(annotations=READ)
def aura_memory_search(query: str, mode: Literal['keyword', 'semantic', 'recency'] = 'keyword',
                       limit: Limit = 20) -> dict:
    """Search AURA memory by keyword, engine retrieval or recency."""
    return request('memory_search', query=query, mode=mode, limit=limit)


@mcp.tool(annotations=WRITE)
def aura_memory_add(subject: str, predicate: str, value: str,
                    metadata: dict | None = None, tags: list[str] | None = None,
                    kind: Literal['fact', 'episode', 'directive'] = 'fact') -> dict:
    """Insert a persistent fact, episode event or system directive."""
    return request('memory_add', subject=subject, predicate=predicate, value=value,
                   metadata=metadata, tags=tags, kind=kind)


@mcp.tool(annotations=WRITE)
def aura_memory_update(memory_id: str, value: str, metadata: dict | None = None,
                       tags: list[str] | None = None) -> dict:
    """Supersede a fact by ID, retaining its history and optional metadata."""
    return request('memory_update', memory_id=memory_id, value=value, metadata=metadata, tags=tags)


@mcp.tool(annotations=DELETE)
def aura_memory_delete(memory_id: str) -> dict:
    """Delete one persistent fact by ID."""
    return request('memory_delete', memory_id=memory_id)


@mcp.tool(annotations=DELETE)
def aura_memory_clear() -> dict:
    """Clear only the current short term conversation and pinned context."""
    return request('memory_clear')


@mcp.tool(annotations=WRITE)
def aura_memory_pin_context(text: str) -> dict:
    """Pin context for AURA's next generated LLM/VLM reply."""
    return request('memory_pin_context', text=text)


@mcp.tool(annotations=READ)
def memory_search_compartment(compartment: Literal['persons', 'objects', 'places_scenes', 'knowledge'],
                              query: str = '', embedding: list[float] | None = None,
                              embedding_model: str | None = None, limit: Limit = 10,
                              min_similarity: float = -1.0) -> dict:
    """Search one structured memory compartment by text or model-matched cosine embedding."""
    return request('memory_search_compartment', compartment=compartment, query=query,
                   embedding=embedding, embedding_model=embedding_model, limit=limit,
                   min_similarity=min_similarity)


@mcp.tool(annotations=WRITE)
def memory_upsert_person(full_name: str, relationship: str = '', notes: str = '',
                         embedding: list[float] | None = None, embedding_model: str | None = None,
                         image_path: str | None = None, metadata: dict | None = None,
                         record_id: str | None = None, consent_token: str | None = None) -> dict:
    """Store a person; face embedding or image requires matching explicit consent."""
    return request('memory_upsert_person', full_name=full_name, relationship=relationship,
                   notes=notes, embedding=embedding, embedding_model=embedding_model,
                   image_path=image_path, metadata=metadata, record_id=record_id,
                   consent_token=consent_token)


@mcp.tool(annotations=WRITE)
def memory_upsert_object(label: str, description: str = '', embedding: list[float] | None = None,
                         embedding_model: str | None = None, image_path: str | None = None,
                         metadata: dict | None = None, record_id: str | None = None) -> dict:
    """Store or update a taught object and its visual reference."""
    return request('memory_upsert_object', label=label, description=description,
                   embedding=embedding, embedding_model=embedding_model,
                   image_path=image_path, metadata=metadata, record_id=record_id)


@mcp.tool(annotations=WRITE)
def memory_upsert_scene(label: str, description: str = '', spatial_context: dict | None = None,
                        depth_summary: dict | None = None, embedding: list[float] | None = None,
                        embedding_model: str | None = None, image_path: str | None = None,
                        metadata: dict | None = None, record_id: str | None = None,
                        capture_current: bool = True) -> dict:
    """Store a place or room with spatial and relative depth context."""
    return request('memory_upsert_scene', label=label, description=description,
                   spatial_context=spatial_context, depth_summary=depth_summary,
                   embedding=embedding, embedding_model=embedding_model,
                   image_path=image_path, metadata=metadata, record_id=record_id,
                   capture_current=capture_current)


@mcp.tool(annotations=WRITE)
def memory_upsert_knowledge(label: str, value: str, kind: Literal['fact', 'preference', 'directive', 'episode'] = 'fact',
                            subject: str = '', predicate: str = '', metadata: dict | None = None,
                            record_id: str | None = None) -> dict:
    """Store a fact, preference, directive or episode with a local text embedding."""
    return request('memory_upsert_knowledge', label=label, value=value, kind=kind,
                   subject=subject, predicate=predicate, metadata=metadata,
                   record_id=record_id)


@mcp.tool(annotations=DELETE)
def memory_delete_compartment(compartment: Literal['persons', 'objects', 'places_scenes', 'knowledge'],
                              record_id: str) -> dict:
    """Delete one compartment record and its owned private visual snapshot."""
    return request('memory_delete_compartment', compartment=compartment, record_id=record_id)


@mcp.tool(annotations=WRITE)
def aura_vision_identify_person(selected_face_id: str | None = None) -> dict:
    """Detect current faces, search enrolled persons, and hold an unknown face briefly for consented teaching."""
    return request('vision_identify_person', selected_face_id=selected_face_id)


@mcp.tool(annotations=WRITE)
def aura_vision_identify_object(question: str = 'What is this object?') -> dict:
    """Analyze the current object, search taught objects, and hold an unknown crop briefly for teaching."""
    return request('vision_identify_object', question=question)


@mcp.tool(annotations=WRITE)
def aura_memory_enroll_pending_person(consent_token: str | None = None) -> dict:
    """Enroll the pending face using the current speaker's explicit self-identification."""
    return request('memory_enroll_pending_person', consent_token=consent_token)


@mcp.tool(annotations=WRITE)
def aura_memory_enroll_pending_object() -> dict:
    """Bind the current user's object label to the pending visual crop."""
    return request('memory_enroll_pending_object')


# Reuse the robot MCP implementations so AURA exposes the same validation,
# bounded motion and independent STOP operation through one MCP connection.
for _name in ('read_sensors', 'read_distances', 'watch_sensors', 'set_pwm', 'move', 'stop', 'get_status'):
    _function = getattr(robot_tools, _name)
    mcp.add_tool(_function, name=f'aura_robot_{_name}',
                 annotations=robot_tools.READ if _name in {'read_sensors', 'read_distances', 'watch_sensors', 'get_status'}
                 else robot_tools.WRITE)


def main() -> None:
    mcp.run(transport='stdio')


if __name__ == '__main__':
    main()
