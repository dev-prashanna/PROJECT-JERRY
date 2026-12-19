"""Real MCP initialization and tool calls over the Codex wrapper."""
import asyncio
import json
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from aura_mcp.ipc import AuraSocketServer
from aura_mcp.service import AuraService


class MinimalAgent:
    memory_engine = None
    camera = None

    def status(self):
        return {'state': 'idle'}


def test_stdio_protocol(tmp_path):
    asyncio.run(_exercise(tmp_path))


async def _exercise(tmp_path):
    path = tmp_path / 'aura.sock'
    socket_server = AuraSocketServer(AuraService(MinimalAgent()), path)
    socket_server.start()
    root = Path(__file__).resolve().parents[3]
    params = StdioServerParameters(command='/bin/bash', args=[str(root / 'run_aura_mcp.sh')],
                                   env={'AURA_MCP_SOCKET': str(path)}, cwd='/tmp')
    try:
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as client:
                await client.initialize()
                tools = await client.list_tools()
                names = {tool.name for tool in tools.tools}
                assert len(names) == 36
                assert {'aura_explore_start', 'aura_explore_inspect',
                        'aura_explore_move', 'aura_explore_stop'} <= names
                assert 'aura_sample_camera_stream' in names
                assert 'aura_memory_pin_context' in names
                assert {'memory_search_compartment', 'memory_upsert_person',
                        'memory_upsert_object', 'memory_upsert_scene',
                        'memory_upsert_knowledge', 'memory_delete_compartment',
                        'aura_vision_identify_person',
                        'aura_vision_identify_object',
                        'aura_memory_enroll_pending_person',
                        'aura_memory_enroll_pending_object'} <= names
                assert {f'aura_robot_{name}' for name in
                        ('read_sensors', 'read_distances', 'watch_sensors', 'set_pwm', 'move', 'stop', 'get_status')} <= names
                result = await client.call_tool('aura_get_status', {})
                assert not result.isError
                content = result.structuredContent or json.loads(result.content[0].text)
                assert content['status']['state'] == 'idle'
                robot = await client.call_tool('aura_robot_get_status', {})
                assert not robot.isError
                robot_status = robot.structuredContent or json.loads(robot.content[0].text)
                assert robot_status['board_motor_state'] == 'unknown; no status endpoint'
                missing = await client.call_tool('aura_get_camera_frame', {})
                assert missing.isError
                assert 'camera_unavailable' in missing.content[0].text
    finally:
        socket_server.stop()
