"""Actual MCP initialization, tools, validation and resources over a subprocess stdio pipe."""
import asyncio
import json
from pathlib import Path
import unittest

from fake_board import Board


class StdioTests(unittest.IsolatedAsyncioTestCase):
    async def test_tools_and_resource_through_real_mcp_protocol(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        board = Board()
        root = Path(__file__).resolve().parents[2]
        params = StdioServerParameters(command='/bin/bash', args=[str(root/'run_esp32_mcp.sh')],
                                       env={'ESP32_ROBOT_URL': board.url, 'ESP32_MCP_TELEMETRY': '1'}, cwd='/tmp')
        try:
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as client:
                    await client.initialize()
                    listing = await client.list_tools()
                    self.assertEqual({tool.name for tool in listing.tools},
                                     {'get_status', 'read_distances', 'watch_distances', 'set_pwm', 'move', 'stop'})
                    self.assertNotIn('ctx', next(t for t in listing.tools if t.name == 'watch_distances').inputSchema.get('properties', {}))
                    for name, arguments in [('set_pwm', {'pwm_a': 256}), ('move', {'direction': 'diagonal'}),
                                            ('move', {'direction': 'forward', 'duration_s': 100}),
                                            ('move', {'direction': 'forward', 'duration_s': True})]:
                        self.assertTrue((await client.call_tool(name, arguments)).isError)
                    self.assertFalse(any(path.startswith('/setSpeed') or path == '/forward' for path in board.calls))
                    status = await client.call_tool('get_status', {})
                    self.assertFalse(status.isError)
                    data = status.structuredContent or json.loads(status.content[0].text)
                    self.assertTrue(data['connected'])
                    self.assertFalse(data['firmware_watchdog'])
                    configured = await client.call_tool('set_pwm', {'pwm_a': 35, 'pwm_b': 75})
                    self.assertFalse(configured.isError)
                    result = await client.call_tool('move', {'direction': 'backward', 'duration_s': .05})
                    self.assertFalse(result.isError)
                    self.assertEqual(board.action, 'stop')
                    self.assertEqual((board.speed1, board.speed2), (35, 75))
                    moving = asyncio.create_task(client.call_tool('move', {'direction': 'forward', 'duration_s': 2.}))
                    for _ in range(200):
                        if board.action == 'forward':
                            break
                        await asyncio.sleep(.005)
                    self.assertEqual(board.action, 'forward')
                    self.assertFalse((await client.call_tool('read_distances', {})).isError)
                    self.assertFalse((await asyncio.wait_for(client.call_tool('stop', {}), 1)).isError)
                    finished = await moving
                    self.assertFalse(finished.isError)
                    details = finished.structuredContent or json.loads(finished.content[0].text)
                    self.assertEqual(details['phase'], 'operator_stop')
                    watched = await client.call_tool('watch_distances', {'duration_s': .2})
                    self.assertFalse(watched.isError)
                    resources = await client.list_resources()
                    self.assertEqual([str(resource.uri) for resource in resources.resources], ['robot://distances'])
                    resource = await client.read_resource('robot://distances')
                    self.assertIn('distances_cm', json.loads(resource.contents[0].text))
                    stopped = await client.call_tool('stop', {})
                    self.assertFalse(stopped.isError)
        finally:
            await asyncio.to_thread(board.close)

    async def test_default_mcp_does_not_poll_or_read_sensors_before_movement(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        board = Board()
        root = Path(__file__).resolve().parents[2]
        params = StdioServerParameters(command='/bin/bash', args=[str(root/'run_esp32_mcp.sh')],
                                       env={'ESP32_ROBOT_URL': board.url, 'ESP32_MCP_TELEMETRY': '0'})
        try:
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as client:
                    await client.initialize()
                    await asyncio.sleep(.3)
                    response = await client.call_tool('get_status', {})
                    state = response.structuredContent or json.loads(response.content[0].text)
                    self.assertFalse(state['telemetry_enabled'])
                    self.assertIsNone(state['connected'])
                    self.assertTrue((await client.call_tool('read_distances', {})).isError)
                    self.assertEqual(board.calls, [])
                    for direction in ('forward', 'left'):
                        result = await client.call_tool('move', {'direction': direction, 'duration_s': .05, 'pwm_a': 200})
                        self.assertFalse(result.isError)
                        self.assertEqual(board.action, 'stop')
                    self.assertNotIn('/getSensorData', board.calls)
                    self.assertEqual(board.calls, ['/setSpeed1', '/setSpeed2', '/forward', '/stop', '/left', '/stop'])
        finally:
            await asyncio.to_thread(board.close)
