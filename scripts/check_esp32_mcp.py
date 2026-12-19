#!/usr/bin/env python3
"""Verify physical ESP32 through real MCP stdio; never call a direction/move tool."""
import argparse
import asyncio
import json
import math
from pathlib import Path
import time

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]


async def check(args):
    env = {'ESP32_MCP_TELEMETRY': '1'}
    if args.url:
        env['ESP32_ROBOT_URL'] = args.url
    parameters = StdioServerParameters(command='/bin/bash', args=[str(ROOT/'run_esp32_mcp.sh')], env=env)
    report = {'physical_movement_tested': False, 'tools_called': []}
    async with stdio_client(parameters) as (reader, writer):
        async with ClientSession(reader, writer) as client:
            await client.initialize()
            report['tools'] = [tool.name for tool in (await client.list_tools()).tools]

            async def call(name, arguments=None):
                report['tools_called'].append(name)
                result = await client.call_tool(name, arguments or {})
                if result.isError:
                    raise RuntimeError(f'{name}: '+str(result.content))
                return result.structuredContent or json.loads(result.content[0].text)

            deadline = time.monotonic() + args.ready_timeout
            while True:
                report['initial'] = await call('get_status')
                if report['initial']['connected']:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError('ESP32 unavailable: '+str(report['initial']['error']))
                await asyncio.sleep(1)
            if args.expected_stop_cm is not None:
                safety = report['initial'].get('firmware_safety') or {}
                if safety.get('obstacle_stop_cm') != args.expected_stop_cm or not safety.get('sensor_task_ready'):
                    raise RuntimeError('Firmware safety policy/readiness differs from expected: '+str(safety))
            report['first_stop'] = await call('stop')
            old = report['initial']['configured_pwm']
            changed = False
            try:
                if args.check_pwm:
                    changed = True
                    report['pwm_configuration'] = await call('set_pwm', {'pwm_a': 60, 'pwm_b': 90})
                    report['pwm_status'] = await call('get_status')
                    assert report['pwm_status']['configured_pwm'] == {'a': 60, 'b': 90}
                report['distances'] = await call('read_distances')
                report['watch'] = await call('watch_distances', {'duration_s': 1., 'interval_s': .2})
                resource = await client.read_resource('robot://distances')
                report['resource'] = json.loads(resource.contents[0].text)
            finally:
                if changed:
                    report['pwm_restored'] = await call('set_pwm', {'pwm_a': old['a'], 'pwm_b': old['b']})
                report['last_stop'] = await call('stop')
            report['final'] = await call('get_status')
            assert report['final']['connected']
            assert report['final']['board_uptime_ms'] > report['initial']['board_uptime_ms'], 'Board restarted during the check'
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'connected': report['final']['connected'], 'tools': report['tools'],
                      'distances_cm': report['distances']['distances_cm'], 'snapshots': len(report['watch']['samples']),
                      'stop_acknowledged': report['last_stop']['stop_acknowledged'], 'pwm_restored': report['final']['configured_pwm'],
                      'physical_movement_tested': False, 'report': str(output)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url')
    parser.add_argument('--ready-timeout', type=float, default=60, help='Seconds to wait for Wi-Fi readiness')
    parser.add_argument('--expected-stop-cm', type=float, help='Verify the board-reported stop threshold and ready safety task')
    parser.add_argument('--check-pwm', action='store_true', help='Change then restore PWM configuration while stopped; never send movement')
    parser.add_argument('--output', default=str(ROOT/'outputs/esp32_mcp/acceptance.json'))
    args = parser.parse_args()
    if not math.isfinite(args.ready_timeout) or not 0 < args.ready_timeout <= 300:
        parser.error('--ready-timeout must be finite and between 0 and 300 seconds')
    asyncio.run(check(args))


if __name__ == '__main__':
    main()
