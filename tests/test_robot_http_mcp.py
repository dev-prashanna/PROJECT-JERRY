"""Direct MCP tool behavior against a fake board; no physical motor commands."""
import asyncio
import pytest

import robot_http_mcp as server
from robot_http import SensorValues


class FakeRobot:
    base_url = 'http://fake-board'

    def __init__(self):
        self.calls = []

    def sensors(self):
        self.calls.append('sensors')
        return SensorValues(123, 1.5, -2.0, 3.0)

    def safety_status(self):
        self.calls.append('safety_status')
        return {'firmware': 'jerry-ir-safety-1', 'safetyTaskReady': True,
                'frontIrConfigured': True, 'motorFault': False,
                'emergencyStop': False, 'frontBlocked': False}

    def set_speed(self, motor, pwm):
        self.calls.append(f'speed{motor}:{pwm}')
        return f'Speed{motor} set to {pwm}'

    def start(self, direction, duration_ms=None):
        self.calls.append((direction, duration_ms))
        return 'Turning Right'

    def stop(self):
        self.calls.append('stop')
        return 'Car Stopped'


def test_mcp_reads_and_bounded_move_stops(monkeypatch):
    asyncio.run(_reads_and_move(monkeypatch))


async def _reads_and_move(monkeypatch):
    board = FakeRobot()
    monkeypatch.setattr(server, 'robot', board)
    reading = await server.read_sensors()
    assert reading['sensors'] == {'ldr_value': 123, 'pitch': 1.5, 'roll': -2.0, 'yaw': 3.0}
    result = await server.move('right', .1)
    assert result['stop_ack'] == 'Car Stopped'
    assert result['pwm_a'] == result['pwm_b'] == 180
    assert board.calls == ['sensors', 'safety_status', 'speed1:180', 'speed2:180', ('right', 100), 'stop']


def test_stop_preempts_active_move(monkeypatch):
    asyncio.run(_stop_preempts(monkeypatch))


async def _stop_preempts(monkeypatch):
    board = FakeRobot()
    monkeypatch.setattr(server, 'robot', board)
    task = asyncio.create_task(server.move('right', 2., 150))
    for _ in range(100):
        if ('right', 2000) in board.calls:
            break
        await asyncio.sleep(.01)
    assert ('right', 2000) in board.calls
    response = await server.stop()
    result = await asyncio.wait_for(task, 1)
    assert response['stop_ack'] == result['stop_ack'] == 'Car Stopped'
    assert board.calls.count('stop') >= 1


def test_two_second_forward_at_200_is_accepted_and_stoppable(monkeypatch):
    asyncio.run(_two_second_forward(monkeypatch))


async def _two_second_forward(monkeypatch):
    board = FakeRobot()
    monkeypatch.setattr(server, 'robot', board)
    task = asyncio.create_task(server.move('forward', 2.0, 200))
    for _ in range(100):
        if ('forward', 2000) in board.calls:
            break
        await asyncio.sleep(.01)
    assert ('forward', 2000) in board.calls
    await server.stop()
    result = await asyncio.wait_for(task, 1)
    assert result['pwm_a'] == result['pwm_b'] == 200
    assert result['duration_s_requested'] == 2.0
    assert board.calls.index('speed1:200') < board.calls.index(('forward', 2000))
    assert board.calls[-1] == 'stop'


def test_missing_motor_guard_blocks_direction_and_requests_stop(monkeypatch):
    asyncio.run(_missing_guard(monkeypatch))


async def _missing_guard(monkeypatch):
    board = FakeRobot()
    board.safety_status = lambda: {'firmware': 'jerry-ir-safety-1',
                                   'safetyTaskReady': False, 'frontIrConfigured': True}
    monkeypatch.setattr(server, 'robot', board)
    with pytest.raises(Exception, match='motor guard'):
        await server.move('forward', 2.0, 200)
    assert not any(isinstance(call, tuple) and call[0] == 'forward' for call in board.calls)
    assert board.calls[-1] == 'stop'
