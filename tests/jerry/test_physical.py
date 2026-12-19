"""Stream/manual/depth navigation checks using inert camera and MCP inputs."""
import asyncio
from pathlib import Path
from types import SimpleNamespace
import time
from unittest.mock import patch

import numpy as np
import pytest

from jerry.physical import Packet, PhysicalNode
from realtime_depth_app.src.camera import LatestSlot
from realtime_depth_app.src.robot_avoidance import analyze_depth


@pytest.fixture
def anyio_backend():
    return 'asyncio'


def node():
    frames, results = LatestSlot(), LatestSlot()
    packet = Packet(1, np.zeros((40, 60, 3), np.uint8), time.monotonic())
    frames.put(packet)
    depth = np.tile(np.linspace(0, 1, 60), (40, 1))
    results.put(SimpleNamespace(packet=packet, view=analyze_depth(depth), inference_ms=1))
    return PhysicalNode(frames, results, None, SimpleNamespace(pwm=200, output=Path('/tmp')), None)


class Session:
    def __init__(self, hold=True, fail_stop=False):
        self.calls = []
        self.hold, self.fail_stop = hold, fail_stop

    async def __aenter__(self): return self
    async def __aexit__(self, *args): pass

    async def call(self, name, arguments=None):
        self.calls.append((name, arguments))
        assert name in ('move', 'stop', 'set_pwm'), 'Dashboard must not request telemetry'
        if name == 'move':
            if self.hold:
                await asyncio.Event().wait()
            return {'stop_acknowledged': True}
        if self.fail_stop:
            raise RuntimeError('STOP timeout')
        return {'stop_acknowledged': True}


async def until(predicate):
    for _ in range(100):
        if predicate(): return
        await asyncio.sleep(.01)
    raise AssertionError('Timed out waiting for test state')


@pytest.mark.anyio
async def test_idle_dashboard_sends_no_requests():
    n, session = node(), Session()
    with patch('jerry.physical.Esp32Session', return_value=session):
        task = asyncio.create_task(n.control())
        await until(lambda: n.session_ready)
        await asyncio.sleep(.15)
        assert session.calls == []
        n.halt.set(); await task
    assert [c[0] for c in session.calls] == ['stop']


@pytest.mark.anyio
@pytest.mark.parametrize('failure', ['camera', 'depth', 'stale_depth'])
async def test_automatic_rejects_missing_or_stale_perception(failure):
    n, session = node(), Session()
    if failure == 'camera': n.frames.put(Packet(2, None, time.monotonic()-2))
    if failure == 'depth': n.results.put(None)
    if failure == 'stale_depth': n.results.get().packet.received -= 2
    n.arm(True)
    with patch('jerry.physical.Esp32Session', return_value=session):
        task = asyncio.create_task(n.control())
        await until(lambda: n.session_ready and not n.active)
        n.halt.set(); await task
    assert not any(c[0] == 'move' for c in session.calls)
    assert any(c[0] == 'stop' for c in session.calls)


@pytest.mark.anyio
async def test_automatic_uses_depth_without_sonar_and_stop_interrupts_move():
    n, session = node(), Session()
    n.arm(True)
    with patch('jerry.physical.Esp32Session', return_value=session):
        task = asyncio.create_task(n.control())
        await until(lambda: n.pending_move is not None)
        assert n.snapshot()[2] == {}
        assert not n.manual_move('backward')
        n.arm(False, 'Operator stop')
        await until(lambda: n.pending_move is None)
        n.halt.set(); await task
    moves = [c[1] for c in session.calls if c[0] == 'move']
    assert len(moves) == 1 and moves[0]['duration_s'] == .15
    assert moves[0]['pwm_a'] == moves[0]['pwm_b'] == 200
    assert moves[0]['direction'] != 'backward'


@pytest.mark.anyio
@pytest.mark.parametrize('direction', ['forward', 'backward', 'left', 'right'])
async def test_manual_pulse_needs_no_depth_and_does_not_start_automatic(direction):
    n, session = node(), Session(hold=False)
    n.results.put(None)
    with patch('jerry.physical.Esp32Session', return_value=session):
        task = asyncio.create_task(n.control())
        await until(lambda: n.session_ready)
        assert n.manual_move(direction)
        assert not n.manual_move(direction)
        await until(lambda: n.command_result is not None)
        assert not n.active and not n.command_busy
        n.halt.set(); await task
    moves = [c[1] for c in session.calls if c[0] == 'move']
    assert len(moves) == 1
    assert moves[0]['direction'] == direction and moves[0]['duration_s'] == .15


@pytest.mark.anyio
async def test_stop_cancels_queued_manual_before_direction_is_sent():
    n, session = node(), Session()
    with patch('jerry.physical.Esp32Session', return_value=session):
        task = asyncio.create_task(n.control())
        await until(lambda: n.session_ready)
        assert n.manual_move('forward')
        n.arm(False)
        await asyncio.sleep(.15)
        assert not n.command_busy
        n.halt.set(); await task
    assert not any(c[0] == 'move' for c in session.calls)


@pytest.mark.anyio
async def test_stop_during_pwm_setup_cannot_send_a_late_direction():
    n, session = node(), Session()
    entered, release = asyncio.Event(), asyncio.Event()
    original = session.call

    async def call(name, arguments=None):
        if name == 'set_pwm':
            entered.set()
            await release.wait()
        return await original(name, arguments)

    session.call = call
    n.arm(True)
    with patch('jerry.physical.Esp32Session', return_value=session):
        task = asyncio.create_task(n.control())
        await entered.wait()
        n.arm(False)
        release.set()
        await asyncio.sleep(.15)
        n.halt.set(); await task
    assert not any(c[0] == 'move' for c in session.calls)


@pytest.mark.anyio
async def test_manual_refuses_stale_camera_and_failed_stop_requires_explicit_stop():
    n, session = node(), Session(fail_stop=True)
    n.frames.put(Packet(2, None, time.monotonic()-2))
    with patch('jerry.physical.Esp32Session', return_value=session):
        task = asyncio.create_task(n.control())
        await until(lambda: n.session_ready)
        assert n.manual_move('forward')
        await until(lambda: n.stop_unconfirmed)
        assert not n.manual_move('forward')
        n.arm(True)
        assert not n.active
        session.fail_stop = False
        n.arm(False)
        await until(lambda: not n.stop_unconfirmed)
        n.halt.set(); await task
    assert not any(c[0] == 'move' for c in session.calls)
