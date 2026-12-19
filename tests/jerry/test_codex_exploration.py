"""The Codex motion gate is exercised without contacting the ESP32."""
import pytest

from jerry_codex.exploration import Exploration, ExplorationError


class FakeRobot:
    def __init__(self):
        self._sequence = 0
        self.calls = []

    def set_speed(self, motor, pwm):
        self.calls.append(('speed', motor, pwm))

    def _get(self, direction, **params):
        self.calls.append(('direction', direction, params['duration_ms']))
        return 'accepted'

    def stop(self):
        self.calls.append(('stop',))
        return 'stopped'


@pytest.fixture
def setup(monkeypatch):
    now = [0.0]
    robot = FakeRobot()
    board = {'firmware': 'jerry-ir-safety-1', 'safetyTaskReady': True,
             'frontIrConfigured': True, 'frontDist': 100, 'backDist': 100,
             'frontBlocked': False}
    camera = {'age_s': 0.1, 'image_path': '/tmp/frame.png'}
    depth = {'age_s': 0.1, 'grid': {'scores': [[0.2] * 4 for _ in range(3)]}}

    def aura(method, **params):
        return {'get_camera_frame': camera, 'get_depth_map': depth,
                'get_status': {'bridge': 'connected'}}[method]

    controller = Exploration(robot_factory=lambda: robot,
                             sensor_reader=lambda *args, **kwargs: board,
                             aura_reader=aura, clock=lambda: now[0])
    monkeypatch.setattr('jerry_codex.exploration.time.sleep', lambda _: None)
    return controller, robot, now, board, camera, depth


def test_one_inspection_allows_one_bounded_move(setup):
    controller, robot, _, _, _, _ = setup
    session = controller.start()['session_id']
    token = controller.inspect(session)['inspection_id']
    result = controller.move(session, token, 'forward')
    assert result['physical_motion_verified'] is False
    assert ('direction', 'forward', 350) in robot.calls
    assert robot.calls[-1] == ('stop',)
    with pytest.raises(ExplorationError, match='fresh unused inspection'):
        controller.move(session, token, 'forward')
    assert [call for call in robot.calls if call[0] == 'direction'] == [('direction', 'forward', 350)]


def test_missing_input_and_stale_inspection_block_movement(setup):
    controller, robot, now, board, camera, depth = setup
    session = controller.start()['session_id']
    board['safetyTaskReady'] = False
    with pytest.raises(ExplorationError, match='motor guard'):
        controller.inspect(session)
    board['safetyTaskReady'] = True
    depth['grid']['scores'][0][0] = None
    with pytest.raises(ExplorationError, match='incomplete'):
        controller.inspect(session)
    depth['grid']['scores'][0][0] = 0.2
    camera['age_s'] = 3.0
    with pytest.raises(ExplorationError, match='stale'):
        controller.inspect(session)
    camera['age_s'] = 0.1
    board['frontDist'] = 10
    token = controller.inspect(session)['inspection_id']
    with pytest.raises(ExplorationError, match='clearance'):
        controller.move(session, token, 'forward')
    board['frontDist'] = 100
    token = controller.inspect(session)['inspection_id']
    now[0] = 4.0
    with pytest.raises(ExplorationError, match='expired'):
        controller.move(session, token, 'forward')
    assert not any(call[0] == 'direction' for call in robot.calls)


def test_stop_revokes_session(setup):
    controller, robot, _, _, _, _ = setup
    session = controller.start()['session_id']
    token = controller.inspect(session)['inspection_id']
    assert controller.stop()['physical_stop_verified'] is False
    with pytest.raises(ExplorationError, match='matching active'):
        controller.move(session, token, 'forward')
    assert robot.calls == [('stop',)]
