import asyncio
import unittest

from esp32_mcp.controller import Robot, RobotError
from fake_board import Board


class ControllerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.board = Board()
        self.robot = Robot(self.board.url, timeout=.5, stale_after=.15)

    async def asyncTearDown(self):
        await self.robot.close()
        await asyncio.to_thread(self.board.close)

    async def wait_for(self, predicate):
        for _ in range(200):
            if predicate():
                return
            await asyncio.sleep(.005)
        self.fail('Timed out waiting for test state')

    async def test_read_only_start_and_shared_distance_collector(self):
        await self.robot.start()
        await self.wait_for(lambda: self.robot._latest is not None)
        first = await self.robot.distances()
        second = await self.robot.distances()
        self.assertTrue(first['connected'])
        self.assertEqual(first['distances_cm']['front']['raw_cm'], 20.)
        self.assertEqual(first['received_at'], second['received_at'])
        self.assertIsNone(first['distances_cm']['front']['sample_age_ms'])
        self.assertTrue(all(path == '/getSensorData' for path in self.board.calls))

    async def test_both_pwm_channels_and_finite_move_always_stop(self):
        result = await self.robot.set_pwm(45, 90)
        self.assertEqual(result['configured_pwm'], {'a': 45, 'b': 90})
        self.assertEqual(self.board.applied, (0, 0))
        result = await self.robot.move('forward', .06, 70, 110)
        self.assertTrue(result['movement_request_acknowledged'])
        self.assertTrue(result['stop_acknowledged'])
        self.assertEqual(result['phase'], 'duration_elapsed')
        self.assertEqual(self.board.calls.count('/forward'), 1)
        self.assertEqual(self.board.calls[-1], '/stop')
        self.assertEqual(self.board.applied, (0, 0))
        self.assertFalse(result['physical_movement_verified'])

    async def test_status_consumes_collector_without_extra_http_and_rejects_stale_data(self):
        self.robot.poll_interval = 5
        await self.robot.start()
        await self.wait_for(lambda: self.robot._latest is not None)
        count = len(self.board.calls)
        for _ in range(20):
            self.assertTrue((await self.robot.status())['connected'])
        self.assertEqual(len(self.board.calls), count)
        self.robot._received -= 10
        state = await self.robot.status()
        self.assertFalse(state['connected'])
        self.assertIsNone(state['distances_cm']['rear']['raw_cm'])
        self.assertEqual(len(self.board.calls), count)

    async def test_expired_perception_budget_never_energizes_motors(self):
        self.board.read_delay = .15
        with self.assertRaisesRegex(RobotError, 'freshness budget'):
            await self.robot.move('forward', .15, max_preparation_s=.03)
        self.assertNotIn('/forward', self.board.calls)
        self.assertEqual(self.board.applied, (0, 0))

    async def test_stop_is_independent_of_move_and_pwm_refuses_active_move(self):
        task = asyncio.create_task(self.robot.move('left', 2))
        await self.wait_for(lambda: self.board.action == 'left')
        with self.assertRaisesRegex(RobotError, 'Stop the current movement'):
            await self.robot.set_pwm(100)
        with self.assertRaisesRegex(RobotError, 'already active'):
            await self.robot.move('right', .1)
        stop = await self.robot.stop()
        self.assertTrue(stop['stop_acknowledged'])
        result = await asyncio.wait_for(task, 1)
        self.assertEqual(result['phase'], 'operator_stop')
        self.assertEqual(self.board.action, 'stop')

    async def test_stop_during_slow_preparation_never_sends_direction(self):
        self.board.read_delay = .15
        task = asyncio.create_task(self.robot.move('backward', .1))
        await self.wait_for(lambda: '/getSensorData' in self.board.calls)
        await self.robot.stop()
        result = await task
        self.assertEqual(result['phase'], 'operator_stop')
        self.assertNotIn('/backward', self.board.calls)

    async def test_late_direction_reply_is_stopped_again_without_replay(self):
        self.board.direction_delay = .15
        task = asyncio.create_task(self.robot.move('forward', .2))
        await self.wait_for(lambda: '/forward' in self.board.calls)
        await self.robot.stop()
        await task
        self.assertEqual(self.board.action, 'stop')
        self.assertEqual(self.board.calls.count('/forward'), 1)
        self.assertEqual(self.board.calls[-1], '/stop')
        self.assertGreaterEqual(self.board.calls.count('/stop'), 2)

    async def test_uncertain_move_attempt_is_not_retried_and_stop_still_sent(self):
        self.board.fail.add('/forward')
        with self.assertRaisesRegex(RobotError, 'not retried'):
            await self.robot.move('forward', .1)
        self.assertEqual(self.board.calls.count('/forward'), 1)
        self.assertEqual(self.board.calls[-1], '/stop')
        self.assertEqual(self.board.action, 'stop')
        self.assertEqual(self.robot.snapshot()['last_host_command']['phase'], 'failed')

    async def test_cancellation_sends_stop(self):
        task = asyncio.create_task(self.robot.move('right', 2))
        await self.wait_for(lambda: self.board.action == 'right')
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.board.action, 'stop')
        self.assertEqual(self.robot.snapshot()['last_host_command']['phase'], 'cancelled')

    async def test_failed_stop_is_reported_as_unknown_not_success(self):
        self.board.fail.add('/stop')
        with self.assertRaisesRegex(RobotError, 'motor state is unknown'):
            await self.robot.move('forward', .05)
        self.assertFalse(self.robot.snapshot()['last_host_command']['stop_acknowledged'])
        self.assertEqual(self.board.calls.count('/forward'), 1)
        self.board.fail.clear()
        await self.robot.stop()

    async def test_host_does_not_duplicate_firmware_distance_policy(self):
        # GPIO collision prevention is tested against the actual ESP32 source.
        # The host must not implement a separate threshold from stale snapshots.
        self.board.front = 6.9
        self.board.rear = 3.9
        await self.robot.move('forward', .05)
        self.assertEqual(self.board.calls.count('/forward'), 1)
        self.assertEqual(self.board.calls[-1], '/stop')
        self.assertEqual(self.board.action, 'stop')

    async def test_null_sensor_and_stale_or_failed_telemetry_are_explicit(self):
        self.board.front = None
        await self.robot.refresh()
        state = await self.robot.distances()
        self.assertFalse(state['distances_cm']['front']['valid'])
        self.assertIsNone(state['distances_cm']['front']['raw_cm'])
        await asyncio.sleep(.17)
        self.assertFalse(self.robot.snapshot()['connected'])
        self.assertIsNone(self.robot.snapshot()['distances_cm']['rear']['raw_cm'])
        self.board.fail.add('/getSensorData')
        self.assertFalse((await self.robot.status())['connected'])
        self.assertEqual(self.robot.snapshot()['distances_cm']['front']['fault'], 'telemetry_unavailable')

    async def test_invalid_values_never_send_motor_requests(self):
        for value in (-1, 256, True, 1.5, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                await self.robot.set_pwm(value)
        for value in (-1, 0, 6, float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                await self.robot.move('forward', value)
        with self.assertRaises(ValueError):
            await self.robot.move('diagonal', .1)
        self.assertEqual(self.board.calls, [])

    async def test_bad_sensor_json_cannot_be_reported_as_fresh(self):
        self.board.front = float('nan')
        with self.assertRaises(RobotError):
            await self.robot.refresh()
        self.assertFalse(self.robot.snapshot()['connected'])

    async def test_close_stops_and_waits_for_inflight_movement(self):
        self.board.direction_delay = .15
        task = asyncio.create_task(self.robot.move('forward', 2))
        await self.wait_for(lambda: '/forward' in self.board.calls)
        await self.robot.close()
        await task
        self.assertEqual(self.board.action, 'stop')
        self.assertEqual(self.board.calls[-1], '/stop')
        with self.assertRaisesRegex(RobotError, 'closed'):
            await self.robot.move('left', .05)

    async def test_partial_pwm_failure_cannot_start_movement(self):
        self.board.fail.add('/setSpeed2')
        with self.assertRaisesRegex(RobotError, 'not retried'):
            await self.robot.move('forward', .05, 80, 90)
        self.assertNotIn('/forward', self.board.calls)
        self.assertEqual(self.board.calls.count('/setSpeed1'), 1)
        self.assertEqual(self.board.calls.count('/setSpeed2'), 1)
        self.assertEqual(self.board.action, 'stop')

    async def test_firmware_safety_metadata_and_motor_action_are_reported(self):
        self.board.extra_telemetry = {'motor_action': 'S', 'obstacle_stop_cm': 7., 'sensor_task_ready': True,
                                     'front_obstacle': True, 'rear_obstacle': False}
        state = await self.robot.status()
        self.assertTrue(state['firmware_motor_state_available'])
        self.assertEqual(state['motor_action'], 'S')
        self.assertEqual(state['firmware_safety']['obstacle_stop_cm'], 7.)
        self.assertTrue(state['firmware_safety']['front_obstacle'])
        self.board.extra_telemetry['sensor_task_ready'] = 'yes'
        with self.assertRaisesRegex(RobotError, 'sensor_task_ready'):
            await self.robot.refresh()
        self.assertFalse(self.robot.snapshot()['firmware_motor_state_available'])
        self.assertIsNone(self.robot.snapshot()['motor_action'])

    async def test_sensor_free_stop_interrupts_movement_without_sensor_requests(self):
        self.robot.telemetry = False
        task = asyncio.create_task(self.robot.move('left', 2, 200))
        await self.wait_for(lambda: self.board.action == 'left')
        await self.robot.stop()
        result = await task
        self.assertEqual(result['phase'], 'operator_stop')
        self.assertEqual(self.board.action, 'stop')
        self.assertNotIn('/getSensorData', self.board.calls)

    async def test_sensor_free_uncertain_move_is_not_replayed_and_failed_stop_is_explicit(self):
        self.robot.telemetry = False
        self.board.fail.update(('/forward', '/stop'))
        with self.assertRaisesRegex(RobotError, 'motor state is unknown'):
            await self.robot.move('forward', .1, 200)
        self.assertEqual(self.board.calls.count('/forward'), 1)
        self.assertFalse(self.robot.snapshot()['last_host_command']['stop_acknowledged'])
        self.assertNotIn('/getSensorData', self.board.calls)
        self.board.fail.clear()
        await self.robot.stop()
