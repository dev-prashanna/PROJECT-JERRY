"""Real serial I/O over a local pseudo-terminal; no robot is connected."""
import json
import os
import pty
import select
import threading
import time
import unittest
from robot_control import RobotController, RobotError


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.master, self.slave = pty.openpty()
        self.port = os.ttyname(self.slave)
        self.done = threading.Event()
        self.commands = []
        self.armed = False
        self.action = 'S'
        self.block = False
        self.silent_motion = False
        self.thread = threading.Thread(target=self.device, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.done.set(); self.thread.join(1)
        os.close(self.master); os.close(self.slave)

    def device(self):
        buffer = bytearray()
        while not self.done.is_set():
            if not select.select([self.master], [], [], .03)[0]: continue
            buffer.extend(os.read(self.master, 1024))
            while b'\n' in buffer:
                raw, _, rest = buffer.partition(b'\n'); buffer = bytearray(rest)
                fields = raw.decode().split()
                if len(fields) < 2: continue
                verb, request_id = fields[:2]
                self.commands.append((time.monotonic(), fields))
                ok, reason = True, 'test'
                if verb == 'STOP': self.armed = False; self.action = 'S'
                elif verb == 'ARM': self.armed = True
                elif verb == 'MOVE':
                    if self.silent_motion: continue
                    if self.block or not self.armed:
                        self.armed = False; self.action = 'S'; ok = False; reason = 'front_obstacle'
                    else: self.action = fields[2]
                answer = {'id': int(request_id), 'ok': ok, 'armed': self.armed,
                    'action': self.action, 'front_raw_cm': 3 if self.block else 20,
                    'back_raw_cm': 20, 'reason': reason}
                if verb == 'MOVE' and ok:
                    answer.update(pwm_a=int(fields[3]),pwm_b=int(fields[4]) if len(fields)==5 else int(fields[3]))
                if verb == 'T': answer.update(schema_version=1, payload='x'*2000)
                # A stale acknowledgement must not be mistaken for this request.
                old = dict(answer, id=int(request_id)-1)
                os.write(self.master, (json.dumps(old)+'\n'+json.dumps(answer)+'\n').encode())

    def test_connect_and_status_never_move_or_arm(self):
        with RobotController(self.port) as robot:
            self.assertFalse(robot.status()['armed'])
            self.assertFalse(any(c[1][0] in ('ARM', 'MOVE') for c in self.commands))
        self.assertEqual(self.commands[-1][1][0], 'STOP')

    def test_finite_move_heartbeats_and_final_stop(self):
        with RobotController(self.port) as robot:
            robot.arm(); robot.move('forward', speed=80, duration=.32)
            self.assertFalse(robot.status()['armed'])
        moves = [stamp for stamp, command in self.commands if command[0] == 'MOVE']
        self.assertGreaterEqual(len(moves), 3)
        self.assertLess(max(b-a for a,b in zip(moves, moves[1:])), .25)
        self.assertEqual(self.commands[-1][1][0], 'STOP')

    def test_obstacle_rejection_never_auto_rearms(self):
        with RobotController(self.port) as robot:
            robot.arm(); self.block = True
            with self.assertRaisesRegex(RobotError, 'front_obstacle'):
                robot.move('backward', duration=.3)
            self.assertEqual(sum(c[1][0] == 'ARM' for c in self.commands), 1)
            self.assertEqual(self.commands[-1][1][0], 'STOP')

    def test_independent_motor_pwm(self):
        with RobotController(self.port) as robot:
            robot.arm()
            data=robot.move('forward',speed=0,speed_b=140,duration=.12)
            self.assertEqual((data['pwm_a'],data['pwm_b']),(0,140))
        moves=[command for _,command in self.commands if command[0]=='MOVE']
        self.assertTrue(all(command[2:]==['F','0','140'] for command in moves))

    def test_missing_motion_ack_stops_instead_of_replaying(self):
        with RobotController(self.port, timeout=.12) as robot:
            robot.arm(); self.silent_motion = True
            with self.assertRaisesRegex(RobotError, 'timed out'):
                robot.move('left', duration=.5)
            self.assertEqual(sum(c[1][0] == 'MOVE' for c in self.commands), 1)
            self.assertEqual(self.commands[-1][1][0], 'STOP')

    def test_invalid_arguments_never_send_motion(self):
        with RobotController(self.port) as robot:
            for arguments in [dict(speed=256), dict(speed=0), dict(speed=True), dict(duration=float('nan')), dict(duration=-1)]:
                with self.assertRaises(ValueError): robot.move('forward', **arguments)
            self.assertFalse(any(c[1][0] == 'MOVE' for c in self.commands))

    def test_large_sensor_json_is_received_over_usb(self):
        with RobotController(self.port) as robot:
            data=robot.read_sensors()
            self.assertEqual(data['schema_version'],1)
            self.assertEqual(len(data['payload']),2000)
            self.assertFalse(any(c[1][0] in ('ARM','MOVE') for c in self.commands))

if __name__ == '__main__': unittest.main()
