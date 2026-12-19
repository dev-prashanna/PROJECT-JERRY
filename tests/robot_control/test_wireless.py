import http.server
import json
import threading
import unittest
from robot_control import WirelessRobotController,SensorError


class WirelessClientTests(unittest.TestCase):
    def setUp(self):
        self.commands=[];self.token=0;self.reject=False;self.blocker='none'
        owner=self
        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version='HTTP/1.1'
            def log_message(self,*_):pass
            def do_GET(self):
                owner.commands.append('GET '+self.path)
                data={'schema_version':1,'arm_blocker':owner.blocker,
                      'motor':{'valid':True,'armed':bool(owner.token)}}
                body=json.dumps(data).encode()
                self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            def do_POST(self):
                text=self.rfile.read(int(self.headers['Content-Length'])).decode()
                owner.commands.append(text)
                fields=text.split();status=200;data={'ok':True,'armed':True,'action':'S','pwm':0}
                if self.headers.get('X-Jerry-Control')!='1':status=403
                elif text=='PING':data['armed']=bool(owner.token);data['arm_blocker']=owner.blocker
                elif text=='ARM':owner.token=10
                elif text=='STOP':owner.token=0;data['armed']=False
                elif owner.reject or int(fields[1])!=owner.token:
                    status=409;data={'ok':False,'reason':'front_invalid'}
                else:
                    owner.token+=1;data['action']=fields[2]
                    data['pwm_a']=int(fields[3]);data['pwm_b']=int(fields[4]) if len(fields)==5 else int(fields[3])
                    data['pwm']=max(data['pwm_a'],data['pwm_b'])
                data['token']=0 if text=='PING' else owner.token
                body=json.dumps(data).encode()
                self.send_response(status);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        self.server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.client=WirelessRobotController(f'http://127.0.0.1:{self.server.server_port}')

    def tearDown(self):
        self.client.close()
        self.server.shutdown();self.server.server_close();self.thread.join(1)

    def test_finite_move_uses_new_tokens_and_final_stop(self):
        with self.client as robot:
            robot.arm();robot.move('forward',speed=75,duration=.22)
        moves=[command for command in self.commands if command.startswith('MOVE')]
        self.assertGreaterEqual(len(moves),3)
        self.assertEqual(len(moves),len(set(moves)))
        self.assertTrue(all(command.endswith('F 75') for command in moves))
        self.assertEqual(self.commands[-1],'STOP')

    def test_fault_does_not_rearm_or_replay(self):
        self.client.arm();self.reject=True
        with self.assertRaisesRegex(SensorError,'front_invalid'):
            self.client.move('left',speed=60,duration=.3)
        self.assertEqual(self.commands,['PING','ARM','MOVE 10 L 60','STOP'])

    def test_readiness_blocker_prevents_arm(self):
        self.blocker='front_needs_three_valid_samples'
        with self.assertRaisesRegex(SensorError,self.blocker):self.client.arm()
        self.assertEqual(self.commands,['PING'])

    def test_independent_pwm_values(self):
        self.client.arm()
        data=self.client.move('forward',speed=0,speed_b=140,duration=.12)
        self.assertEqual((data['pwm_a'],data['pwm_b']),(0,140))
        self.assertTrue(any(command.endswith(' F 0 140') for command in self.commands))

    def test_compact_status_uses_independent_control_target(self):
        client=WirelessRobotController('http://127.0.0.1/',control_port=self.server.server_port)
        try:
            data=client.status()
            self.assertEqual(data['arm_blocker'],'none')
            self.assertEqual(self.commands,['GET /api/status'])
        finally:client.close()

    def test_invalid_pwm_and_unarmed_commands_never_move(self):
        for value in (0,256,True):
            with self.assertRaises(ValueError):self.client.move('forward',speed=value)
        with self.assertRaisesRegex(SensorError,'ARM'):self.client.move('forward')
        self.assertEqual(self.commands,[])
