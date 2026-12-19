"""Exercise the remote JSON client over actual local HTTP sockets."""
import copy
import http.server
import json
import tempfile
from pathlib import Path
import threading
import unittest
import io
from contextlib import redirect_stdout
from unittest.mock import patch
from robot_control import SensorClient, SensorError

class SensorClientTests(unittest.TestCase):
 def setUp(self):
  self.commands=[];self.polls=0;self.calibrating=False;self.blocked=False;self.invalid_schema=False;self.truncated=False
  owner=self
  class Handler(http.server.BaseHTTPRequestHandler):
   def log_message(self,*_):pass
   def reply(self,data,status=200):
    body=json.dumps(data).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
   def do_GET(self):
    owner.polls+=1
    if owner.truncated:
     self.send_response(200);self.send_header('Content-Length','500');self.end_headers()
     self.wfile.write(b'{"schema_version":');self.close_connection=True;return
    self.reply({'schema_version':9 if owner.invalid_schema else 1,'sensors':{
      'ldr':{'valid':True,'raw_adc':1234},'dht':{'valid':False,'temperature_c':None},
      'ultrasonic':{'front':{'valid':False,'raw_cm':None}},
      'mpu6050':{'valid':True,'calibrated':True,'origin_id':2 if owner.calibrating else 1,'calibration_state':'calibrated'}
    }})
   def do_POST(self):
    body=self.rfile.read(int(self.headers.get('Content-Length',0)))
    owner.commands.append((self.path,body))
    if owner.blocked:self.reply({'error':'Stop and disarm motors first'},409)
    elif self.path=='/api/calibrate':owner.calibrating=True;self.reply({'accepted':True},202)
    else:self.reply({'accepted':True})
  self.server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
  self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
  self.url=f'http://127.0.0.1:{self.server.server_port}'
 def tearDown(self):self.server.shutdown();self.server.server_close();self.thread.join(1)
 def test_json_read_preserves_invalid_nulls(self):
  data=SensorClient(self.url).read()
  self.assertEqual(data['sensors']['ldr']['raw_adc'],1234)
  self.assertIsNone(data['sensors']['dht']['temperature_c'])
  self.assertFalse(self.commands)
 def test_incomplete_http_response_is_a_recoverable_sensor_error(self):
  self.truncated=True
  with self.assertRaisesRegex(SensorError,'unavailable'):SensorClient(self.url).read()
  self.truncated=False
  self.assertEqual(SensorClient(self.url).read()['schema_version'],1)
 def test_cli_defaults_to_http(self):
  from robot_control.__main__ import main
  output=io.StringIO()
  with patch('sys.argv',['robot_control','--url',self.url,'sensors']),redirect_stdout(output):
   main()
  self.assertEqual(json.loads(output.getvalue())['sensors']['ldr']['raw_adc'],1234)
  self.assertEqual(self.polls,1)
  self.assertFalse(self.commands)
 def test_calibration_uses_post_and_waits_for_new_origin(self):
  state=SensorClient(self.url).calibrate()
  self.assertEqual(state['origin_id'],2);self.assertEqual(self.commands[0][0],'/api/calibrate')
 def test_motor_interlock_error_is_visible(self):
  self.blocked=True
  with self.assertRaisesRegex(SensorError,'disarm'):SensorClient(self.url).calibrate()
 def test_configure_dht_validates_model(self):
  client=SensorClient(self.url);client.configure_dht(22)
  self.assertEqual(json.loads(self.commands[-1][1]),{'dht_type':22})
  with self.assertRaises(ValueError):client.configure_dht(99)
 def test_url_file_and_schema_validation(self):
  with tempfile.TemporaryDirectory() as folder:
   path=Path(folder)/'robot_url.txt';path.write_text(self.url+'/api/sensors')
   client=SensorClient(url_file=path);self.assertEqual(client.read()['schema_version'],1)
   self.invalid_schema=True
   with self.assertRaisesRegex(SensorError,'schema'):client.read()
if __name__=='__main__':unittest.main()
