"""Desktop client ↔ actual Java server sockets; hardware uses an explicit fake."""
import http.client
import pathlib
import subprocess
import tempfile
import unittest
import urllib.error
import urllib.request
import sys

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from phone_camera.control import PhoneClient, PhoneControlError, location_summary


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        image = pathlib.Path(cls.temp.name) / 'frame.jpg'
        Image.new('RGB', (64, 48)).save(image)
        subprocess.run(['javac', '--release', '8', '-d', cls.temp.name,
            str(ROOT / 'src/org/jerry/phonecamera/StreamServer.java'),
            str(ROOT / 'tests/ServerHarness.java')], check=True)
        cls.proc = subprocess.Popen(['java', '-cp', cls.temp.name,
            'org.jerry.phonecamera.ServerHarness', str(image), 'controls'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        cls.port, cls.token = cls.proc.stdout.readline().split()
        cls.base = f'http://127.0.0.1:{cls.port}/{cls.token}/'
        cls.client = PhoneClient(cls.base)

    @classmethod
    def tearDownClass(cls):
        cls.proc.stdin.close()
        cls.proc.wait(timeout=5)
        cls.proc.stdout.close(); cls.proc.stderr.close()
        cls.temp.cleanup()

    def test_torch_post_and_audio_roundtrip_while_streaming(self):
        with urllib.request.urlopen(self.base + 'stream', timeout=3) as stream:
            self.assertEqual(stream.readline(), b'--jerryframe\r\n')
            self.assertTrue(self.client.set_torch(True)['torch_on'])
            self.assertFalse(self.client.set_torch(False)['torch_on'])
            state = self.client.play_audio(np.zeros(2400, np.float32), 24000)
            self.assertEqual(state['audio_bytes'], 44 + 4800)
            self.assertEqual(state['audio_state'], 'completed')
            self.assertEqual(self.client.stop_audio()['audio_state'], 'stopped')

    def test_gps_status_and_summary(self):
        state = self.client.set_location(True)
        self.assertTrue(state['location_enabled'])
        summary = location_summary(state)
        self.assertIn('27.700000, 85.300000', summary)
        self.assertIn('±5 m', summary)
        self.assertIn('MOCK', summary)
        self.assertIsNone(self.client.set_location(False)['location'])

    def test_control_authentication_methods_and_bounds(self):
        cases = [
            ('GET', 'torch/on', {}, None, 405),
            ('POST', 'torch/on', {}, b'', 403),
            ('POST', 'audio', {'X-Jerry-Control': '1', 'Content-Type': 'audio/wav', 'Content-Length': str(9*1024*1024)}, None, 413),
            ('POST', 'audio', {'X-Jerry-Control': '1', 'Content-Type': 'text/plain'}, b'x'*44, 415),
            ('POST', 'audio', {'X-Jerry-Control': '1', 'Content-Type': 'audio/wav'}, b'x'*44, 409),
        ]
        for method, route, headers, body, expected in cases:
            with self.subTest(method=method, route=route, expected=expected):
                connection = http.client.HTTPConnection('127.0.0.1', int(self.port), timeout=3)
                try:
                    connection.request(method, '/' + self.token + '/' + route, body=body, headers=headers)
                    self.assertEqual(connection.getresponse().status, expected)
                finally:
                    connection.close()
        with self.assertRaises(PhoneControlError):
            PhoneClient(f'http://127.0.0.1:{self.port}/invalid/').set_torch(True)

    def test_stale_and_absent_location_are_not_current_position(self):
        state = self.client.set_location(True)
        state['location']['age_s'] = 60
        self.assertIn('STALE', location_summary(state))
        state['location'] = None
        self.assertIn('waiting', location_summary(state))
        self.assertIn('allow location', location_summary({}))

    def test_url_file_reloaded_and_stream_links_supported(self):
        path = pathlib.Path(self.temp.name) / 'url.txt'
        path.write_text(self.base + 'stream')
        client = PhoneClient(url_file=path)
        self.assertEqual(client.status()['api_version'], 1)
        path.write_text(f'http://127.0.0.1:{self.port}/expired/')
        with self.assertRaises(PhoneControlError):
            client.status()


if __name__ == '__main__':
    unittest.main()
