"""Exercise actual HTTP sockets and decode the multipart JPEG on the PC."""
import io
import pathlib
import subprocess
import tempfile
import unittest
import urllib.error
import urllib.request
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]

class StreamTests(unittest.TestCase):
    def test_http_stream_and_shutdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = pathlib.Path(tmp) / 'frame.jpg'
            Image.new('RGB', (64, 48), (32, 180, 80)).save(image)
            subprocess.run(['javac', '--release', '8', '-d', tmp,
                str(ROOT / 'src/org/jerry/phonecamera/StreamServer.java'),
                str(ROOT / 'tests/ServerHarness.java')], check=True)
            proc = subprocess.Popen(['java', '-cp', tmp, 'org.jerry.phonecamera.ServerHarness', str(image)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                port, token = proc.stdout.readline().split()
                base = f'http://127.0.0.1:{port}/{token}/'
                self.assertIn(b'Jerry Phone Camera', urllib.request.urlopen(base, timeout=3).read())
                self.assertIn(b'"camera":true', urllib.request.urlopen(base + 'status', timeout=3).read())
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(f'http://127.0.0.1:{port}/wrong/stream', timeout=3)
                self.assertEqual(error.exception.code, 404)
                self.assertEqual(urllib.request.urlopen(base + 'capture', timeout=3).read(), image.read_bytes())
                with urllib.request.urlopen(base + 'stream', timeout=3) as response:
                    self.assertIn('multipart/x-mixed-replace', response.headers['Content-Type'])
                    self.assertEqual(response.readline(), b'--jerryframe\r\n')
                    headers = {}
                    while True:
                        line = response.readline()
                        if line == b'\r\n': break
                        key, value = line.decode().split(':', 1)
                        headers[key.lower()] = value.strip()
                    frame = response.read(int(headers['content-length']))
                    decoded = Image.open(io.BytesIO(frame))
                    self.assertEqual(decoded.size, (64, 48))
                    proc.stdin.close()
                    proc.wait(timeout=5)  # Closing the server wakes an active waiting stream.
                    self.assertEqual(proc.returncode, 0)
            finally:
                if proc.poll() is None: proc.kill(); proc.wait()
                proc.stdout.close(); proc.stderr.close()

if __name__ == '__main__': unittest.main()
