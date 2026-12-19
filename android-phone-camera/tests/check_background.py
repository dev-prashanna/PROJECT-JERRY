"""Run against an already streaming emulator with adb forward tcp:18080 tcp:8080."""
import io
import json
import pathlib
import subprocess
import time
import urllib.request
import xml.etree.ElementTree as ET
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
ADB = ['adb', '-s', 'emulator-5554']
def adb(*args):
    return subprocess.run(ADB + list(args), check=True, capture_output=True, text=True).stdout

root = ET.parse(ROOT / 'build/emulator-service-running.xml')
for node in root.iter('node'):
    text = node.get('text', '')
    if 'http://' in text:
        path = '/' + text.split('http://', 1)[1].strip().split('/', 1)[1]
        break
else:
    raise RuntimeError([n.get('text') for n in root.iter('node') if n.get('text')])
base = 'http://127.0.0.1:18080' + path

def status():
    with urllib.request.urlopen(base + 'status', timeout=5) as response:
        return json.load(response)

def frame(stream):
    assert stream.readline() == b'--jerryframe\r\n'
    headers = {}
    while True:
        line = stream.readline()
        if line == b'\r\n': break
        assert line, 'Stream closed'
        key, value = line.decode().split(':', 1)
        headers[key.lower()] = value.strip()
    image = Image.open(io.BytesIO(stream.read(int(headers['content-length']))))
    image.load()
    assert image.size == (640, 480), image.size
    assert stream.read(2) == b'\r\n'

last = status()['frames']
with urllib.request.urlopen(base + 'stream', timeout=5) as stream:
    for label, args in [
        ('Home', ('shell', 'input', 'keyevent', 'KEYCODE_HOME')),
        ('return', ('shell', 'am', 'start', '-n', 'org.jerry.phonecamera/.MainActivity')),
        ('Back', ('shell', 'input', 'keyevent', 'KEYCODE_BACK')),
        ('screen off', ('shell', 'input', 'keyevent', 'KEYCODE_SLEEP')),
        ('screen on', ('shell', 'input', 'keyevent', 'KEYCODE_WAKEUP')),
    ]:
        adb(*args)
        for _ in range(15): frame(stream)
        current = status()
        assert current['camera'] and current['frames'] > last, current
        print(label, ': continuous connection, same token, frames', last, '->', current['frames'], flush=True)
        last = current['frames']
    adb('shell', 'am', 'start', '-n', 'org.jerry.phonecamera/.MainActivity')
    adb('shell', 'input', 'keyevent', 'KEYCODE_MENU')
print('Background streaming passed.')
