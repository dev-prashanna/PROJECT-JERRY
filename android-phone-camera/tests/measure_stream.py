"""Measure delivered MJPEG rate, inter-frame gaps and decode success on this PC."""
import argparse
import io
import json
from pathlib import Path
import statistics
import time
import urllib.request
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('--url', help='Full viewer URL; defaults to project url.txt')
parser.add_argument('--seconds', type=float, default=10)
args = parser.parse_args()
base = (args.url or (Path(__file__).resolve().parents[2] / 'url.txt').read_text()).strip().rstrip('/') + '/'
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
times, sizes = [], []
with opener.open(base + 'stream', timeout=6) as stream:
    start = time.monotonic()
    while time.monotonic() - start < args.seconds:
        boundary = stream.readline()
        if not boundary: raise RuntimeError('Disconnected')
        headers = {}
        while True:
            line = stream.readline()
            if line == b'\r\n': break
            if not line: raise RuntimeError('Disconnected in headers')
            key, value = line.decode().split(':', 1)
            headers[key.lower()] = value.strip()
        data = stream.read(int(headers['content-length']))
        assert stream.read(2) == b'\r\n'
        image = Image.open(io.BytesIO(data)); image.load()
        sizes.append(len(data)); times.append(time.monotonic())
    elapsed = times[-1] - times[0]
    gaps = sorted((b-a)*1000 for a,b in zip(times, times[1:]))
    if not gaps: raise RuntimeError('Not enough frames')
    result = {'frames': len(times), 'fps': round((len(times)-1)/elapsed, 1),
        'median_gap_ms': round(statistics.median(gaps), 1),
        'p95_gap_ms': round(gaps[min(len(gaps)-1, int(len(gaps)*.95))], 1),
        'resolution': list(image.size), 'mbps': round(sum(sizes[1:])*8/elapsed/1e6, 2)}
print(json.dumps(result, indent=2))
with opener.open(base+'status', timeout=5) as response:
    print('Phone status:', response.read().decode())
