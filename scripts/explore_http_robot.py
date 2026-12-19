#!/usr/bin/env python3
"""Capture the phone camera and run bounded physical robot pulses for three minutes."""
import json
from pathlib import Path
import sys
from threading import Event, Lock, Thread
import time
from urllib.request import ProxyHandler, Request, build_opener
from datetime import datetime, timezone

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robot_http import RobotHTTP

ROBOT = RobotHTTP('http://192.168.1.89', timeout=3.)
CAMERA = 'http://192.168.1.67:8080/cf5707c3a7bf653bbd4087d0989110a6/capture'
HTTP = build_opener(ProxyHandler({}))
OUT = ROOT/'outputs/robot_exploration'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
samples, frames, moves, errors = [], [], [], []
guard, done = Lock(), Event()
start = time.monotonic()


def save():
    with guard:
        record = {'elapsed_s': round(time.monotonic()-start, 3), 'pwm': 255,
                  'ldr_values': [row['ldr_value'] for row in samples],
                  'sensor_samples': list(samples), 'frames': list(frames),
                  'moves': list(moves), 'errors': list(errors)}
    temporary = OUT/'report.tmp'
    temporary.write_text(json.dumps(record, indent=2))
    temporary.replace(OUT/'report.json')


def sensors():
    while not done.is_set() and len(samples) < 100:
        try:
            value = ROBOT.sensors()
            with guard:
                samples.append({'elapsed_s': round(time.monotonic()-start, 3),
                                'ldr_value': value.ldr_value, 'pitch': value.pitch,
                                'roll': value.roll, 'yaw': value.yaw})
            save()
            print('LDR', len(samples), value.ldr_value, flush=True)
        except Exception as exc:
            with guard: errors.append({'sensor_error': str(exc), 'elapsed_s': time.monotonic()-start})
            save()
        done.wait(1.5)


def picture(index):
    with HTTP.open(Request(CAMERA, headers={'Cache-Control': 'no-cache'}), timeout=5) as reply:
        data = reply.read()
        if reply.headers.get_content_type() != 'image/jpeg' or not data.startswith(b'\xff\xd8'):
            raise RuntimeError('Camera snapshot is not a JPEG')
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None: raise RuntimeError('Camera JPEG decode failed')
    h, w = frame.shape[:2]
    edges = cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 75, 150)[int(h*.35):int(h*.85)]
    left = float(np.mean(edges[:, :int(w*.45)] > 0))
    right = float(np.mean(edges[:, int(w*.55):] > 0))
    direction = 'left' if left < right else 'right'
    path = OUT/'frames'/f'{index:03d}.jpg'
    path.write_bytes(data)
    with guard:
        frames.append({'elapsed_s': round(time.monotonic()-start, 3), 'file': str(path.relative_to(OUT)),
                       'left_edge_fraction': round(left, 4), 'right_edge_fraction': round(right, 4),
                       'direction': direction})
    save()
    return direction


def stop():
    failure = None
    for _ in range(3):
        try:
            response = ROBOT.stop()
            if response != 'Car Stopped': raise RuntimeError(response)
            return response
        except Exception as exc:
            failure = exc
            time.sleep(.15)
    raise RuntimeError(f'STOP unconfirmed: {failure}')


def main():
    OUT.mkdir(parents=True)
    (OUT/'frames').mkdir()
    print('OUTPUT', OUT, flush=True)
    print('Initial STOP:', stop(), flush=True)
    print(ROBOT.set_speed(1, 255), ROBOT.set_speed(2, 255), flush=True)
    collector = Thread(target=sensors, daemon=True)
    collector.start()
    index = 0
    try:
        while time.monotonic()-start < 180:
            direction = picture(index)
            index += 1
            duration = min(2., 180-(time.monotonic()-start))
            if duration <= 0: break
            began = time.monotonic()
            try:
                acknowledgement = ROBOT.start(direction)
                time.sleep(duration)
            finally:
                stopped = stop()
            with guard:
                moves.append({'elapsed_s': round(time.monotonic()-start, 3), 'direction': direction,
                              'requested_s': duration, 'elapsed_before_stop_s': round(time.monotonic()-began, 3),
                              'direction_ack': acknowledgement, 'stop_ack': stopped})
            save()
            print('MOVE', len(moves), direction, stopped, flush=True)
    finally:
        done.set()
        collector.join(timeout=4)
        print('Final STOP:', stop(), flush=True)
        save()
    print('DONE', json.dumps({'output': str(OUT), 'elapsed_s': round(time.monotonic()-start, 2),
                              'ldr_count': len(samples), 'frame_count': len(frames),
                              'move_count': len(moves)}), flush=True)


if __name__ == '__main__': main()
