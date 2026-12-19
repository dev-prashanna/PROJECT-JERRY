"""Physical JERRY dashboard: live MJPEG depth and the real ESP32 stdio MCP."""
from __future__ import annotations
import argparse
import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import threading
import time

from realtime_depth_app.src.robot_avoidance import AvoidancePolicy, Decision

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Packet:
    id: int
    bgr: object
    received: float


class Esp32Session:
    """One persistent MCP session; STOP can run alongside a pending move."""
    async def __aenter__(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        self.stack = AsyncExitStack()
        try:
            reader, writer = await self.stack.enter_async_context(stdio_client(
                StdioServerParameters(command='/bin/bash', args=[str(ROOT/'run_esp32_mcp.sh')],
                                      env={**os.environ, 'ESP32_MCP_TELEMETRY': '0'})))
            self.client = await self.stack.enter_async_context(ClientSession(reader, writer))
            await self.client.initialize()
            return self
        except BaseException:
            await self.stack.aclose()
            raise

    async def __aexit__(self, *exc):
        await self.stack.aclose()

    async def call(self, name, arguments=None):
        result = await self.client.call_tool(name, arguments or {})
        if result.isError:
            raise RuntimeError('\n'.join(item.text for item in result.content if item.type == 'text') or f'MCP {name} failed')
        return result.structuredContent or json.loads(result.content[0].text)


class PhysicalNode:
    physical = True
    sensor_telemetry = False
    detector = None
    world_control_status = 'ESP32 via MCP'

    def __init__(self, frames, results, worker, args, camera):
        self.frames, self.results, self.worker = frames, results, worker
        self.args, self.camera = args, camera
        self.lock = threading.RLock()
        self.active = self.start_requested = self.arming = False
        self.clock_received = 0.
        self.session_ready = False
        self.command_busy = self.stopping = self.stop_unconfirmed = False
        self.manual_request = None
        self.command_result = None
        self.pwm_ready = False
        self.decision = Decision(0., 0., 'STOP', 'Manual: click a direction for one pulse. Automatic: press Start automatic.')
        self.policy = AvoidancePolicy(require_rear=False)
        self.halt = threading.Event()
        self.stop_event = threading.Event()
        self.generation = 0
        self.started = 0.
        self.loop = None
        self.session = None
        self.pending_move = None
        self.thread = threading.Thread(target=self.run, daemon=True, name='physical-esp32-mcp')
        self.capture = threading.Thread(target=self.capture_frames, daemon=True, name='physical-camera')

    def start(self):
        self.thread.start()
        self.capture.start()

    def capture_frames(self):
        last = None
        while not self.halt.is_set():
            try:
                frame = self.camera.read(timeout=.3, max_age=.5, after_id=last)
                last = frame.frame_id
                self.frames.put(Packet(frame.frame_id, frame.bgr, frame.received_at))
            except (TimeoutError, RuntimeError):
                self.halt.wait(.05)

    def snapshot(self):
        with self.lock:
            return self.frames.get(), self.results.get(), {}, self.decision, self.active

    def set_mode(self, mode):
        pass

    def arm(self, enabled, why='Start requested'):
        with self.lock:
            if enabled and (self.active or self.command_busy or self.stopping or self.stop_unconfirmed):
                return
            self.generation += 1
            self.active = self.start_requested = bool(enabled)
            self.manual_request = None
            if not enabled and self.pending_move is None:
                self.command_busy = False
            self.started = time.monotonic()
            self.policy.reset()
            self.decision = Decision(0., 0., 'STARTING' if enabled else 'STOP', why)
        if not enabled:
            self.stop_event.set()
            self.stopping = True
            if self.loop and self.session:
                asyncio.run_coroutine_threadsafe(self.emergency_stop(), self.loop)
        else:
            self.stop_event.clear()

    def manual_move(self, direction):
        if direction not in ('forward', 'backward', 'left', 'right'):
            raise ValueError('Invalid manual direction')
        with self.lock:
            if self.active or self.command_busy or self.stopping or self.stop_unconfirmed or not self.session_ready:
                return False
            self.generation += 1
            self.manual_request = (direction, self.generation)
            self.command_busy = True
            self.stop_event.clear()
            self.decision = Decision(0., 0., 'MANUAL', f'{direction.title()} requested: one 150 ms pulse')
        return True

    async def emergency_stop(self):
        if self.pending_move and not self.pending_move.done():
            self.pending_move.cancel()
        try:
            await self.session.call('stop')
            with self.lock:
                self.stop_unconfirmed = False
                if self.decision.state == 'STOP_UNCONFIRMED':
                    self.decision = Decision(0., 0., 'STOP', 'STOP acknowledged by ESP32')
        except Exception as exc:
            with self.lock:
                self.stop_unconfirmed = True
                self.decision = Decision(0., 0., 'STOP_UNCONFIRMED', str(exc))
        finally:
            self.stopping = False

    async def pulse(self, session, direction, generation, budget):
        with self.lock:
            if self.generation != generation or self.stop_event.is_set() or self.halt.is_set():
                return False
            self.command_busy = True
            self.pending_move = asyncio.create_task(session.call('move', {
                'direction': direction, 'duration_s': .15,
                'pwm_a': self.args.pwm, 'pwm_b': self.args.pwm,
                'max_preparation_s': max(.01, budget)}))
        try:
            result = await self.pending_move
            with self.lock:
                self.command_result = result
            return True
        except asyncio.CancelledError:
            if self.halt.is_set() or self.stop_event.is_set():
                return False
            raise
        finally:
            self.pending_move = None
            self.command_busy = False

    def run(self):
        asyncio.run(self.control())

    async def control(self):
        self.loop = asyncio.get_running_loop()
        try:
            async with Esp32Session() as session:
                self.session = session
                self.session_ready = True
                while not self.halt.is_set():
                    try:
                        with self.lock:
                            manual = self.manual_request
                            self.manual_request = None
                            generation = self.generation
                            active = self.active
                        if (manual or active) and not self.pwm_ready:
                            self.command_busy = True
                            await session.call('set_pwm', {'pwm_a': self.args.pwm, 'pwm_b': self.args.pwm})
                            with self.lock:
                                self.pwm_ready = True
                                self.command_busy = bool(manual)
                                if generation != self.generation or self.stop_event.is_set():
                                    self.command_busy = False
                                    continue
                        # PWM setup may take time: use the latest perception afterwards.
                        frame, prediction, ranges, _, active = self.snapshot()
                        if manual:
                            direction, generation = manual
                            age = time.monotonic()-frame.received if frame else math.inf
                            if age > .65:
                                raise RuntimeError('Camera stream stale or missing; manual pulse refused')
                            completed = await self.pulse(session, direction, generation, .65-age)
                            with self.lock:
                                if completed and self.generation == generation:
                                    self.decision = Decision(0., 0., 'STOP', 'Manual pulse finished; STOP acknowledged')
                        if active:
                            now = time.monotonic()
                            if now-self.started > 120:
                                raise RuntimeError('120 second mission finished; press Start for another mission')
                            decision = self.policy.decide(
                                prediction.view if prediction else None, ranges, now,
                                now-prediction.packet.received if prediction else math.inf,
                                now-frame.received if frame else math.inf, 0.)
                            with self.lock:
                                self.decision = decision
                                generation = self.generation
                            if decision.state == 'STOP':
                                raise RuntimeError(decision.reason)
                            # One fresh prediction admits at most one short motor pulse.
                            direction = ('left' if decision.angular > 0 else 'right') if decision.linear == 0 else 'forward'
                            if await self.pulse(session, direction, generation, .45-(time.monotonic()-prediction.packet.received)):
                                # New camera/depth sample required for the next pulse.
                                identity = prediction.packet.id
                                until = time.monotonic()+1.
                                while not self.halt.is_set() and not self.stop_event.is_set():
                                    newest = self.results.get()
                                    if newest and newest.packet.id != identity:
                                        break
                                    if time.monotonic() > until:
                                        raise RuntimeError('No new depth prediction; stopped')
                                    await asyncio.sleep(.03)
                    except Exception as exc:
                        with self.lock:
                            was_active = self.active or manual is not None
                            self.active = self.start_requested = False
                            self.command_busy = False
                            self.decision = Decision(0., 0., 'STOP', str(exc))
                        if was_active:
                            await self.emergency_stop()
                    await asyncio.sleep(.1)
                await self.emergency_stop()
        except Exception as exc:
            with self.lock:
                self.active = self.start_requested = False
                self.decision = Decision(0., 0., 'DISCONNECTED', str(exc))
        finally:
            self.session = None
            self.session_ready = False

    def save(self):
        self.args.output.mkdir(parents=True, exist_ok=True)
        frame, prediction, _, _, _ = self.snapshot()
        with self.lock:
            report = {'camera_frame': frame.id if frame else None,
                      'depth_frame': prediction.packet.id if prediction else None,
                      'depth_usable': bool(prediction and prediction.view.usable),
                      'inference_ms': prediction.inference_ms if prediction else None,
                      'depth_status': self.worker.status,
                      'sensor_telemetry': False, 'last_command': self.command_result,
                      'decision': vars(self.decision),
                      'active': self.active, 'physical_movement_verified': False}
        (self.args.output/'physical_status.json').write_text(json.dumps(report, indent=2))

    def close(self):
        self.arm(False, 'Dashboard closed')
        self.halt.set()
        self.thread.join(timeout=12)
        self.camera.close()
        self.capture.join(timeout=3)
        self.worker.stop()
        self.worker.join(timeout=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera-url', help='Robot-mounted phone or MJPEG stream URL')
    parser.add_argument('--camera-url-file', type=Path, default=ROOT/'url.txt')
    parser.add_argument('--robot-url', default=None)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--pwm', type=int, default=200)
    parser.add_argument('--duration', type=float, default=0., help='Dashboard lifetime; never auto-starts motion')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/jerry_physical')
    args = parser.parse_args()
    if not 1 <= args.pwm <= 255:
        parser.error('--pwm must be between 1 and 255')
    if args.robot_url:
        os.environ['ESP32_ROBOT_URL'] = args.robot_url
    import fcntl
    instance = open(f'/tmp/jerry-physical-{os.getuid()}.lock', 'a+')
    try:
        fcntl.flock(instance, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('A physical JERRY dashboard is already running')
    from phone_camera.reader import PhoneCamera, stream_url
    # Validate before launching any subprocess; never print a private stream token.
    try:
        stream_url(args.camera_url or args.camera_url_file.read_text())
    except (OSError, ValueError):
        parser.error('Supply --camera-url or a --camera-url-file containing the robot camera MJPEG URL')
    from realtime_depth_app.src.config import load_config, validate_config
    from realtime_depth_app.src.camera import LatestSlot
    from realtime_depth_app.src.robot_depth_worker import DepthWorker
    import torch
    config = load_config(ROOT/'realtime_depth_app/config.yaml')
    config.model.input_size = 392
    config.model.device = args.device
    config.model.precision = 'autocast_fp16' if args.device != 'cpu' and torch.cuda.is_available() else 'fp32'
    config.model.warmup_iters = 1
    config.depth.smoothing.enabled = False
    validate_config(config)
    camera = PhoneCamera(args.camera_url, url_file=args.camera_url_file)
    frames, results = LatestSlot(), LatestSlot()
    worker = DepthWorker(frames, results, config)
    node = PhysicalNode(frames, results, worker, args, camera)
    worker.start()
    node.start()
    try:
        from realtime_depth_app.robot_window import run_window
        run_window(node, worker, args, node.save)
    finally:
        node.close()


if __name__ == '__main__':
    main()
