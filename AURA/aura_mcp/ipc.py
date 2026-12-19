"""Private local Unix socket transport for the AURA dashboard process."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import socketserver
import threading
from typing import Any

from .service import AuraService, BridgeError

MAX_REQUEST = 4 * 1024 * 1024


def socket_path() -> Path:
    override = os.environ.get('AURA_MCP_SOCKET')
    if override:
        return Path(override).expanduser()
    return Path.home() / '.cache' / 'aura' / 'mcp.sock'


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(320)
        try:
            raw = self.rfile.readline(MAX_REQUEST + 1)
            if len(raw) > MAX_REQUEST:
                raise BridgeError('request_too_large', 'Request exceeds 4 MiB')
            request = json.loads(raw)
            if not isinstance(request, dict) or not isinstance(request.get('params', {}), dict):
                raise BridgeError('invalid_request', 'Expected a JSON object with params')
            result = self.server.service.dispatch(request.get('method', ''), request.get('params', {}))
            reply = {'ok': True, 'result': result}
        except BridgeError as exc:
            reply = {'ok': False, 'error': {'code': exc.code, 'message': str(exc)}}
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            reply = {'ok': False, 'error': {'code': 'invalid_request', 'message': str(exc)}}
        except Exception as exc:
            reply = {'ok': False, 'error': {'code': 'internal_error', 'message': str(exc)}}
        self.wfile.write((json.dumps(reply, default=str) + '\n').encode())


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = False


class AuraSocketServer:
    def __init__(self, service: AuraService, path: Path | None = None):
        self.path = path or socket_path()
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.path.parent, 0o700)
        if self.path.exists():
            # Never remove a live instance's socket.
            try:
                with socket.socket(socket.AF_UNIX) as probe:
                    probe.settimeout(.2)
                    probe.connect(str(self.path))
                raise RuntimeError(f'AURA bridge already running at {self.path}')
            except (ConnectionRefusedError, FileNotFoundError):
                self.path.unlink(missing_ok=True)
        self.server = _Server(str(self.path), _Handler)
        self.server.service = service
        os.chmod(self.path, 0o600)
        self.thread = threading.Thread(target=self.server.serve_forever, name='aura-mcp-socket', daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.path.unlink(missing_ok=True)


def call(method: str, **params: Any) -> dict:
    path = socket_path()
    try:
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(320)
            connection.connect(str(path))
            connection.sendall((json.dumps({'method': method, 'params': params}) + '\n').encode())
            with connection.makefile('rb') as reader:
                raw = reader.readline(MAX_REQUEST + 1)
        if not raw:
            raise BridgeError('bridge_closed', 'AURA bridge closed the connection')
        reply = json.loads(raw)
        if not reply.get('ok'):
            err = reply.get('error') or {}
            raise BridgeError(err.get('code', 'unknown'), err.get('message', 'AURA operation failed'))
        return reply['result']
    except (FileNotFoundError, ConnectionRefusedError) as exc:
        raise BridgeError('aura_offline', 'AURA dashboard is not running or its bridge is unavailable') from exc
    except socket.timeout as exc:
        raise BridgeError('bridge_timeout', 'AURA bridge did not respond in time') from exc
