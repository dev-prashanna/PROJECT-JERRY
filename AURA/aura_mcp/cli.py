"""aura-ctl: scriptable local control of the running AURA dashboard."""
from __future__ import annotations

import argparse
import json
import sys

from .ipc import call
from .service import BridgeError


def parser():
    p = argparse.ArgumentParser(prog='aura-ctl')
    p.add_argument('--format', choices=['json', 'text'], default='json')
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('status', 'camera', 'depth', 'sensors', 'interactions', 'prompt', 'state'):
        s = sub.add_parser(name)
        if name in ('camera', 'depth'):
            s.add_argument('--no-image', action='store_true')
        if name == 'interactions':
            s.add_argument('--limit', type=int, default=10)
        if name == 'prompt':
            s.add_argument('prompt')
            s.add_argument('--speak-response', action='store_true')
            s.add_argument('--timeout-s', type=float, default=120)
        if name == 'state':
            s.add_argument('action', choices=['pause_listening', 'resume_listening', 'set_duplex', 'set_persona', 'stop_speech', 'cancel_active'])
            s.add_argument('--value', default='')
    mem = sub.add_parser('memory')
    actions = mem.add_subparsers(dest='memory_command', required=True)
    s = actions.add_parser('list')
    s.add_argument('--limit', type=int, default=50)
    s.add_argument('--no-working', action='store_true')
    s = actions.add_parser('search')
    s.add_argument('query')
    s.add_argument('--mode', choices=['keyword', 'semantic', 'recency'], default='keyword')
    s.add_argument('--limit', type=int, default=20)
    s = actions.add_parser('add')
    s.add_argument('--subject', required=True)
    s.add_argument('--predicate', required=True)
    s.add_argument('--value', required=True)
    s.add_argument('--metadata', default='{}', help='JSON object')
    s.add_argument('--tag', action='append', default=[])
    s.add_argument('--kind', choices=['fact', 'episode', 'directive'], default='fact')
    s = actions.add_parser('update')
    s.add_argument('--memory-id', required=True)
    s.add_argument('--value', required=True)
    s.add_argument('--metadata', help='JSON object')
    s.add_argument('--tag', action='append')
    s = actions.add_parser('delete')
    s.add_argument('--memory-id', required=True)
    actions.add_parser('clear')
    s = actions.add_parser('pin-context')
    s.add_argument('text')
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        commands = {'status': 'get_status', 'camera': 'get_camera_frame', 'depth': 'get_depth_map',
                    'sensors': 'get_sensor_readings', 'interactions': 'get_recent_interactions',
                    'prompt': 'send_prompt', 'state': 'set_system_state'}
        if args.command == 'memory':
            method = 'memory_' + args.memory_command.replace('-', '_')
            params = {}
            if args.memory_command == 'list':
                params = {'limit': args.limit, 'include_working': not args.no_working}
            elif args.memory_command == 'search':
                params = {'query': args.query, 'mode': args.mode, 'limit': args.limit}
            elif args.memory_command == 'add':
                params = {'subject': args.subject, 'predicate': args.predicate, 'value': args.value,
                          'metadata': json.loads(args.metadata), 'tags': args.tag, 'kind': args.kind}
            elif args.memory_command == 'update':
                params = {'memory_id': args.memory_id, 'value': args.value,
                          'metadata': json.loads(args.metadata) if args.metadata else None, 'tags': args.tag}
            elif args.memory_command == 'delete':
                params = {'memory_id': args.memory_id}
            elif args.memory_command == 'pin-context':
                params = {'text': args.text}
        else:
            method = commands[args.command]
            params = {}
            if args.command in ('camera', 'depth'):
                params = {'save_image': not args.no_image}
            elif args.command == 'interactions':
                params = {'limit': args.limit}
            elif args.command == 'prompt':
                params = {'prompt': args.prompt, 'speak_response': args.speak_response, 'timeout_s': args.timeout_s}
            elif args.command == 'state':
                params = {'action': args.action, 'value': args.value}
        result = call(method, **params)
        print(json.dumps({'ok': True, 'result': result}, indent=2 if args.format == 'text' else None))
        return 0
    except (BridgeError, ValueError) as exc:
        code = exc.code if isinstance(exc, BridgeError) else 'invalid_argument'
        print(json.dumps({'ok': False, 'error': {'code': code, 'message': str(exc)}}), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
