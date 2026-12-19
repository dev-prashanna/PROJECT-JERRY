import argparse
import json
from .controller import RobotController, RobotError
from .sensors import SensorClient, SensorError


def main():
    parser = argparse.ArgumentParser(description='USB and Wi-Fi control of Jerry with on-board ultrasonic stops')
    parser.add_argument('--port', help='ESP32 USB port; auto-detect CP2102 by default')
    parser.add_argument('--url', help='ESP32 HTTP dashboard URL; defaults to robot_url.txt')
    parser.add_argument('--wireless', action='store_true', help='Use Wi-Fi for motor commands')
    actions = parser.add_subparsers(dest='command', required=True)
    actions.add_parser('status')
    actions.add_parser('stop')
    sensors = actions.add_parser('sensors', help='Read remote sensor JSON over Wi-Fi')
    sensors.add_argument('--watch', action='store_true')
    sensors.add_argument('--http', action='store_true', help='Use HTTP polling (default)')
    actions.add_parser('calibrate', help='Use the stationary MPU6050 pose as a new angular origin')
    dashboard = actions.add_parser('dashboard', help='Host the live sensor dashboard on this PC')
    dashboard.add_argument('--host', default='0.0.0.0')
    dashboard.add_argument('--listen-port', type=int, default=8766)
    dashboard.add_argument('--usb', action='store_true', help='Collect sensors through USB instead of ESP32 Wi-Fi; owns the serial port and keeps motors disarmed')
    dashboard.add_argument('--http', action='store_true', help='Collect through HTTP (default)')
    dht = actions.add_parser('configure-dht')
    dht.add_argument('model', type=int, choices=[11,22])
    move = actions.add_parser('move', help='Explicitly arm, drive for a finite duration, then stop')
    move.add_argument('direction', choices=['forward', 'backward', 'left', 'right'])
    move.add_argument('--speed', type=int, default=100)
    move.add_argument('--speed-b', type=int, help='Separate PWM for channel B; defaults to --speed')
    move.add_argument('--seconds', type=float, default=.5)
    args = parser.parse_args()
    try:
        if args.command == 'dashboard':
            from .dashboard import serve
            serve(args.url,args.host,args.listen_port,args.usb,args.port)
            return
        if args.command in ('sensors','calibrate','configure-dht'):
            client = SensorClient(args.url)
            if args.command == 'calibrate':
                print(json.dumps(client.calibrate(), indent=2))
            elif args.command == 'configure-dht':
                print(json.dumps(client.configure_dht(args.model), indent=2))
            elif args.watch:
                for state in client.stream(): print(json.dumps(state), flush=True)
            else:
                print(json.dumps(client.read(), indent=2))
            return
        if args.wireless:
            from .wireless import WirelessRobotController
            controller=WirelessRobotController(args.url)
        else:controller=RobotController(args.port)
        with controller as robot:
            if args.command == 'status':
                state = robot.status()
            elif args.command == 'stop':
                state = robot.stop()
            else:
                robot.arm()
                robot.move(args.direction, speed=args.speed, speed_b=args.speed_b, duration=args.seconds)
                state = robot.status()
            print(json.dumps(state, indent=2))
    except KeyboardInterrupt:
        pass
    except (RobotError, SensorError, OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')

if __name__ == '__main__': main()
