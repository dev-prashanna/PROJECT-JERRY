"""USB/Wi-Fi motor control and HTTP sensor telemetry/configuration for ESP32."""
from .sensors import SensorClient, SensorError
from .udp_sensors import UdpSensorClient
from .wireless import WirelessRobotController

__all__ = ['RobotController', 'RobotError', 'SensorClient', 'SensorError', 'UdpSensorClient', 'WirelessRobotController']


def __getattr__(name):
    # Remote telemetry programs need only the Python standard library.
    if name in ('RobotController', 'RobotError'):
        from .controller import RobotController, RobotError
        return {'RobotController': RobotController, 'RobotError': RobotError}[name]
    raise AttributeError(name)
