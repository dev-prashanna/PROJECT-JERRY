"""Serve the dashboard on the PC; one collector shares ESP32 telemetry with clients."""
from __future__ import annotations
import copy
import http.server
import json
from pathlib import Path
import threading
import time
from .sensors import SensorClient,SensorError

class Collector:
    def __init__(self,client,interval=.25):
        self.client=client;self.lock=threading.Lock();self.io=threading.Lock()
        self.interval=interval
        self.latest=None;self.received=0;self.duration=0;self.error='Waiting for ESP32';self.stop=threading.Event()
        self.thread=threading.Thread(target=self.collect,name='esp32-telemetry',daemon=True);self.thread.start()
    def collect(self):
        while not self.stop.is_set():
            started=time.monotonic()
            try:
                with self.io:data=self.client.read()
                with self.lock:self.latest=data;self.received=time.monotonic();self.duration=self.received-started;self.error=None
            except SensorError as error:
                with self.lock:self.error=str(error)
            self.stop.wait(self.interval)
    def snapshot(self):
        with self.lock:
            data=copy.deepcopy(self.latest);age=time.monotonic()-self.received;duration=self.duration;error=self.error
        if data is None or age>2:raise SensorError(error or 'ESP32 data is stale')
        extra=int((age+duration)*1000)
        data['gateway']={'received_age_ms':int(age*1000),'request_duration_ms':int(duration*1000),'error':error}
        for key,limit,values in (
            ('ldr',1500,('raw_adc','voltage_v','adc_percent')),
            ('dht',6000,('temperature_c','humidity_pct')),
            ('mpu6050',500,('temperature_c',))):
            sensor=data['sensors'][key]
            if sensor.get('age_ms') is not None:sensor['age_ms']+=extra
            if not sensor.get('valid') or sensor.get('age_ms',limit+1)>limit:
                if sensor.get('valid'):sensor['error']='telemetry_delayed'
                sensor['valid']=False
                for value in values:sensor[value]=None
                if key=='mpu6050':
                    for vector in ('acceleration_m_s2','gyro_rad_s','linear_acceleration_origin_m_s2'):
                        sensor[vector]={axis:None for axis in ('x','y','z')}
                    sensor['relative_rotation_deg']={axis:None for axis in ('roll','pitch','yaw')}
        for sensor in data['sensors']['ultrasonic'].values():
            if sensor.get('age_ms') is not None:sensor['age_ms']+=extra
            if not sensor.get('valid') or sensor.get('age_ms',251)>250:
                sensor['valid']=False;sensor['raw_cm']=None;sensor['filtered_cm']=None
        if extra>250:data['motor']['valid']=False
        return data


def serve(url=None,host='0.0.0.0',port=8766,usb=False,serial_port=None,udp=False):
    if udp:raise ValueError('UDP streaming is disabled; use the default HTTP collector')
    from .wireless import WirelessRobotController
    wireless=WirelessRobotController(url)
    robot=None
    if usb:
        from .controller import RobotController,RobotError
        robot=RobotController(serial_port)
        class UsbSensors:
            def call(self,method,*args,**kwargs):
                try:return method(*args,**kwargs)
                except RobotError as error:raise SensorError(str(error)) from error
            def read(self):return self.call(robot.read_sensors)
            def calibrate(self,**kwargs):return self.call(robot.calibrate_sensors)
            def configure_dht(self,model):return self.call(robot.configure_dht,model)
        source=UsbSensors()
    else:source=SensorClient(url,timeout=3)
    collector=Collector(source,interval=.05 if usb else .25)
    dashboard=Path(__file__).resolve().parents[1]/'esp32-robot-controller/dashboard'
    page=(dashboard/'index.html').read_text().replace('<!--DRIVE_SCRIPT-->',
        '<script>\n'+(dashboard/'drive.js').read_text()+'\n</script>').replace(
        'name="jerry-control-path" content="direct"','name="jerry-control-path" content="gateway"').encode()
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self,*_):pass
        def respond(self,data,status=200,kind='application/json'):
            body=data if isinstance(data,bytes) else json.dumps(data).encode()
            self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers()
            try:self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError):pass
        def do_GET(self):
            if self.path=='/':self.respond(page,kind='text/html; charset=utf-8')
            elif self.path=='/api/status':
                try:self.respond(wireless.status())
                except SensorError as error:self.respond({'error':str(error)},503)
            elif self.path=='/api/sensors':
                try:self.respond(collector.snapshot())
                except SensorError as error:self.respond({'error':str(error)},503)
            else:self.respond({'error':'Not found'},404)
        def do_POST(self):
            if self.path=='/api/control':
                if usb:self.respond({'error':'Stop the USB collector before wireless driving'},409);return
                if self.headers.get('X-Jerry-Control')!='1':self.respond({'error':'Missing control header'},403);return
                try:
                    length=int(self.headers.get('Content-Length',0))
                    if not 0<length<=63:raise ValueError('Invalid command length')
                    text=self.rfile.read(length).decode('ascii')
                    self.respond(wireless.command(text))
                except (SensorError,ValueError) as error:self.respond({'error':str(error)},409)
                return
            if self.path not in ('/api/calibrate','/api/config'):self.respond({'error':'Not found'},404);return
            try:
                length=int(self.headers.get('Content-Length',0))
                if length<0 or length>128:raise ValueError('Invalid request body')
                body=self.rfile.read(length)
                with collector.io:
                    if self.path=='/api/calibrate':result=collector.client.calibrate(wait=False)
                    else:result=collector.client.configure_dht(json.loads(body)['dht_type'])
                self.respond(result,202 if self.path=='/api/calibrate' else 200)
            except (SensorError,ValueError,KeyError) as error:self.respond({'error':str(error)},409)
    server=http.server.ThreadingHTTPServer((host,port),Handler)
    print(f'PC sensor dashboard: http://127.0.0.1:{port}/',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        collector.stop.set();server.server_close();collector.thread.join(4)
        if robot is not None:robot.close()
        else:
            try:wireless.close()
            except SensorError:pass
