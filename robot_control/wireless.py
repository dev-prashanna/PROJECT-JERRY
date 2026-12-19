"""Wireless motor commands with receiver-issued, single-use motion tokens."""
from __future__ import annotations
import json
import math
import threading
import time
import http.client
from urllib.parse import urlsplit
from .sensors import SensorClient, SensorError


class WirelessRobotController:
    ACTIONS={'forward':'F','backward':'B','left':'L','right':'R','F':'F','B':'B','L':'L','R':'R'}

    def __init__(self,url=None,*,timeout=.25,control_port=None):
        if not math.isfinite(timeout) or not 0<timeout<=.3:
            raise ValueError('timeout must be between 0 and 0.3 seconds')
        self._client=SensorClient(url,timeout=timeout)
        self._target=urlsplit(self._client._base())
        self._port=control_port if control_port is not None else (
            81 if self._target.scheme=='http' and self._target.port in (None,80) else self._target.port)
        if self._port is not None and (isinstance(self._port,bool) or not 1<=self._port<=65535):
            raise ValueError('control_port must be between 1 and 65535')
        self._token=0
        self._lock=threading.Lock()
        self._cancel=threading.Event()
        self._connection=None
        self._closed=False

    def _request(self,method,path,body=None,*,timeout=None):
        with self._lock:
            if self._closed:raise SensorError('Wireless controller is closed')
            try:
                if self._connection is None or self._connection.sock is None:
                    if self._connection is not None:self._connection.close()
                    connection=http.client.HTTPSConnection if self._target.scheme=='https' else http.client.HTTPConnection
                    # TCP setup is read-only. A slow handshake must not consume
                    # the command-response budget or relax the board watchdog.
                    self._connection=connection(self._target.hostname,self._port,timeout=3)
                    self._connection.connect()
                self._connection.timeout=timeout or self._client.timeout
                self._connection.sock.settimeout(self._connection.timeout)
                self._connection.request(method,path,body=body,
                    headers={'Content-Type':'text/plain','X-Jerry-Control':'1'})
                response=self._connection.getresponse()
                data=json.loads(response.read(4096))
                if response.status!=200:
                    detail=data.get('reason',data.get('error','rejected')) if isinstance(data,dict) else 'rejected'
                    self._token=0
                    raise SensorError(f'Wireless command rejected: {detail}')
                if not isinstance(data,dict):raise ValueError('Expected a JSON object')
                if method=='POST':
                    if not data.get('ok'):
                        self._token=0
                        raise SensorError('Wireless control rejected')
                    if body!=b'PING':self._token=data.get('token',0)
                return data
            except (OSError,ValueError,http.client.HTTPException) as error:
                self._token=0
                if self._connection is not None:self._connection.close();self._connection=None
                raise SensorError(f'Wireless command failed: {error}; command was not retried') from error

    def command(self,text):
        """Send once; never replay an uncertain movement or arming request."""
        return self._request('POST','/api/control',text.encode('ascii'),timeout=3 if text=='PING' else None)

    def status(self):
        """Compact motor/range diagnostics from the independent control server."""
        data=self._request('GET','/api/status',timeout=1)
        if data.get('schema_version')!=1 or not isinstance(data.get('motor'),dict):
            raise SensorError('Unsupported control status schema')
        return data

    def arm(self):
        self._cancel.clear()
        ready=self._request('POST','/api/control',b'PING',timeout=3)
        if self._cancel.is_set():raise SensorError('Arming cancelled')
        if ready.get('armed'):raise SensorError('Controller is already armed')
        if ready.get('arm_blocker','none')!='none':
            raise SensorError('Cannot arm: '+ready['arm_blocker'])
        result=self.command('ARM')
        if not result.get('armed') or not self._token:
            raise SensorError('Wireless controller did not arm')
        return result

    def stop(self):
        self._cancel.set()
        return self.command('STOP')

    def move(self,direction,*,speed=60,speed_b=None,duration=.5):
        if direction not in self.ACTIONS:raise ValueError('Invalid direction')
        secondary=speed if speed_b is None else speed_b
        if any(isinstance(value,bool) or not isinstance(value,int) or not 0<=value<=255 for value in (speed,secondary)) or (speed==0 and secondary==0):
            raise ValueError('PWM values must be integers from 0 to 255 with at least one nonzero')
        if isinstance(duration,bool) or not math.isfinite(duration) or duration<=0:
            raise ValueError('duration must be finite and positive')
        if not self._token:raise SensorError('Explicit ARM required before movement')
        self._cancel.clear();end=time.monotonic()+duration;result=None
        try:
            while not self._cancel.is_set() and time.monotonic()<end:
                started=time.monotonic()
                command=f'MOVE {self._token} {self.ACTIONS[direction]} {speed}'
                if speed_b is not None:command+=f' {secondary}'
                result=self.command(command)
                if not result.get('armed') or result.get('action')!=self.ACTIONS[direction]:
                    raise SensorError('Wireless movement stopped by board')
                if speed_b is not None and (result.get('pwm_a'),result.get('pwm_b'))!=(speed,secondary):
                    raise SensorError('PWM acknowledgement mismatch')
                self._cancel.wait(max(0,min(.1-(time.monotonic()-started),end-time.monotonic())))
        finally:
            self.stop()
        return result

    def close(self):
        if self._closed:return
        try:self.stop()
        finally:
            with self._lock:
                if self._connection is not None:self._connection.close();self._connection=None
                self._closed=True

    def __enter__(self):return self
    def __exit__(self,kind,*_):
        try:self.close()
        except SensorError:
            if kind is None:raise
