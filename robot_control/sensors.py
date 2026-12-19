"""Remote ESP32 telemetry and stationary MPU6050 origin calibration over HTTP."""
from __future__ import annotations
import json
import http.client
from pathlib import Path
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit, urlunsplit

DEFAULT_ROBOT_URL_FILE=Path(__file__).resolve().parents[1]/'robot_url.txt'

class SensorError(RuntimeError):
    pass

class SensorClient:
    def __init__(self,url: str|None=None,*,url_file=DEFAULT_ROBOT_URL_FILE,timeout:float=5):
        self.url=url
        self.url_file=Path(url_file)
        if timeout<=0:raise ValueError('timeout must be positive')
        self.timeout=timeout
        self._http=urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _base(self):
        value=self.url if self.url is not None else (self.url_file.read_text().strip() if self.url_file.exists() else 'http://jerry-esp32.local')
        parsed=urlsplit(value.strip())
        if parsed.scheme not in ('http','https') or not parsed.hostname:
            raise SensorError('Expected an ESP32 HTTP dashboard address')
        return urlunsplit((parsed.scheme,parsed.netloc,'','',''))

    def _request(self,path,body=None,method='GET'):
        data=None if body is None else json.dumps(body).encode()
        if method=='POST' and data is None:data=b''
        request=urllib.request.Request(self._base()+path,data=data,method=method,
            headers={'Accept':'application/json','Content-Type':'application/json'})
        try:
            with self._http.open(request,timeout=self.timeout) as response:
                raw=response.read(65537)
                if len(raw)>65536:raise SensorError('Telemetry response too large')
                result=json.loads(raw)
                if not isinstance(result,dict):raise SensorError('Expected a JSON object')
                return result
        except urllib.error.HTTPError as error:
            try:detail=json.loads(error.read(4096)).get('error',str(error))
            except (ValueError,AttributeError):detail=str(error)
            raise SensorError(str(detail)) from error
        except (OSError,ValueError,http.client.HTTPException) as error:
            raise SensorError(f'ESP32 telemetry unavailable: {error}') from error

    def read(self):
        """Return one JSON snapshot; invalid sensor values are None, never fabricated."""
        data=self._request('/api/sensors')
        if data.get('schema_version')!=1 or not isinstance(data.get('sensors'),dict):
            raise SensorError('Unsupported telemetry schema')
        for name in ('ldr','dht','mpu6050','ultrasonic'):
            if not isinstance(data['sensors'].get(name),dict):
                raise SensorError(f'Missing sensor group: {name}')
        return data

    def stream(self,interval=.2):
        if interval<=0:raise ValueError('interval must be positive')
        while True:
            start=time.monotonic()
            yield self.read()
            time.sleep(max(0,interval-(time.monotonic()-start)))

    def configure_dht(self,model:int):
        if model not in (11,22):raise ValueError('DHT model must be 11 or 22')
        return self._request('/api/config',{'dht_type':model},'POST')

    def calibrate(self,*,wait=True,timeout=15):
        """Keep the robot still. The ESP32 refuses calibration while armed/moving."""
        previous=self.read()['sensors']['mpu6050']['origin_id'] if wait else None
        result=self._request('/api/calibrate',method='POST')
        if not wait:return result
        end=time.monotonic()+timeout
        started=time.monotonic()
        while time.monotonic()<end:
            try:
                state=self.read()['sensors']['mpu6050']
            except SensorError:
                # Polling is read-only; do not replay the calibration POST.
                time.sleep(.2)
                continue
            if state['calibrated'] and state['origin_id']!=previous:return state
            if not state['valid']:raise SensorError('MPU6050 disconnected during calibration')
            if time.monotonic()-started>.3 and state['calibration_state'] in ('motion_detected_try_again','motors_must_be_disarmed','tracking_lost_recalibrate'):
                raise SensorError(state['calibration_state'].replace('_',' '))
            time.sleep(.2)
        raise SensorError('Calibration timed out; keep the robot still and motors disarmed')
