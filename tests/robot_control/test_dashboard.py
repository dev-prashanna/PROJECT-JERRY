import threading
import time
import unittest
from robot_control.dashboard import Collector
from robot_control import SensorError

class DashboardTests(unittest.TestCase):
 def collector(self,age=0,duration=.02):
  collector=Collector.__new__(Collector);collector.lock=threading.Lock()
  collector.received=time.monotonic()-age;collector.duration=duration;collector.error=None
  collector.latest={'schema_version':1,'sensors':{
   'ldr':{'valid':True,'age_ms':0,'raw_adc':500,'voltage_v':1.,'adc_percent':12.},
   'dht':{'valid':True,'age_ms':0,'temperature_c':20,'humidity_pct':50},
   'mpu6050':{'valid':True,'age_ms':0,'temperature_c':21},
   'ultrasonic':{'front':{'valid':True,'age_ms':0,'raw_cm':20,'filtered_cm':20}}
  },'motor':{'valid':True,'armed':False}}
  return collector
 def test_stale_network_snapshot_is_never_reported_current(self):
  collector=self.collector(age=1)
  result=collector.snapshot()
  self.assertFalse(result['sensors']['mpu6050']['valid'])
  self.assertIsNone(result['sensors']['mpu6050']['relative_rotation_deg']['yaw'])
  self.assertFalse(result['motor']['valid'])
  self.assertTrue(collector.latest['sensors']['mpu6050']['valid'])
 def test_disconnected_collector_refuses_old_data(self):
  with self.assertRaises(SensorError):self.collector(age=3).snapshot()
if __name__=='__main__':unittest.main()
