"""Numerical checks of actual gyro calibration and relative attitude code."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
PROBE=r'''
#include <cassert>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include "RelativeImu.h"
void near(float a,float b,float tolerance=.02f){assert(std::fabs(a-b)<tolerance);}
void calibrate(RelativeImu& imu,Vector3 gravity,Vector3 bias){
 imu.beginCalibration();for(unsigned int i=0;i<150;i++)imu.update(gravity,bias,.02f,true);
 assert(imu.calibrated&&!imu.calibrating);near(imu.relativeDegrees.x,0);near(imu.relativeDegrees.y,0);near(imu.relativeDegrees.z,0);
}
int main(){
 Vector3 gravity(0,0,9.80665f),bias(.01f,-.02f,.005f);
 RelativeImu imu;calibrate(imu,gravity,bias);assert(imu.originId==1);
 near(imu.gyroBias.x,bias.x);near(imu.gyroBias.y,bias.y);near(imu.gyroBias.z,bias.z);
 for(int i=0;i<100;i++)imu.update(gravity,bias,.02f,true);
 near(imu.relativeDegrees.z,0);near(imu.linearOrigin.norm(),0);
 for(int i=0;i<50;i++)imu.update(gravity,bias+Vector3(0,0,1.5707963268f),.02f,false);
 near(imu.relativeDegrees.z,90,.15f);near(imu.relativeDegrees.x,0);near(imu.relativeDegrees.y,0);
 calibrate(imu,gravity,bias);assert(imu.originId==2); // Explicit recenter resets yaw to zero.
 Vector3 tilted(0,9.80665f*.5f,9.80665f*.8660254f);
 calibrate(imu,tilted,bias);
 for(int i=0;i<100;i++)imu.update(tilted,bias,.02f,true);
 near(imu.relativeDegrees.x,0);near(imu.linearOrigin.norm(),0,.05f); // Arbitrary resting pose is origin.
 imu.update(tilted,bias,1.0f,true);assert(!imu.calibrated); // Unseen movement cannot be integrated across a gap.
 RelativeImu moving;moving.beginCalibration();
 for(int i=0;i<150;i++)moving.update(gravity,Vector3((i%2?1:-1)*.1f,0,0),.02f,true);
 assert(!moving.calibrated&&!moving.calibrating);assert(std::strcmp(moving.calibrationState,"motion_detected_try_again")==0);
 RelativeImu motor;motor.beginCalibration();motor.update(gravity,bias,.02f,false);assert(!motor.calibrating&&!motor.calibrated);
 // A pause during startup calibration must not contribute to an accepted origin.
 for(float gap : {0.0f, -.01f, .201f, NAN}){
  RelativeImu interrupted;interrupted.beginCalibration();
  for(int i=0;i<149;i++)interrupted.update(gravity,bias,.02f,true);
  interrupted.update(gravity,bias,gap,true);
  assert(!interrupted.calibrated&&!interrupted.calibrating&&interrupted.originId==0);
 }
 RelativeImu rate;calibrate(rate,gravity,bias);
 for(int i=0;i<50;i++){
  float angle=(i+1)*.02f*.5235987756f;
  rate.update({0,9.80665f*std::sin(angle),9.80665f*std::cos(angle)},bias+Vector3(.5235987756f,0,0),.02f,false);
 }
 near(rate.relativeDegrees.x,30,1);near(rate.relativeDegrees.y,0);near(rate.relativeDegrees.z,0);
}
'''
class ImuTests(unittest.TestCase):
 def test_relative_origin_bias_rotation_and_motion_rejection(self):
  compiler=shutil.which('g++')
  if not compiler:self.skipTest('g++ unavailable')
  with tempfile.TemporaryDirectory() as folder:
   path=Path(folder);(path/'probe.cpp').write_text(PROBE)
   subprocess.run([compiler,'-std=c++11','-Wall','-Wextra','-I',str(ROOT/'esp32-robot-controller/src'),str(path/'probe.cpp'),'-o',str(path/'probe')],check=True,capture_output=True,text=True)
   result=subprocess.run([str(path/'probe')],capture_output=True,text=True)
   self.assertEqual(result.returncode,0,result.stdout+result.stderr)
if __name__=='__main__':unittest.main()
