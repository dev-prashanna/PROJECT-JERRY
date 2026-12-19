"""Check median, invalid and stale distance handling independently of motion."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

class DistanceTelemetryTests(unittest.TestCase):
    def test_distances_cannot_change_ir_policy(self):
        compiler = shutil.which("g++")
        if not compiler:
            self.skipTest("g++ unavailable")
        source = r'''
#include <cassert>
#include <limits>
#include "SafetyPolicy.h"
#include "DistanceTelemetry.h"
int main(){
  FrontIrState ir;ir.observe(false,0);ir.observe(false,50);
  SonarState s;
  assert(!distanceFresh(s,0));
  for(float cm : {30.f,31.f,300.f,29.f,30.f})updateSonar(s,cm,1750,false,100);
  assert(s.displayCm==30 && s.count==5 && distanceFresh(s,600));
  assert(!distanceFresh(s,601));
  updateSonar(s,-1,0,false,200);
  assert(!s.hasValid && s.displayCm==-1 && s.count==0);
  assert(!obstacleFor(FORWARD,ir)); // Missing echoes do not block motion.
  updateSonar(s,3,175,false,300);
  assert(s.displayCm==3 && !obstacleFor(FORWARD,ir)); // Close sonar is telemetry only.
  for(float cm : {0.f,1.f,401.f,std::numeric_limits<float>::quiet_NaN()}){
    updateSonar(s,cm,100,false,400);assert(!distanceFresh(s,400));
  }
  updateSonar(s,30,1750,true,500);assert(!s.hasValid);
  updateSonar(s,30,1750,false,0xfffffff0u);
  assert(distanceFresh(s,0x20u));assert(!distanceFresh(s,0x200u));
  ir.observe(true,600);
  updateSonar(s,200,11662,false,600);
  assert(obstacleFor(FORWARD,ir)); // Far sonar cannot override IR.
  assert(!obstacleFor(BACKWARD,ir)&&!obstacleFor(TURN_LEFT,ir)&&!obstacleFor(TURN_RIGHT,ir));
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp=Path(folder)/"probe.cpp"
            exe=Path(folder)/"probe"
            cpp.write_text('#include <initializer_list>\n'+source)
            subprocess.run([compiler,"-std=c++17","-Wall","-Wextra","-Werror","-I",
                            str(ROOT/"esp32-robot-safety/src"),str(cpp),"-o",str(exe)],
                           check=True,capture_output=True,text=True)
            subprocess.run([str(exe)],check=True,capture_output=True,text=True)
