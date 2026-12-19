"""Exercise the actual safety policy from the flashable firmware with inert sensors."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
HEADER = ROOT / "esp32-robot-safety/src/SafetyPolicy.h"
PRELUDE = '#include <cassert>\n#include "' + str(HEADER) + '"\n'


class SafetyObstaclePolicyTests(unittest.TestCase):
    def test_forward_backward_motor_polarity_is_reversed(self):
        compiler = shutil.which("g++")
        if not compiler:
            self.skipTest("g++ unavailable")
        probe = PRELUDE + r'''
int main(){
  assert(!motorAIn1High(FORWARD)&&!motorBIn3High(FORWARD));
  assert(motorAIn1High(BACKWARD)&&motorBIn3High(BACKWARD));
  assert(!motorAIn1High(TURN_LEFT)&&motorBIn3High(TURN_LEFT));
  assert(motorAIn1High(TURN_RIGHT)&&!motorBIn3High(TURN_RIGHT));
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp = Path(folder) / "probe.cpp"
            executable = Path(folder) / "probe"
            cpp.write_text(probe)
            subprocess.run([compiler, "-std=c++17", str(cpp), "-o", str(executable)],
                           check=True, capture_output=True, text=True)
            subprocess.run([str(executable)], check=True, capture_output=True, text=True)

    def test_motion_lease_expires_even_across_millis_rollover(self):
        compiler = shutil.which("g++")
        if not compiler:
            self.skipTest("g++ unavailable")
        probe = PRELUDE + r'''
MotionState currentMotion=STOPPED;
uint32_t motionLeaseStartMs=0,motionLeaseMs=0;
bool motionLeaseExpired(uint32_t now){return leaseExpired(currentMotion,motionLeaseStartMs,motionLeaseMs,now);}
int main(){
  currentMotion=FORWARD;motionLeaseStartMs=100;motionLeaseMs=900;
  assert(!motionLeaseExpired(999));assert(motionLeaseExpired(1000));
  motionLeaseStartMs=0xfffffff0u;motionLeaseMs=100;
  assert(!motionLeaseExpired(0x20u));assert(motionLeaseExpired(0x60u));
  currentMotion=STOPPED;assert(!motionLeaseExpired(0x80u));
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp = Path(folder) / "probe.cpp"
            executable = Path(folder) / "probe"
            cpp.write_text(probe)
            subprocess.run([compiler, "-std=c++17", str(cpp), "-o", str(executable)],
                           check=True, capture_output=True, text=True)
            subprocess.run([str(executable)], check=True, capture_output=True, text=True)

    def test_only_front_ir_can_block_forward(self):
        compiler = shutil.which("g++")
        if not compiler:
            self.skipTest("g++ unavailable")
        probe = PRELUDE + r'''
int main(){
  FrontIrState ir;
  assert(obstacleFor(FORWARD,ir));
  for(auto motion:{BACKWARD,TURN_LEFT,TURN_RIGHT,STOPPED})assert(!obstacleFor(motion,ir));
  ir.observe(false,100);ir.observe(false,150);
  assert(!obstacleFor(FORWARD,ir));
  ir.observe(true,151);assert(obstacleFor(FORWARD,ir));
  for(auto motion:{BACKWARD,TURN_LEFT,TURN_RIGHT,STOPPED})assert(!obstacleFor(motion,ir));
  ir.observe(false,152);ir.observe(true,190);ir.observe(false,200);
  ir.observe(false,249);assert(obstacleFor(FORWARD,ir));
  ir.observe(false,250);assert(!obstacleFor(FORWARD,ir));
  ir.observe(true,0xffffffe0u);ir.observe(false,0xfffffff0u);
  ir.observe(false,0x22u);assert(!obstacleFor(FORWARD,ir));
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp = Path(folder) / "probe.cpp"
            executable = Path(folder) / "probe"
            cpp.write_text('#include <initializer_list>\n' + probe)
            subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", str(cpp), "-o", str(executable)],
                           check=True, capture_output=True, text=True)
            subprocess.run([str(executable)], check=True, capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main()
