"""Test the ISR capture state machine with injected echo edges, without hardware."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class EchoCaptureTests(unittest.TestCase):
    def test_capture_windows_and_rollover(self):
        compiler = shutil.which("g++")
        if not compiler:
            self.skipTest("g++ unavailable")
        source = r'''
#include <cassert>
#include "EchoCapture.h"
int main(){
  EchoCapture e;
  e.begin(1000);
  e.edge(true,1002);e.edge(false,1008); // Trigger-time noise.
  assert(!e.rose && !e.done);
  e.edge(false,1050); // Orphan falling edge cannot create a distance.
  e.edge(true,1100);e.edge(false,2849); // About 30 cm.
  assert(e.done && e.duration==1749 && e.finished(2850));
  e.edge(true,3000);e.edge(false,3500); // Extra edges cannot replace result.
  assert(e.duration==1749);

  e.begin(0);e.edge(true,26000);e.edge(false,27000);
  assert(!e.done && e.finished(27000)); // Late pulse is rejected.
  e.begin(0);e.edge(true,24000);e.edge(false,25500);
  assert(!e.done && e.finished(25500)); // Pulse crossing deadline rejected.
  e.begin(0);e.edge(true,100);e.edge(true,200);e.edge(false,400);
  assert(e.malformed && !e.done && e.finished(400));

  e.begin(0xfffffff0u);e.edge(true,0x20u);e.edge(false,0x246u);
  assert(e.done && e.duration==550); // micros() rollover.
  e.begin(0);assert(!e.finished(24999));assert(e.finished(25000));
  e.begin(0);e.edge(true,100);e.edge(false,150);
  assert(e.done && e.duration==50); // Below-range echoes remain unsafe.
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp = Path(folder) / "probe.cpp"
            binary = Path(folder) / "probe"
            cpp.write_text(source)
            subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                            "-I", str(ROOT / "esp32-robot-safety/src"), str(cpp),
                            "-o", str(binary)], check=True, capture_output=True, text=True)
            subprocess.run([str(binary)], check=True, capture_output=True, text=True)
