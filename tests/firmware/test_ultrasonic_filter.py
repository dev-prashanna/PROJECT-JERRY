"""Exercise the actual C++ filter: outliers, real changes and invalid resets."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

class MedianTests(unittest.TestCase):
    def test_median_filter_behaviour(self):
        compiler = shutil.which('g++')
        if not compiler:
            self.skipTest('g++ unavailable')
        header = Path(__file__).resolve().parents[2] / 'esp32-hcsr04/src/MedianFilter.h'
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'probe.cpp'
            source.write_text(r'''
#include <cassert>
#include <limits>
#include "MedianFilter.h"
int main() {
  MedianFilter3 first, second;
  float output = -999;
  assert(!first.update(240, output));
  assert(!first.update(240, output));
  assert(first.update(193, output) && output == 240); // Isolated short echo.
  assert(first.update(240, output) && output == 240);
  assert(first.update(350, output) && output == 240); // Isolated long echo.
  assert(first.update(30, output) && output == 240);
  assert(first.update(30, output) && output == 30); // Real step follows two samples.
  assert(!second.update(10, output)); // Histories are independent.
  assert(!second.update(11, output));
  assert(second.update(12, output) && output == 11);
  assert(!first.update(-1, output)); // Never report a stale median on timeout.
  assert(!first.update(50, output));
  assert(!first.update(51, output));
  assert(first.update(52, output) && output == 51);
  assert(!first.update(std::numeric_limits<float>::quiet_NaN(), output));
  assert(!first.update(0, output));
  assert(!first.update(20, output));
  assert(!first.update(20, output));
  assert(first.update(20, output) && output == 20);
  assert(second.update(13, output) && output == 12); // First sensor reset doesn't affect second.
}
''')
            binary = Path(folder) / 'probe'
            subprocess.run([compiler, '-std=c++11', '-Wall', '-Wextra', '-Werror',
                '-I', str(header.parent), str(source), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

if __name__ == '__main__': unittest.main()
