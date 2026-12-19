"""Run the deployed DHT reader against timed GPIO waveforms, never hardware."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
PROBE=r'''
#include "DhtReader.h"
#include <cassert>
#include <cstring>
#include <vector>
#include <utility>
struct Pins {
 uint32_t tick=0,start=0;bool released=false,locked=false,stuck=false;
 unsigned int startMs=0;std::vector<std::pair<uint32_t,bool>> waveform;
 void prepare(){}
 bool level(){
  if(!released)return !stuck;
  uint32_t t=tick-start;
  for(auto pulse:waveform){if(t<pulse.first)return pulse.second;t-=pulse.first;}
  return true;
 }
 uint32_t now(){return tick++;}
 void startLow(unsigned int ms){startMs=ms;}
 void beginCapture(){locked=true;}
 void release(){released=true;start=tick;}
 void endCapture(){locked=false;}
 void frame(std::vector<uint8_t> bytes){
  waveform={{30,true},{80,false},{80,true}};
  for(uint8_t byte:bytes)for(int bit=7;bit>=0;--bit){waveform.push_back({50,false});waveform.push_back({byte&(1<<bit)?70u:27u,true});}
  waveform.push_back({50,false});
 }
};
int main(){
 Pins dht11;dht11.frame({55,0,23,0,78});auto good=readDht(dht11,11);
 assert(good.valid&&good.temperature==23&&good.humidity==55&&!dht11.locked&&dht11.startMs==20);
 Pins dht22;dht22.frame({2,43,0,234,23});auto other=readDht(dht22,22);
 assert(other.valid&&std::fabs(other.temperature-23.4f)<.01f&&std::fabs(other.humidity-55.5f)<.01f);
 Pins bad;bad.frame({55,0,23,0,77});auto checksum=readDht(bad,11);
 assert(!checksum.valid&&strstr(checksum.error,"checksum_failed")&&!bad.locked);
 Pins absent;auto missing=readDht(absent,11);
 assert(!missing.valid&&strstr(missing.error,"no_response")&&absent.tick<130&&!absent.locked);
 Pins low;low.stuck=true;auto stuck=readDht(low,11);
 assert(!stuck.valid&&strstr(stuck.error,"stuck_low")&&!low.locked);
 Pins partial;partial.waveform={{30,true},{80,false},{80,true},{50,false}};
 auto interrupted=readDht(partial,11);
 assert(!interrupted.valid&&strstr(interrupted.error,"data_pulse_timeout")&&!partial.locked);
 Pins unknown;assert(!readDht(unknown,0).valid&&!unknown.released);
}
'''


class DhtTests(unittest.TestCase):
    def test_valid_frames_and_bounded_failure_modes(self):
        compiler=shutil.which('g++')
        if not compiler:self.skipTest('g++ unavailable')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            (path/'probe.cpp').write_text(PROBE)
            subprocess.run([compiler,'-std=c++11','-Wall','-Wextra','-I',
                            str(ROOT/'esp32-robot-controller/src'),
                            str(path/'probe.cpp'),'-o',str(path/'probe')],
                           check=True,capture_output=True,text=True)
            result=subprocess.run([str(path/'probe')],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
