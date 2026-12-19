"""Compile the actual reference firmware sonar functions against inert GPIO."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class OriginalObstacleTests(unittest.TestCase):
    def test_directional_interlocks_and_board_motion_lease(self):
        compiler = shutil.which('g++')
        if not compiler:
            self.skipTest('g++ unavailable')
        source = (ROOT / 'esp32-robot-original/src/main.cpp').read_text()
        globals_ = source[source.index('const int motor1Pin1'):source.index('WebServer server')]
        stop = source[source.index('void obstacleTask(void*);'):source.index('class Kalman {')]
        kalman = source[source.index('class Kalman {'):source.index('void setup(){')]
        sensors = source[source.index('float pingSensorFast(unsigned int index,unsigned long& durationUs){'):source.index('void getSensorData(){')]
        stub = r'''
#include <cassert>
#include <cstdint>
#include <cmath>
#define LOW 0
#define HIGH 1
unsigned long clockMs=0, echoDuration=0;
using SemaphoreHandle_t=int*;
using TickType_t=uint32_t;
int semaphore=0;
#define portMAX_DELAY 0xffffffff
#define pdMS_TO_TICKS(ms) (ms)
SemaphoreHandle_t xSemaphoreCreateMutex(){return &semaphore;}
void xSemaphoreTake(SemaphoreHandle_t lock,unsigned long){assert(lock&&!*lock);*lock=1;}
void xSemaphoreGive(SemaphoreHandle_t lock){assert(lock&&*lock);*lock=0;}
TickType_t xTaskGetTickCount(){return clockMs;}
struct TaskYield {};
void vTaskDelayUntil(TickType_t*,TickType_t interval){assert(interval==65);throw TaskYield{};}
int duties[40]={},levels[40]={};
unsigned long millis(){return clockMs;}
void digitalWrite(int p,int v){levels[p]=v;}
void analogWrite(int p,int v){duties[p]=v;}
void delayMicroseconds(int){}
unsigned long pulseIn(int,int,unsigned long){return echoDuration;}
'''
        probe = r'''
void capture(unsigned int index,float cm){
 nextSensor=index;clockMs+=65;
 echoDuration=cm<0?0:static_cast<unsigned long>(cm/0.01715f+0.5f);
 checkObstacleAndStop();
}
int main(){
 motorMutex=xSemaphoreCreateMutex();
 assert(!tryStartMotors('F'));
 sensorTaskReady=true;
 assert(OBSTACLE_STOP_CM==13.0f);
 for(int i=0;i<30;++i){capture(0,100);capture(1,80);}
 for(unsigned int index=0;index<2;++index){
  const char blocked=index==0?'F':'B', retreat=index==0?'B':'F';
  capture(0,100);capture(1,80);
  assert(tryStartMotors(blocked));capture(index,12.9f);
  assert(rawDistances[index]<=13&&filteredDistances[index]>13);
  assert(duties[ena]==0&&duties[enb]==0&&motorAction=='S');
  assert(!tryStartMotors(blocked));
  capture(index,-1);assert(!tryStartMotors(blocked));
  assert(tryStartMotors(retreat));capture(index,12.9f);
  assert(motorAction==retreat&&duties[ena]>0&&duties[enb]>0);
  for(char turn:{'L','R'}){
   assert(tryStartMotors(turn));capture(index,12.9f);assert(motorAction==turn);
   capture(1-index,12.9f);assert(motorAction=='S');
   for(char action:{'F','B','L','R'})assert(!tryStartMotors(action));
   capture(1-index,100);
  }
  capture(index,13.03f);assert(!obstacleBlocked[index]);
  assert(motorAction=='S');
  assert(tryStartMotors(blocked));capture(index,13.0f);assert(motorAction=='S');
  capture(index,100);assert(tryStartMotors(blocked));capture(index,1);assert(motorAction=='S');
  capture(index,100);
 }
 // A board-side lease cuts outputs without an HTTP handler or host STOP.
 assert(tryStartMotors('F',150));
 capture(0,100);assert(motorAction=='F');
 capture(1,100);assert(motorAction=='F');
 capture(0,100);assert(motorAction=='S'&&duties[ena]==0&&duties[enb]==0);
 // Unsigned elapsed arithmetic also works across millis() rollover.
 clockMs=0xfffffff0UL;assert(tryStartMotors('F',150));
 clockMs=static_cast<uint32_t>(clockMs+160);capture(0,100);assert(motorAction=='S');
 stopMotors();sensorTaskReady=false;obstacleBlocked[0]=obstacleBlocked[1]=false;
 motorAction='F';nextSensor=0;echoDuration=400;duties[ena]=duties[enb]=200;
 try{obstacleTask(nullptr);assert(false);}catch(const TaskYield&){}
 assert(sensorTaskReady&&obstacleBlocked[0]&&motorAction=='S');
 assert(duties[ena]==0&&duties[enb]==0&&semaphore==0);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / 'probe.cpp').write_text('#include <initializer_list>\n'+stub+globals_+stop+kalman+sensors+probe)
            subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', str(path/'probe.cpp'), '-o', str(path/'probe')],
                           check=True, capture_output=True, text=True)
            result = subprocess.run([str(path/'probe')], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
