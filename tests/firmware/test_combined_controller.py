"""Compile the deployed firmware against inert GPIO/serial stubs; never actuate hardware."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

STUB = r'''
#pragma once
#include <stdint.h>
#include <string>
#include <cstdarg>
#include <cstdio>
#define IRAM_ATTR
#define HIGH 1
#define LOW 0
#define INPUT 0
#define OUTPUT 1
#define CHANGE 2
#define ESP_ARDUINO_VERSION_MAJOR 2
using portMUX_TYPE = int;
#define portMUX_INITIALIZER_UNLOCKED 0
#define portENTER_CRITICAL(x) ((void)(x))
#define portEXIT_CRITICAL(x) ((void)(x))
#define portENTER_CRITICAL_ISR(x) ((void)(x))
#define portEXIT_CRITICAL_ISR(x) ((void)(x))
static uint64_t clockUs = 0;
static int levels[40] = {}, duties[40] = {};
static uint32_t millis() { return uint32_t(clockUs/1000); }
static uint32_t micros() { return uint32_t(clockUs); }
static void delay(unsigned long ms) { clockUs += ms*1000; }
static void delayMicroseconds(unsigned int us) { clockUs += us; }
static void digitalWrite(int pin, int value) { levels[pin] = value; }
static int digitalRead(int pin) { return levels[pin]; }
static void pinMode(int, int) {}
static void analogWrite(int pin, unsigned int value) { duties[pin] = value; }
static void analogWriteResolution(int) {}
static void analogWriteFrequency(int) {}
static int digitalPinToInterrupt(int pin) { return pin; }
static void attachInterrupt(int, void (*)(), int) {}
struct SerialStub {
 std::string input, output;
 void begin(int) {}
 int available() { return input.size(); }
 int availableForWrite() { return 127; }
 char read() { char value=input[0]; input.erase(0,1); return value; }
 void println(const char* text) { output += text; output += '\n'; }
 void printf(const char* format, ...) {
  char buffer[1024]; va_list args; va_start(args, format);
  vsnprintf(buffer, sizeof(buffer), format, args); va_end(args); output += buffer;
 }
} Serial;
'''

PROBE = r'''
#include <cassert>
#include <limits>
#include "MAIN_SOURCE"
void send(const char* text) { char buffer[128]; snprintf(buffer,sizeof(buffer),"%s",text); command(buffer); }
void clearRanges() {
 for (int n=0;n<3;n++) { safety.observe(0,20,millis()); safety.observe(1,20,millis()); }
}
void start(char action='F') {
 clearRanges(); send("ARM 10"); assert(safety.armed);
 char buffer[64]; snprintf(buffer,sizeof(buffer),"MOVE 11 %c 100",action);send(buffer);
 assert(safety.action==action && duties[ENA]==100 && duties[ENB]==100);
 // Direction inputs match the supplied robot.ino: F, B, L, R.
 const int expected[4][4]={{HIGH,LOW,HIGH,LOW},{LOW,HIGH,LOW,HIGH},{LOW,HIGH,HIGH,LOW},{HIGH,LOW,LOW,HIGH}};
 int row=action=='F'?0:action=='B'?1:action=='L'?2:3;
 assert(levels[IN1]==expected[row][0]&&levels[IN2]==expected[row][1]);
 assert(levels[IN3]==expected[row][2]&&levels[IN4]==expected[row][3]);
}
void stopped() { applyMotors(); assert(!safety.armed && safety.action=='S' && duties[ENA]==0 && duties[ENB]==0); }
int main() {
 setup(); stopped();
 assert(ENA==5&&IN1==18&&IN2==19&&ENB==23&&IN3==21&&IN4==22);
 assert(TRIG[0]==4&&ECHO[0]==34&&TRIG[1]==15&&ECHO[1]==32);
 send("MOVE 1 F 100"); stopped(); // Startup cannot move.
 start();
 assert(safety.ranges[0].filtered==20);
 safety.observe(0,3.9f,millis()); enforceSafety(); stopped(); // Raw threshold bypasses median.
 assert(safety.ranges[0].filtered==20);
 send("MOVE 12 F 100"); stopped();
 safety.observe(0,5,millis()); send("ARM 13"); stopped(); // Hysteresis.
 clearRanges(); send("MOVE 14 F 100"); stopped(); // Clearing never resumes motion.
 for (char action : {'F','B','L','R'}) {
  start(action); safety.observe(1,3,millis()); enforceSafety(); stopped();
 }
 start(); safety.observe(0,-1,millis()); enforceSafety(); stopped();
 start(); safety.observe(1,-1,millis()); enforceSafety(); stopped();
 start(); clockUs+=251000; enforceSafety(); stopped(); // Stale range.
 start();
 clockUs+=399000; clearRanges(); send("Q 20"); assert(safety.action=='F');
 clockUs+=1000; clearRanges(); send("Q 21"); stopped(); // Queries never refresh lease.
 assert(std::string(safety.reason)=="command_timeout");
 start();
 for (const char* text : {"MOVE 30 F 256", "MOVE 31 F -1", "MOVE 32 F 0", "MOVE 33 X 100", "MOVE 34 F 100 trailing", "MOVE -1 F 100", "MOVE 4294967296 F 100", "ARM 35", "T 36", "CAL 37", "DHT 38 11"}) {
  send(text);
  assert(safety.speed==100 && safety.action=='F');
 }
 clockUs+=400000; clearRanges(); enforceSafety(); stopped();
 start(); send("STOP 40"); stopped();
 clearRanges();send("ARM 41");send("MOVE 42 F 75 140");
 assert(duties[ENA]==75&&duties[ENB]==140);
 send("MOVE 43 F 75 200");assert(duties[ENA]==75&&duties[ENB]==200);
 send("MOVE 44 F 0 180");assert(duties[ENA]==0&&duties[ENB]==180&&safety.armed);
 send("MOVE 45 F 0 0");assert(duties[ENA]==0&&duties[ENB]==180);
 send("STOP 46");stopped();
 // A short echo captured through the real interrupt path cuts motor PWM.
 start(); activeSensor=0; pingStartUs=micros();
 echoes[0].listening=true;echoes[0].rose=false;echoes[0].done=false;
 levels[ECHO[0]]=HIGH;frontEcho();clockUs+=150;
 levels[ECHO[0]]=LOW;frontEcho();pollSensors();stopped();
 // Missing echo timeout does the same.
 start();activeSensor=1;pingStartUs=micros();echoes[1].listening=true;echoes[1].done=false;
 clockUs+=30001;pollSensors();stopped();
 // Raw data at exactly 4 cm is not below the configured boundary.
 start();safety.observe(0,4,millis());enforceSafety();assert(safety.action=='F');
 safety.stop("test");applyMotors();
 // millis() wrap arithmetic remains bounded.
 RobotSafety wrap;
 uint32_t nearWrap=0xffffff9b;
 for(int i=0;i<3;i++){wrap.observe(0,10,nearWrap);wrap.observe(1,10,nearWrap);}
 assert(wrap.arm(nearWrap));assert(wrap.move('F',50,nearWrap));
 assert(wrap.check(49));assert(!wrap.check(200));assert(!wrap.armed);
 // Invalid serial floods and partial lines cannot keep motion alive.
 start();Serial.input=std::string(10000,'X');
 for(int i=0;i<410;i++){clearRanges();loop();}
 stopped();
 // Serial Monitor diagnostics distinguish valid, invalid and stale readings.
 Serial.output.clear();clockUs+=1000000;
 clearRanges();printRangeMonitor();
 assert(Serial.output.find("[ranges] front=20.00 rear=20.00 (cm)")!=std::string::npos);
 Serial.output.clear();clockUs+=1000000;safety.observe(1,-1,millis());printRangeMonitor();
 assert(Serial.output.find("front=STALE rear=INVALID")!=std::string::npos);
 Serial.output.clear();start();clockUs+=1000000;printRangeMonitor();
 assert(Serial.output.find("[ranges]")==std::string::npos); // Armed control has no unsolicited diagnostic traffic.
}
'''

class CombinedTests(unittest.TestCase):
    def test_firmware_safety_and_motor_outputs(self):
        compiler = shutil.which('g++')
        if not compiler: self.skipTest('g++ unavailable')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            (path/'Arduino.h').write_text(STUB)
            (path/'probe.cpp').write_text(PROBE.replace('MAIN_SOURCE',str(ROOT/'esp32-robot-controller/src/main.cpp')))
            subprocess.run([compiler,'-std=c++17','-Wall','-Wextra','-DROBOT_NO_TELEMETRY','-I',folder,str(path/'probe.cpp'),'-o',str(path/'probe')],check=True,capture_output=True,text=True)
            result=subprocess.run([str(path/'probe')],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)

if __name__=='__main__':unittest.main()
