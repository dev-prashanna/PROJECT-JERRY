"""Compile actual wireless policy with inert GPIO; verify PWM and stop ownership."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from test_combined_controller import STUB

ROOT=Path(__file__).resolve().parents[2]
PROBE=r'''
#include <cassert>
#include <cstring>
#include "MAIN_SOURCE"
void clearRanges(){for(int n=0;n<3;n++){safety.observe(0,20,millis());safety.observe(1,20,millis());}}
WirelessReply run(const char* text,uint32_t token){
 WirelessRequest request;assert(parseWireless(text,request));request.received=millis();
 auto reply=wireless.execute(request,safety,millis(),token);applyMotors();return reply;
}
int main(){
 setup();clearRanges();
 auto ping=run("PING",111);assert(ping.ok&&!ping.armed&&ping.token==0&&duties[ENA]==0);
 auto arm=run("ARM",123);assert(arm.ok&&arm.armed&&arm.token==123);
 auto move=run("MOVE 123 F 60",124);assert(move.ok&&duties[ENA]==60&&duties[ENB]==60);
 auto replay=run("MOVE 123 F 200",125);assert(!replay.ok&&duties[ENA]==60);
 auto pwm=run("MOVE 124 F 140",126);assert(pwm.ok&&duties[ENA]==140&&duties[ENB]==140);
 auto movingPing=run("PING",777);assert(movingPing.ok&&movingPing.token==0&&duties[ENA]==140);
 auto independent=run("MOVE 126 F 0 180",129);
 assert(independent.ok&&independent.pwmA==0&&independent.pwmB==180&&independent.pwm==180);
 assert(duties[ENA]==0&&duties[ENB]==180);
 auto stop=run("STOP",127);assert(stop.ok&&!safety.armed&&duties[ENA]==0);
 assert(!run("MOVE 126 F 200",128).ok);assert(!safety.armed);
 clearRanges();assert(run("ARM",200).ok);assert(run("MOVE 200 B 80",201).ok);
 clockUs+=299000;clearRanges();assert(run("PING",888).ok);assert(safety.armed);
 clockUs+=1000;clearRanges();enforceSafety();
 assert(!safety.armed&&duties[ENA]==0&&std::strcmp(safety.reason,"wireless_timeout")==0);
 assert(!run("MOVE 201 B 80",202).ok); // No automatic rearming.
 clearRanges();assert(run("ARM",300).ok);assert(run("MOVE 300 L 80",301).ok);
 safety.observe(1,3,millis());enforceSafety();assert(!safety.armed&&duties[ENA]==0);
 clearRanges();assert(run("ARM",400).ok);assert(run("MOVE 400 R 80",401).ok);
 char usb[]="STOP 10";command(usb);assert(!safety.armed&&duties[ENA]==0);
 assert(!run("MOVE 401 F 80",402).ok);
 clearRanges();WirelessRequest old;assert(parseWireless("ARM",old));old.received=millis()-100;
 assert(!wireless.execute(old,safety,millis(),500).ok&&!safety.armed);
 // Arming errors describe the current blocker rather than a previous STOP.
 RobotSafety warming;warming.observe(0,20,millis());warming.observe(1,20,millis());
 assert(!warming.arm(millis()));assert(std::strcmp(warming.reason,"front_needs_three_valid_samples")==0);
 warming.observe(0,-1,millis(),"echo_timeout");
 assert(warming.ranges[0].attempts==2&&warming.ranges[0].invalidCount==1&&warming.ranges[0].validStreak==0);
 assert(std::strcmp(warming.ranges[0].fault,"echo_timeout")==0);
 assert(!warming.arm(millis())&&std::strcmp(warming.reason,"front_invalid")==0);
 for(const char* input:{"", "MOVE", "MOVE ","MOVE 1", "MOVE 1 F", "MOVE 0 F 80", "MOVE -1 F 80", "MOVE 4294967296 F 80", "MOVE 1 F 0", "MOVE 1 F 256", "MOVE 1 X 80", "MOVE 1 F 80 trailing", "MOVE 1 F 80 -1", "MOVE 1 F 80 256", "MOVE 1 F 0 0", "MOVE 1 F 80 90 trailing", "ARM ", "STOP trailing"}){
  WirelessRequest malformed;assert(!parseWireless(input,malformed));
 }
 // Token expiry across millis rollover.
 RobotSafety wrap;WirelessControl remote;
 uint32_t near=0xffffff9b;
 for(int n=0;n<3;n++){wrap.observe(0,20,near);wrap.observe(1,20,near);}
 WirelessRequest request;request.operation='A';request.received=near;
 assert(remote.execute(request,wrap,near,1234).ok);
 remote.tick(wrap,199);assert(!wrap.armed);
}
'''

class WirelessPolicyTests(unittest.TestCase):
    def test_actual_motor_pwm_tokens_timeouts_faults_and_usb_takeover(self):
        compiler=shutil.which('g++')
        if not compiler:self.skipTest('g++ unavailable')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            (path/'Arduino.h').write_text(STUB)
            (path/'probe.cpp').write_text(PROBE.replace('MAIN_SOURCE',str(ROOT/'esp32-robot-controller/src/main.cpp')))
            subprocess.run([compiler,'-std=c++17','-Wall','-Wextra','-DROBOT_NO_TELEMETRY',
                            '-I',folder,str(path/'probe.cpp'),'-o',str(path/'probe')],
                           check=True,capture_output=True,text=True)
            result=subprocess.run([str(path/'probe')],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
