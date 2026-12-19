"""Exercise browser command correlation, disconnects and movement expiry without GPIO."""
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
PROBE = r'''
const vm=require('node:vm'),fs=require('node:fs'),assert=require('node:assert/strict');
const nodes={},sockets=[],calls=[];
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
let mode='normal';
class Socket {
 constructor(url){assert.equal(url,'ws://192.168.1.89:81/api/drive');this.readyState=0;sockets.push(this);queueMicrotask(()=>{this.readyState=1;this.onopen();});}
 send(text){
  const split=text.indexOf(' '),id=Number(text.slice(0,split)),command=text.slice(split+1);calls.push(command);
  if(mode==='silent')return;
  const data={request_id:id,ok:true,armed:command==='ARM'||command.startsWith('MOVE'),token:id,arm_blocker:'none'};
  if(command.startsWith('MOVE')){const parts=command.split(' ');Object.assign(data,{action:parts[2],pwm_a:Number(parts[3]),pwm_b:Number(parts[4])});}
  if(mode==='reject')Object.assign(data,{ok:false,reason:'front_invalid'});
  // Replies can arrive after a concurrent STOP response; IDs must keep them separate.
  setTimeout(()=>this.onmessage({data:JSON.stringify(data)}),command==='PING'?10:0);
 }
 close(){this.readyState=3;queueMicrotask(()=>this.onclose());}
}
const document={hidden:false,querySelector(){return {content:'direct'};},querySelectorAll(){return [];},addEventListener(){},
 getElementById(id){return nodes[id]??={value:'60',checked:true,textContent:'',addEventListener(){}};}};
const context=vm.createContext({document,performance,AbortSignal,setTimeout,clearTimeout,URL,WebSocket:Socket,
 location:{href:'http://192.168.1.89/',protocol:'http:'},addEventListener(){},fetch(){throw Error('Unexpected HTTP control');}});
vm.runInContext(fs.readFileSync(process.argv[1],'utf8'),context);
(async()=>{
 await assert.rejects(context.controlCommand('ARM'),/connection closed/);assert.equal(sockets.length,0);
 const [ping,stop]=await Promise.all([context.controlCommand('PING'),context.controlCommand('STOP')]);
 assert.equal(ping.request_id,1);assert.equal(stop.request_id,2);assert.equal(sockets.length,1);
 const running=context.startDriving('F');await sleep(40);context.stopDriving();await running;
 assert(calls.some(c=>c.startsWith('MOVE ')));assert.equal(calls.at(-1),'STOP');
 mode='reject';await assert.rejects(context.controlCommand('ARM'),/front_invalid/);
 mode='silent';const before=calls.length;
 await assert.rejects(context.controlCommand('MOVE 1 F 60 60',10),/timed out/);await sleep(0);
 await assert.rejects(context.controlCommand('ARM'),/connection closed/);
 assert.equal(calls.length,before+1);assert.equal(sockets.length,1); // No retry or silent reconnect.
 mode='normal';await context.controlCommand('PING');assert.equal(sockets.length,2);
 mode='silent';const pending=context.controlCommand('PING');await sleep(0);sockets.at(-1).close();
 await assert.rejects(pending,/connection closed/);
})().catch(error=>{console.error(error);process.exitCode=1;});
'''


class SocketDriveUiTests(unittest.TestCase):
    def test_correlation_hold_release_timeout_disconnect_and_no_replay(self):
        node = shutil.which('node')
        if not node:
            self.skipTest('Node unavailable')
        result = subprocess.run(
            [node, '-e', PROBE, str(ROOT / 'esp32-robot-controller/dashboard/drive.js')],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
