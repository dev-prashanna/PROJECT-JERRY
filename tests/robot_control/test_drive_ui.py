from pathlib import Path
import shutil
import subprocess
import unittest

ROOT=Path(__file__).resolve().parents[2]
PROBE=r'''
const vm=require('node:vm'),fs=require('node:fs'),assert=require('node:assert/strict');
const source=fs.readFileSync(process.argv[1],'utf8');
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
function setup(mode){
 const nodes={},events={},calls=[];let releaseArm;
 const document={hidden:false,querySelector(){return {content:mode==='gateway'?'gateway':'direct'};},getElementById(id){return nodes[id]??=( {value:'60',checked:true,textContent:'',handlers:{},addEventListener(name,fn){this.handlers[name]=fn;}} );},querySelectorAll(){return [];},addEventListener(name,fn){events[name]=fn;}};
 const response=data=>({ok:true,json:async()=>data});
 const context=vm.createContext({document,connected:false,performance,AbortSignal:{timeout(ms){return {timeoutMs:ms};}},setTimeout,URL,location:{href:'http://192.168.1.89/'},
  addEventListener(name,fn){events[name]=fn;},
  async fetch(url,options){
   calls.push(options.body);assert.equal(options.headers['X-Jerry-Control'],'1');
   assert.equal(options.signal.timeoutMs,['PING','STOP'].includes(options.body)?3000:250);
   assert.equal(url,mode==='gateway'?'/api/control':'http://192.168.1.89:81/api/control');
   if(options.body==='PING'){
    if(mode==='warmdelay')return new Promise(resolve=>{releaseArm=()=>resolve(response({ok:true,armed:false,arm_blocker:'none'}));});
    return response({ok:true,armed:false,arm_blocker:['blocked','blockedstop'].includes(mode)?'front_needs_three_valid_samples':'none'});
   }
   if(options.body==='ARM'){
    if(mode==='timeoutstop'){const error=Error('signal timed out');error.name='TimeoutError';throw error;}
    if(mode==='delayed')return new Promise(resolve=>{releaseArm=()=>resolve(response({ok:true,armed:true,token:1}));});
    return response({ok:true,armed:true,token:1});
   }
   if(options.body==='STOP'){
    if(['blockedstop','timeoutstop'].includes(mode))throw Error('Wi-Fi lost');
    return response({ok:true,armed:false});
   }
   if(mode==='failure')throw Error('Wi-Fi lost');
   const fields=options.body.split(' ');
   return response({ok:true,armed:true,action:fields[2],pwm:Number(fields[3]),pwm_a:Number(fields[3]),pwm_b:Number(fields[4]),token:Number(fields[1])+1});
  }});
 vm.runInContext(source,context);
 return {context,calls,nodes,events,release:()=>releaseArm()};
}
(async()=>{
 let test=setup('normal'),running=test.context.startDriving('F');
 await sleep(25);test.nodes['drive-pwm'].value='120';test.nodes['drive-pwm'].handlers.input();
 await sleep(110);test.events.pointerup();await running;
 assert(test.calls.some(command=>command.endsWith('F 60 60')));
 assert(test.calls.some(command=>command.endsWith('F 120 120')));
 assert.equal(test.calls.at(-1),'STOP');assert.equal(test.calls.filter(x=>x==='ARM').length,1);
 test=setup('delayed');running=test.context.startDriving('F');
 await sleep(0);test.events.pointerup();test.release();await running;
 assert(!test.calls.some(x=>x.startsWith('MOVE')));assert.equal(test.calls.at(-1),'STOP');
 test=setup('failure');await test.context.startDriving('R');
 assert.equal(test.calls.filter(x=>x==='ARM').length,1);
 assert.equal(test.calls.filter(x=>x.startsWith('MOVE')).length,1);
 assert.equal(test.calls.at(-1),'STOP');
 test=setup('normal');running=test.context.startDriving('B');await sleep(0);
 test.nodes['drive-pwm'].value='0';test.nodes['drive-pwm'].handlers.input();await running;
 assert.equal(test.calls.at(-1),'STOP');
 test=setup('normal');running=test.context.startDriving('L');await sleep(0);
 test.events.blur();await running;assert.equal(test.calls.at(-1),'STOP');
 test=setup('blocked');await test.context.startDriving('F');
 assert(!test.calls.includes('ARM'));assert(!test.calls.some(x=>x.startsWith('MOVE')));
 test=setup('blockedstop');await test.context.startDriving('F');
 assert(!test.calls.includes('ARM'));assert(!test.calls.some(x=>x.startsWith('MOVE')));
 assert.match(test.nodes['drive-message'].textContent,/front needs three valid samples.*STOP not acknowledged/);
 test=setup('timeoutstop');await test.context.startDriving('F');
 assert(!test.calls.some(x=>x.startsWith('MOVE')));
 assert.match(test.nodes['drive-message'].textContent,/Control request timed out.*STOP not acknowledged/);
 test=setup('warmdelay');running=test.context.startDriving('F');
 await sleep(0);test.events.pointerup();test.release();await running;
 assert(!test.calls.includes('ARM'));
 test=setup('gateway');running=test.context.startDriving('F');await sleep(0);
 test.events.pointerup();await running;assert.equal(test.calls.at(-1),'STOP');
 test=setup('normal');test.nodes['drive-link'].checked=false;
 test.nodes['drive-pwm-b'].value='140';running=test.context.startDriving('F');
 await sleep(20);test.nodes['drive-pwm-b'].value='180';test.nodes['drive-pwm-b'].handlers.input();
 await sleep(110);test.events.pointerup();await running;
 assert(test.calls.some(command=>command.endsWith('F 60 140')));
 assert(test.calls.some(command=>command.endsWith('F 60 180')));
})().catch(error=>{console.error(error);process.exitCode=1;});
'''

class DriveUiTests(unittest.TestCase):
    def test_hold_pwm_release_delayed_arm_connection_loss_and_blur(self):
        node=shutil.which('node')
        if not node:self.skipTest('Node unavailable')
        result=subprocess.run([node,'-e',PROBE,str(ROOT/'esp32-robot-controller/dashboard/drive.js')],
                              capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
