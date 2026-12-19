#pragma once
#include <Arduino.h>

static const char DASHBOARD_HTML[] PROGMEM = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>JERRY control</title>
<style>
body{font:16px system-ui,sans-serif;background:#111;color:#eee;max-width:650px;margin:0 auto;padding:16px}
h1{color:#63e568;margin:0 0 12px}section{border:1px solid #487b49;border-radius:9px;padding:12px;margin:10px 0}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;text-align:center}
button{font:inherit;min-height:54px;width:100%;border:1px solid #63e568;border-radius:8px;background:#17321b;color:#fff;touch-action:manipulation}
button:active{background:#315a37}#stop{border-color:#ff7272;background:#632626}
input{font:inherit;width:75px;padding:5px}small{color:#aaa}#result{min-height:1.5em}
</style></head><body>
<h1>JERRY</h1>
<section><strong>Control</strong><div class="grid">
<span></span><button onpointerdown="beginDrive(event,'forward')" onpointerup="endDrive()" onpointercancel="endDrive()">Forward</button><span></span>
<button onpointerdown="beginDrive(event,'left')" onpointerup="endDrive()" onpointercancel="endDrive()">Left</button><button id="stop" onclick="command('stop')">STOP</button><button onpointerdown="beginDrive(event,'right')" onpointerup="endDrive()" onpointercancel="endDrive()">Right</button>
<span></span><button onpointerdown="beginDrive(event,'backward')" onpointerup="endDrive()" onpointercancel="endDrive()">Backward</button><span></span>
</div><small>Hold a direction to drive; release to stop. Front IR detection stops forward motion. Reverse and turns remain available. Ultrasonic distances are measurements only.</small><p id="result">Ready</p></section>
<section><strong>Ultrasonic distances (measurement only)</strong><p>Front: <b id="front">--</b> &nbsp; Rear: <b id="back">--</b></p>
<p>Safety: <b id="safety">Starting</b> &nbsp; Motion: <b id="motion">Stopped</b></p>
<small id="raw">Waiting for sonar readings</small></section>
<section><strong>Other readings</strong><p>LDR <span id="ldr">--</span> &nbsp; Pitch <span id="pitch">--</span>° &nbsp; Roll <span id="roll">--</span>° &nbsp; Yaw <span id="yaw">--</span>°</p></section>
<section><strong>Motor speeds</strong><p>A <input id="speed1" type="number" min="0" max="255" value="200"> B <input id="speed2" type="number" min="0" max="255" value="200"> <button style="width:auto;padding:0 15px" onclick="setSpeeds()">Set</button></p></section>
<script>
const el=id=>document.getElementById(id);let pollController=null,activeCommands=0,heldDir=null,drivePending=false,driveTimer=null,sequence=Date.now()*1000;
const controlHeaders={'X-Jerry-Control':'1'};
function nextSequence(){sequence=Math.max(sequence+1,Date.now()*1000);return sequence;}
const distance=v=>v===null?'No echo':v.toFixed(1)+' cm';
function draw(d){
 el('front').textContent=distance(d.frontDist);el('back').textContent=distance(d.backDist);
 el('safety').textContent=d.motorFault?'MOTOR GUARD FAULT: RESTART REQUIRED':!d.safetyTaskReady?'MOTOR GUARD OFFLINE':!d.frontIrConfigured?'IR NOT CONFIGURED':d.frontIrDetected?'IR OBJECT: FORWARD BLOCKED':d.frontBlocked?'IR CLEARING':'IR CLEAR';
 el('motion').textContent=['Stopped','Forward','Backward','Left','Right'][d.motion]||'Unknown';
 el('raw').textContent='Raw front '+distance(d.frontRawDist)+' ('+d.frontEchoUs+' µs, '+(d.frontEchoStatus||'unknown')+'), rear '+distance(d.backRawDist)+' ('+d.backEchoUs+' µs, '+(d.backEchoStatus||'unknown')+')';
 for(const id of ['ldr','pitch','roll','yaw'])el(id).textContent=id==='ldr'?d.ldrValue:d[id].toFixed(1);
}
async function poll(){
 if(activeCommands){setTimeout(poll,400);return;}
 const c=new AbortController();pollController=c;const timeout=setTimeout(()=>c.abort(),1200);
 try{const r=await fetch('/getSensorData',{cache:'no-store',signal:c.signal});if(r.ok)draw(await r.json());}
 catch(e){}finally{clearTimeout(timeout);if(pollController===c)pollController=null;setTimeout(poll,500);}
}
async function command(dir){
 if(dir!=='stop'&&activeCommands)return;
 if(dir==='stop'){heldDir=null;clearTimeout(driveTimer);}
 activeCommands++;if(pollController)pollController.abort();
 el('result').textContent=dir==='stop'?'Stopping...':'Sending '+dir+'...';
 const c=new AbortController(),timeout=setTimeout(()=>c.abort(),1800);
 try{const path='/'+dir+(dir==='stop'?'?seq='+nextSequence():'');const r=await fetch(path,{cache:'no-store',signal:c.signal,headers:controlHeaders});el('result').textContent=await r.text();}
 catch(e){el('result').textContent='Connection error; STOP requested';if(dir!=='stop')fetch('/stop?seq='+nextSequence(),{cache:'no-store'}).catch(()=>{});}
 finally{clearTimeout(timeout);activeCommands--;}
}
function beginDrive(event,dir){
 event.preventDefault();event.currentTarget.setPointerCapture(event.pointerId);
 if(heldDir)return;
 heldDir=dir;el('result').textContent='Driving '+dir+'...';drive();
}
function endDrive(){if(!heldDir)return;heldDir=null;clearTimeout(driveTimer);command('stop');}
async function drive(){
 if(!heldDir||drivePending)return;
 const dir=heldDir;drivePending=true;activeCommands++;
 if(pollController)pollController.abort();
 const c=new AbortController(),timeout=setTimeout(()=>c.abort(),1800);
 try{
  const r=await fetch('/'+dir+'?duration_ms=900&seq='+nextSequence(),{cache:'no-store',signal:c.signal,headers:controlHeaders});
  if(!r.ok){heldDir=null;el('result').textContent=await r.text();}
 }catch(e){heldDir=null;el('result').textContent='Connection error; STOP requested';command('stop');}
 finally{clearTimeout(timeout);drivePending=false;activeCommands--;if(heldDir)driveTimer=setTimeout(drive,150);}
}
window.addEventListener('blur',endDrive);
document.addEventListener('visibilitychange',()=>{if(document.hidden)endDrive();});
async function setSpeeds(){
 const a=Math.max(0,Math.min(255,+el('speed1').value||0)),b=Math.max(0,Math.min(255,+el('speed2').value||0));
 try{await Promise.all([fetch('/setSpeed1?speed='+a,{headers:controlHeaders}),fetch('/setSpeed2?speed='+b,{headers:controlHeaders})]);el('result').textContent='Speeds set';}
 catch(e){el('result').textContent='Speed update failed';}
}
poll();
</script></body></html>)HTML";
