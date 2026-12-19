let driveDirection=null,driveEpoch=0,driveBusy=false;
const drivePwm=document.getElementById('drive-pwm');
const drivePwmB=document.getElementById('drive-pwm-b');
const driveLink=document.getElementById('drive-link');
const controlGateway=document.querySelector('meta[name="jerry-control-path"]')?.content==='gateway';
const controlUrl=new URL('/api/control',location.href);
controlUrl.port='81';
const socketUrl=new URL('/api/drive',controlUrl);
socketUrl.protocol=location.protocol==='https:'?'wss:':'ws:';
let controlSocket=null,controlOpening=null,controlSequence=0;
const controlPending=new Map();
function openControlSocket(){
  if(controlSocket?.readyState===1)return Promise.resolve(controlSocket);
  if(controlOpening)return controlOpening;
  const socket=new WebSocket(socketUrl.href);
  controlSocket=socket;
  controlOpening=new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>{reject(Error('Control connection timed out'));socket.close();},3000);
    socket.onopen=()=>{clearTimeout(timer);resolve(socket);};
    socket.onerror=()=>{clearTimeout(timer);reject(Error('Control connection failed'));socket.close();};
    socket.onclose=()=>{
      clearTimeout(timer);reject(Error('Control connection closed'));
      if(controlSocket===socket)controlSocket=null;
      for(const [id,pending] of controlPending){
        if(pending.socket===socket){clearTimeout(pending.timer);controlPending.delete(id);pending.reject(Error('Control connection closed'));}
      }
    };
    socket.onmessage=event=>{
      try{
        const data=JSON.parse(event.data),pending=controlPending.get(data.request_id);
        if(!pending||pending.socket!==socket)return;
        clearTimeout(pending.timer);controlPending.delete(data.request_id);
        if(!data.ok)pending.reject(Error(data.reason||data.error||'Command rejected'));
        else pending.resolve(data);
      }catch(_){socket.close();}
    };
  }).finally(()=>{controlOpening=null;});
  return controlOpening;
}
async function socketCommand(command,timeout){
  // Only read-only warm-up and STOP may establish a connection. A failed
  // movement session requires another press; ARM/MOVE are never replayed.
  const socket=command==='PING'||command==='STOP'?await openControlSocket():controlSocket;
  if(!socket||socket.readyState!==1)throw Error('Control connection closed; release and press again');
  return new Promise((resolve,reject)=>{
    const id=controlSequence=controlSequence>=0xffffffff?1:controlSequence+1;
    const timer=setTimeout(()=>{
      controlPending.delete(id);reject(Error('Control request timed out'));socket.close();
    },timeout);
    controlPending.set(id,{socket,resolve,reject,timer});
    try{socket.send(`${id} ${command}`);}catch(error){clearTimeout(timer);controlPending.delete(id);reject(error);socket.close();}
  });
}
function driveMessage(value){document.getElementById('drive-message').textContent=value;}
async function controlCommand(command,timeout=command==='STOP'||command==='PING'?3000:250){
  if(!controlGateway&&typeof WebSocket!=='undefined')return socketCommand(command,timeout);
  const response=await fetch(controlGateway?'/api/control':controlUrl.href,{
    method:'POST',headers:{'Content-Type':'text/plain','X-Jerry-Control':'1'},
    body:command,keepalive:true,signal:AbortSignal.timeout(timeout)
  });
  const data=await response.json();
  if(!response.ok||!data.ok)throw Error(data.reason||data.error||'Command rejected');
  return data;
}
function stopDriving(message='Stopped and disarmed'){
  driveDirection=null;driveEpoch++;
  driveMessage(message);
  controlCommand('STOP').catch(error=>driveMessage(`STOP not acknowledged: ${error.message}. Board timeout stops motion.`));
}
async function startDriving(direction){
  if(driveBusy)return;
  if(Number(drivePwm.value)===0&&Number(drivePwmB.value)===0){driveMessage('Choose PWM above zero before driving.');return;}
  driveBusy=true;driveDirection=direction;
  const epoch=++driveEpoch;
  let failure='';
  try{
    driveMessage('Checking the control connection and sensor interlock…');
    // Read-only PING establishes the control connection before the short ARM
    // deadline starts. It never enables motors or refreshes a movement lease.
    const ready=await controlCommand('PING',3000);
    if(driveEpoch!==epoch||driveDirection!==direction)return;
    if(ready.armed)throw Error('Controller is already armed');
    if(ready.arm_blocker&&ready.arm_blocker!=='none')throw Error(ready.arm_blocker.replaceAll('_',' '));
    let reply=await controlCommand('ARM');
    if(!reply.armed||!reply.token)throw Error('Board did not arm');
    while(driveDirection===direction&&driveEpoch===epoch){
      const started=performance.now(),pwm=Number(drivePwm.value),pwmB=Number(drivePwmB.value);
      if(pwm===0&&pwmB===0)break;
      reply=await controlCommand(`MOVE ${reply.token} ${direction} ${pwm} ${pwmB}`);
      if(!reply.armed||reply.action!==direction||!reply.token)throw Error('Board stopped movement');
      if(driveEpoch!==epoch||driveDirection!==direction)break;
      if(reply.pwm_a!==pwm||reply.pwm_b!==pwmB)throw Error('PWM acknowledgement mismatch');
      driveMessage(`Driving ${direction} · PWM A ${reply.pwm_a} · B ${reply.pwm_b} / 255 · release to stop`);
      await new Promise(resolve=>setTimeout(resolve,Math.max(0,100-(performance.now()-started))));
    }
  }catch(error){
    failure=error.name==='TimeoutError'?'Control request timed out':error.message;
    driveMessage(`Movement stopped: ${failure}. Release and press again.`);
  }finally{
    driveDirection=null;
    // Also stop if an ARM reply arrives after the pointer was released.
    try{await controlCommand('STOP');}catch(error){
      driveMessage(`${failure?`Movement stopped: ${failure}. `:''}STOP not acknowledged: ${error.message}. Board timeout stops motion.`);
    }
    driveBusy=false;
  }
}
function updatePwmLabel(){
  document.getElementById('drive-pwm-label').textContent=`PWM A ${drivePwm.value} · B ${drivePwmB.value} / 255`;
  if(Number(drivePwm.value)===0&&Number(drivePwmB.value)===0&&driveBusy)stopDriving('PWM zero · stopped');
}
drivePwm.addEventListener('input',()=>{if(driveLink.checked)drivePwmB.value=drivePwm.value;updatePwmLabel();});
drivePwmB.addEventListener('input',()=>{if(driveLink.checked)drivePwm.value=drivePwmB.value;updatePwmLabel();});
driveLink.addEventListener('change',()=>{if(driveLink.checked)drivePwmB.value=drivePwm.value;updatePwmLabel();});
document.querySelectorAll('[data-drive]').forEach(button=>{
  button.style.touchAction='none';
  button.addEventListener('pointerdown',event=>{
    if(event.button!==0)return;
    event.preventDefault();button.setPointerCapture(event.pointerId);
    startDriving(button.dataset.drive);
  });
  button.addEventListener('contextmenu',event=>event.preventDefault());
});
document.getElementById('drive-stop').addEventListener('click',()=>stopDriving());
addEventListener('pointerup',()=>{if(driveBusy)stopDriving();});
addEventListener('pointercancel',()=>{if(driveBusy)stopDriving();});
addEventListener('blur',()=>{if(driveBusy)stopDriving('Window inactive · stopped');});
addEventListener('pagehide',()=>{if(driveBusy)stopDriving('Page closed · stopped');});
document.addEventListener('visibilitychange',()=>{
  if(document.hidden&&driveBusy)stopDriving('Tab hidden · stopped');
});
addEventListener('keydown',event=>{
  if(event.key==='Escape'||event.code==='Space'){event.preventDefault();stopDriving();}
});
