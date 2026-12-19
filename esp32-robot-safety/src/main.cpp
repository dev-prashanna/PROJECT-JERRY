#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <Wire.h>
#include <math.h>
#include <stdlib.h>
#include <errno.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/semphr.h>
#include "secrets.h"
#include "DashboardGzip.h"
#include "SafetyPolicy.h"
#include "DistanceTelemetry.h"
#include "FrontIrConfig.h"
#include "EchoCapture.h"
#include <atomic>

// Pin map for the installed robot. Never connect a 5 V HC-SR04 ECHO directly to ESP32.
constexpr int motor1Pin1=18, motor1Pin2=19, motor2Pin1=21, motor2Pin2=22;
constexpr int ena=5, enb=23;
constexpr int frontTrig=15, frontEcho=4, backTrig=13, backEcho=14;
constexpr int ldrPin=33, imuSda=26, imuScl=25;
constexpr unsigned long DEFAULT_MOTION_LEASE_MS=900;
// Allow acoustic settling between either sensor's trigger (130 ms per sensor).
// GPIO interrupts capture echoes without blocking the safety or motor tasks.
constexpr unsigned long SONAR_GAP_MS=65;
constexpr unsigned long IMU_INTERVAL_MS=20;
constexpr unsigned long WIFI_RETRY_MS=5000;

WebServer server(80);
SemaphoreHandle_t motorMutex=nullptr;
SemaphoreHandle_t telemetryMutex=nullptr;
TaskHandle_t sonarTaskHandle=nullptr;
TaskHandle_t guardTaskHandle=nullptr;
std::atomic<bool> motorFault{false};
uint32_t lastGuardHeartbeatMs=0;
int speed1=200, speed2=200;

MotionState currentMotion=STOPPED;
uint32_t motionLeaseStartMs=0,motionLeaseMs=0;
uint64_t lastUiCommandSeq=0;
FrontIrState frontIr;
struct SensorData {
  int ldrValue=0;
  float pitch=0, roll=0, yaw=0;
  bool emergencyStopTriggered=false;
  bool safetyTaskReady=false;
} sensorData;
SonarState sonar[2];
int safetyCore=-1;
unsigned long lastSensorReadTime=0, lastTime=0;
float axOffset=0, ayOffset=0, azOffset=0, gxOffset=0, gyOffset=0, gzOffset=0;
bool imuReady=false;

// Minimal MPU6050 register access. The device must use its default +/-2g, +/-250 dps ranges.
bool writeMpu(uint8_t reg,uint8_t value){
  Wire.beginTransmission(0x68); Wire.write(reg); Wire.write(value);
  return Wire.endTransmission()==0;
}
bool readMpu(uint8_t reg,uint8_t* out,size_t count){
  Wire.beginTransmission(0x68); Wire.write(reg);
  if(Wire.endTransmission(false)!=0)return false;
  if(Wire.requestFrom((uint8_t)0x68,(uint8_t)count)!=(int)count)return false;
  for(size_t i=0;i<count;i++)out[i]=Wire.read();
  return true;
}
bool readMotion6(int16_t& ax,int16_t& ay,int16_t& az,int16_t& gx,int16_t& gy,int16_t& gz){
  uint8_t b[14];
  if(!readMpu(0x3B,b,sizeof(b)))return false;
  ax=(int16_t)((b[0]<<8)|b[1]); ay=(int16_t)((b[2]<<8)|b[3]);
  az=(int16_t)((b[4]<<8)|b[5]); gx=(int16_t)((b[8]<<8)|b[9]);
  gy=(int16_t)((b[10]<<8)|b[11]); gz=(int16_t)((b[12]<<8)|b[13]);
  return true;
}
void calibrateMPU6050(){
  long axSum=0,aySum=0,azSum=0,gxSum=0,gySum=0,gzSum=0;
  Serial.println("Calibrating MPU6050: keep robot still and flat"); delay(1000);
  for(int i=0;i<1000;i++){
    int16_t ax,ay,az,gx,gy,gz;
    if(!readMotion6(ax,ay,az,gx,gy,gz)){
      imuReady=false;Serial.println("MPU6050 read failed during calibration");return;
    }
    axSum+=ax; aySum+=ay; azSum+=az-16384;
    gxSum+=gx; gySum+=gy; gzSum+=gz; delay(2);
  }
  axOffset=axSum/1000.0f;ayOffset=aySum/1000.0f;azOffset=azSum/1000.0f;
  gxOffset=gxSum/1000.0f;gyOffset=gySum/1000.0f;gzOffset=gzSum/1000.0f;
  Serial.println("MPU6050 calibration complete");
}
void updateSensorData(){
  int ldrValue=analogRead(ldrPin);
  if(motorMutex)xSemaphoreTake(motorMutex,portMAX_DELAY);
  sensorData.ldrValue=ldrValue;
  if(motorMutex)xSemaphoreGive(motorMutex);
  if(!imuReady)return;
  int16_t rawAx,rawAy,rawAz,rawGx,rawGy,rawGz;
  if(!readMotion6(rawAx,rawAy,rawAz,rawGx,rawGy,rawGz))return;
  float ax=rawAx-axOffset,ay=rawAy-ayOffset,az=rawAz-azOffset;
  float gx=(rawGx-gxOffset)/131.0f,gy=(rawGy-gyOffset)/131.0f,gz=(rawGz-gzOffset)/131.0f;
  unsigned long now=millis();float dt=(now-lastTime)/1000.0f;lastTime=now;
  if(dt>0.2f)dt=0.2f;
  float accelPitch=atan2f(ay,sqrtf(ax*ax+az*az))*180.0f/PI;
  float accelRoll=atan2f(-ax,sqrtf(ay*ay+az*az))*180.0f/PI;
  if(motorMutex)xSemaphoreTake(motorMutex,portMAX_DELAY);
  sensorData.pitch=0.98f*(sensorData.pitch+gx*dt)+0.02f*accelPitch;
  sensorData.roll=0.98f*(sensorData.roll+gy*dt)+0.02f*accelRoll;
  if(fabsf(gz)>1.2f)sensorData.yaw+=gz*dt;
  if(motorMutex)xSemaphoreGive(motorMutex);
}

// Call only with motorMutex held (or during setup before the task exists).
void stopMotorOutputs(){
  analogWrite(ena,0);analogWrite(enb,0);
  digitalWrite(motor1Pin1,LOW);digitalWrite(motor1Pin2,LOW);
  digitalWrite(motor2Pin1,LOW);digitalWrite(motor2Pin2,LOW);
  currentMotion=STOPPED;
  motionLeaseMs=0;
}
void stopMotorsHardware(){
  if(motorMutex)xSemaphoreTake(motorMutex,portMAX_DELAY);
  stopMotorOutputs();
  if(motorMutex)xSemaphoreGive(motorMutex);
}
bool motionLeaseExpired(uint32_t now){
  return leaseExpired(currentMotion,motionLeaseStartMs,motionLeaseMs,now);
}
void sampleFrontIr(){
  if(FRONT_IR_CONFIGURED)frontIr.observe(digitalRead(FRONT_IR_PIN)==FRONT_IR_DETECTED_LEVEL,millis());
}
bool obstacleFor(MotionState motion){return obstacleFor(motion,frontIr);}
bool startMotion(MotionState motion,unsigned long leaseMs){
  if(!motorMutex)return false;
  xSemaphoreTake(motorMutex,portMAX_DELAY);
  sampleFrontIr();
  if(motorFault.load() || !guardTaskHandle || uint32_t(millis()-lastGuardHeartbeatMs)>50 ||
     obstacleFor(motion)){
    xSemaphoreGive(motorMutex);return false;
  }
  if(currentMotion==motion){
    // A held button refreshes its lease without cutting PWM on every request.
    motionLeaseStartMs=millis();motionLeaseMs=leaseMs;
    analogWrite(ena,speed1);analogWrite(enb,speed2);
    xSemaphoreGive(motorMutex);
    return true;
  }
  // Disable both enables before changing direction.
  analogWrite(ena,0);analogWrite(enb,0);
  bool in1High=motorAIn1High(motion),in3High=motorBIn3High(motion);
  digitalWrite(motor1Pin1,in1High?HIGH:LOW);digitalWrite(motor1Pin2,in1High?LOW:HIGH);
  digitalWrite(motor2Pin1,in3High?HIGH:LOW);digitalWrite(motor2Pin2,in3High?LOW:HIGH);
  currentMotion=motion;
  motionLeaseStartMs=millis();motionLeaseMs=leaseMs;
  sensorData.emergencyStopTriggered=false;
  analogWrite(ena,speed1);analogWrite(enb,speed2);
  xSemaphoreGive(motorMutex);
  return true;
}
EchoCapture echoes[2];
const char* echoStatus[2]={"not_sampled","not_sampled"};
portMUX_TYPE echoMux=portMUX_INITIALIZER_UNLOCKED;
void IRAM_ATTR echoChanged(unsigned int index){
  uint32_t now=micros();bool high=digitalRead(index==0?frontEcho:backEcho)==HIGH;
  portENTER_CRITICAL_ISR(&echoMux);
  echoes[index].edge(high,now);
  portEXIT_CRITICAL_ISR(&echoMux);
}
void IRAM_ATTR frontEchoChanged(){echoChanged(0);}
void IRAM_ATTR backEchoChanged(){echoChanged(1);}
void sonarTaskCore0(void*){
  int active=-1;unsigned int next=0;
  uint32_t lastPing=millis()-SONAR_GAP_MS;
  for(;;){
    if(active>=0){
      portENTER_CRITICAL(&echoMux);
      bool done=echoes[active].done;uint32_t duration=echoes[active].duration;
      bool malformed=echoes[active].malformed;
      bool finished=echoes[active].finished(micros());
      if(finished)echoes[active].listening=false;
      portEXIT_CRITICAL(&echoMux);
      if(finished){
        float cm=done && duration?duration*0.0343f/2.0f:-1.0f;
        const char* status=malformed?"invalid_edges":!done?"no_echo":cm>400?"out_of_range":cm<2?"below_range":"ok";
        if(cm>400)cm=-1;
        xSemaphoreTake(telemetryMutex,portMAX_DELAY);
        echoStatus[active]=status;
        updateSonar(sonar[active],cm,done?duration:0,false,millis());
        xSemaphoreGive(telemetryMutex);
        active=-1;
      }
    }
    if(active<0 && uint32_t(millis()-lastPing)>=SONAR_GAP_MS){
      unsigned int index=next;next=1-next;lastPing=millis();
      int trig=index==0?frontTrig:backTrig,echo=index==0?frontEcho:backEcho;
      if(digitalRead(echo)==HIGH){
        xSemaphoreTake(telemetryMutex,portMAX_DELAY);
        echoStatus[index]="echo_stuck_high";
        updateSonar(sonar[index],-1,0,true,millis());
        xSemaphoreGive(telemetryMutex);
      }else{
        digitalWrite(trig,LOW);delayMicroseconds(2);
        portENTER_CRITICAL(&echoMux);
        echoes[index].begin(micros());
        digitalWrite(trig,HIGH);delayMicroseconds(10);digitalWrite(trig,LOW);
        portEXIT_CRITICAL(&echoMux);
        active=index;
      }
    }
    vTaskDelay(pdMS_TO_TICKS(1));
  }
}
// Independent of HTTP, IMU reads and sonar echo waits. All PWM changes
// normally hold motorMutex; a wedged holder latches a fault and cuts enables.
void motorGuardTask(void*){
  TickType_t wake=xTaskGetTickCount();
  bool waiting=false;uint32_t waitStarted=0;
  for(;;){
    if(xSemaphoreTake(motorMutex,pdMS_TO_TICKS(2))==pdTRUE){
      waiting=false;lastGuardHeartbeatMs=millis();
      safetyCore=xPortGetCoreID();sampleFrontIr();
      sensorData.safetyTaskReady=true;
      if(currentMotion!=STOPPED && (motorFault.load() ||
         obstacleFor(currentMotion) || motionLeaseExpired(millis()))){
        sensorData.emergencyStopTriggered=obstacleFor(currentMotion);
        stopMotorOutputs();
      }
      xSemaphoreGive(motorMutex);
    }else{
      if(!waiting){waiting=true;waitStarted=millis();}
      if(uint32_t(millis()-waitStarted)>=50){
        motorFault.store(true);analogWrite(ena,0);analogWrite(enb,0);
      }
    }
    vTaskDelayUntil(&wake,pdMS_TO_TICKS(5));
  }
}
void handleRoot();
void moveForward();void moveBackward();void turnLeft();void turnRight();void stop();
void setSpeed1();void setSpeed2();void getSensorData();void getDistances();
void setup(){
  Serial.begin(115200);
  for(int pin:{ena,enb,motor1Pin1,motor1Pin2,motor2Pin1,motor2Pin2}){
    digitalWrite(pin,LOW);pinMode(pin,OUTPUT);
  }
  stopMotorOutputs();
  for(int pin:{frontTrig,backTrig}){digitalWrite(pin,LOW);pinMode(pin,OUTPUT);}
  pinMode(frontEcho,INPUT);pinMode(backEcho,INPUT);
  pinMode(ldrPin,INPUT);
  if(FRONT_IR_CONFIGURED)pinMode(FRONT_IR_PIN,INPUT);
  attachInterrupt(digitalPinToInterrupt(frontEcho),frontEchoChanged,CHANGE);
  attachInterrupt(digitalPinToInterrupt(backEcho),backEchoChanged,CHANGE);
  motorMutex=xSemaphoreCreateMutex();
  telemetryMutex=xSemaphoreCreateMutex();
  if(!telemetryMutex || xTaskCreatePinnedToCore(sonarTaskCore0,"sonar-telemetry",4096,nullptr,2,&sonarTaskHandle,0)!=pdPASS){
    Serial.println("Sonar telemetry unavailable");
  }
  if(motorMutex && xTaskCreatePinnedToCore(motorGuardTask,"motor-guard",3072,nullptr,5,&guardTaskHandle,1)!=pdPASS){
    guardTaskHandle=nullptr;Serial.println("Motor guard failed: motion disabled");
  }
  Wire.begin(imuSda,imuScl);
  uint8_t who=0;
  imuReady=readMpu(0x75,&who,1) && who==0x68 && writeMpu(0x6B,0x00)
    && writeMpu(0x1A,0x04) && writeMpu(0x1B,0x00) && writeMpu(0x1C,0x00);
  if(imuReady)calibrateMPU6050();else Serial.println("MPU6050 unavailable");
  WiFi.begin(ssid,password);
  unsigned long lastWiFiReport=0;
  unsigned long wifiStart=millis();
  while(WiFi.status()!=WL_CONNECTED && millis()-wifiStart<15000){
    delay(100);
    if(millis()-lastWiFiReport>=3000){
      Serial.printf("Waiting for Wi-Fi, status=%d\n",(int)WiFi.status());
      lastWiFiReport=millis();
    }
  }
  if(WiFi.status()==WL_CONNECTED){Serial.print("IP Address: ");Serial.println(WiFi.localIP());}
  else Serial.println("Wi-Fi unavailable; retrying in loop");
  const char* controlHeaders[]={"X-Jerry-Control"};
  server.collectHeaders(controlHeaders,1);
  server.on("/forward",HTTP_GET,moveForward);server.on("/backward",HTTP_GET,moveBackward);
  server.on("/left",HTTP_GET,turnLeft);server.on("/right",HTTP_GET,turnRight);
  server.on("/stop",HTTP_GET,stop);server.on("/getSensorData",HTTP_GET,getSensorData);
  server.on("/distances",HTTP_GET,getDistances);
  server.on("/setSpeed1",HTTP_GET,setSpeed1);server.on("/setSpeed2",HTTP_GET,setSpeed2);
  server.on("/",handleRoot);server.begin();
  lastTime=lastSensorReadTime=millis();
}
void loop(){
  static uint32_t lastWiFiRetryMs=0;
  if(WiFi.status()!=WL_CONNECTED && uint32_t(millis()-lastWiFiRetryMs)>=WIFI_RETRY_MS){
    lastWiFiRetryMs=millis();WiFi.reconnect();
  }
  server.handleClient();
  if(millis()-lastSensorReadTime>=IMU_INTERVAL_MS){
    updateSensorData();lastSensorReadTime=millis();
  }
  delay(1);
}

// Small static page; control requests are never queued behind overlapping polls.
void handleRoot(){
  server.sendHeader("Cache-Control","no-store");
  server.sendHeader("Content-Encoding","gzip");
  server.send_P(200,PSTR("text/html"),(PGM_P)DASHBOARD_GZIP,sizeof(DASHBOARD_GZIP));
}

// Only well-formed ordered movement requests may change motor state.
bool acceptUiMotionSequence(){
  // A custom header forces cross-origin browser requests through CORS preflight.
  if(!motorMutex || server.header("X-Jerry-Control")!="1" || !server.hasArg("seq"))return false;
  String value=server.arg("seq");
  if(value.isEmpty())return false;
  for(size_t i=0;i<value.length();++i)if(value[i]<'0' || value[i]>'9')return false;
  char* end=nullptr;
  errno=0;
  uint64_t seq=strtoull(value.c_str(),&end,10);
  if(errno==ERANGE || !end || *end || seq==0)return false;
  xSemaphoreTake(motorMutex,portMAX_DELAY);
  bool accepted=seq>lastUiCommandSeq;
  if(accepted)lastUiCommandSeq=seq;
  xSemaphoreGive(motorMutex);
  return accepted;
}
void sendMotion(MotionState motion,const char* name){
  if(!acceptUiMotionSequence()){
    server.send(409,"text/plain","Missing, invalid or stale movement sequence");return;
  }
  unsigned long leaseMs=DEFAULT_MOTION_LEASE_MS;
  if(server.hasArg("duration_ms"))leaseMs=constrain(server.arg("duration_ms").toInt(),100L,5000L);
  if(!startMotion(motion,leaseMs)){
    server.send(409,"text/plain","Movement blocked: front IR detects an object, IR is unconfigured, or motor guard is unavailable.");return;
  }
  server.send(200,"text/plain",name);
}
void moveForward(){sendMotion(FORWARD,"Moving Forward");}
void moveBackward(){sendMotion(BACKWARD,"Moving Backward");}
void turnLeft(){sendMotion(TURN_LEFT,"Turning Left");}
void turnRight(){sendMotion(TURN_RIGHT,"Turning Right");}
void stop(){
  if(motorMutex)xSemaphoreTake(motorMutex,portMAX_DELAY);
  // STOP is always safe, including a delayed request from another client.
  // A newer ordered movement request is required before motion can resume.
  if(server.hasArg("seq")){
    String value=server.arg("seq");
    bool digits=!value.isEmpty();
    for(size_t i=0;i<value.length();++i)digits &= value[i]>='0' && value[i]<='9';
    if(digits){
      errno=0;
      uint64_t seq=strtoull(value.c_str(),nullptr,10);
      if(errno!=ERANGE && seq>lastUiCommandSeq)lastUiCommandSeq=seq;
    }
  }
  stopMotorOutputs();
  sensorData.emergencyStopTriggered=false;
  if(motorMutex)xSemaphoreGive(motorMutex);
  server.send(200,"text/plain","Car Stopped");
}
void setSpeed1(){
  if(server.header("X-Jerry-Control")!="1"){
    server.send(403,"text/plain","Control header required");return;
  }
  if(server.hasArg("speed")){
    int value=constrain(server.arg("speed").toInt(),0,255);
    if(motorMutex)xSemaphoreTake(motorMutex,portMAX_DELAY);
    speed1=value;
    if(motorMutex)xSemaphoreGive(motorMutex);
  }
  server.send(200,"text/plain","Speed1 set to "+String(speed1));
}
void setSpeed2(){
  if(server.header("X-Jerry-Control")!="1"){
    server.send(403,"text/plain","Control header required");return;
  }
  if(server.hasArg("speed")){
    int value=constrain(server.arg("speed").toInt(),0,255);
    if(motorMutex)xSemaphoreTake(motorMutex,portMAX_DELAY);
    speed2=value;
    if(motorMutex)xSemaphoreGive(motorMutex);
  }
  server.send(200,"text/plain","Speed2 set to "+String(speed2));
}
void snapshotDistances(SonarState& front,SonarState& back,const char*& frontStatus,const char*& backStatus){
  frontStatus=backStatus="unavailable";
  if(!telemetryMutex || xSemaphoreTake(telemetryMutex,pdMS_TO_TICKS(5))!=pdTRUE)return;
  front=sonar[0];back=sonar[1];frontStatus=echoStatus[0];backStatus=echoStatus[1];
  xSemaphoreGive(telemetryMutex);
}
void distanceJson(char* out,size_t size,const SonarState& s,const char* status,uint32_t now){
  bool valid=distanceFresh(s,now);
  char raw[24]="null",filtered[24]="null",age[24]="null";
  if(valid){snprintf(raw,sizeof(raw),"%.2f",s.rawCm);snprintf(filtered,sizeof(filtered),"%.2f",s.displayCm);}
  if(s.samples)snprintf(age,sizeof(age),"%lu",(unsigned long)uint32_t(now-s.lastSampleMs));
  if(s.samples && uint32_t(now-s.lastSampleMs)>MAX_DISTANCE_AGE_MS)status="stale";
  snprintf(out,size,"{\"distance_cm\":%s,\"raw_cm\":%s,\"valid\":%s,\"sample_age_ms\":%s,\"sample_time_ms\":%lu,\"samples\":%lu,\"filter_samples\":%u,\"status\":\"%s\"}",
    filtered,raw,valid?"true":"false",age,(unsigned long)s.lastSampleMs,(unsigned long)s.samples,s.count,status);
}
void getDistances(){
  SonarState front,back;const char *frontStatus,*backStatus;
  snapshotDistances(front,back,frontStatus,backStatus);
  uint32_t now=millis();char frontJson[384],backJson[384],json[896];
  distanceJson(frontJson,sizeof(frontJson),front,frontStatus,now);
  distanceJson(backJson,sizeof(backJson),back,backStatus,now);
  snprintf(json,sizeof(json),"{\"units\":\"cm\",\"uptime_ms\":%lu,\"front\":%s,\"rear\":%s}",(unsigned long)now,frontJson,backJson);
  server.sendHeader("Cache-Control","no-store");server.send(200,"application/json",json);
}
void getSensorData(){
  SonarState front,back;SensorData readings;MotionState motion;int core;FrontIrState ir;
  const char *frontStatus,*backStatus;
  snapshotDistances(front,back,frontStatus,backStatus);
  if(motorMutex)xSemaphoreTake(motorMutex,portMAX_DELAY);
  readings=sensorData;ir=frontIr;
  motion=currentMotion;core=safetyCore;
  if(motorMutex)xSemaphoreGive(motorMutex);
  uint32_t now=millis();
  bool frontUnsafe=obstacleFor(FORWARD,ir);
  bool backUnsafe=false;
  if(!distanceFresh(front,now)){front.displayCm=-1;front.rawCm=-1;}
  if(!distanceFresh(back,now)){back.displayCm=-1;back.rawCm=-1;}
  String json="{\"ldrValue\":"+String(readings.ldrValue);
  json+=",\"frontDist\":"+(front.displayCm>0?String(front.displayCm,1):String("null"));
  json+=",\"backDist\":"+(back.displayCm>0?String(back.displayCm,1):String("null"));
  json+=",\"frontRawDist\":"+(front.rawCm>0?String(front.rawCm,1):String("null"));
  json+=",\"backRawDist\":"+(back.rawCm>0?String(back.rawCm,1):String("null"));
  json+=",\"frontEchoUs\":"+String(front.echoUs);
  json+=",\"backEchoUs\":"+String(back.echoUs);
  json+=",\"frontEchoIdleHigh\":"+String(front.idleHigh?"true":"false");
  json+=",\"backEchoIdleHigh\":"+String(back.idleHigh?"true":"false");
  json+=",\"frontBlocked\":"+String(frontUnsafe?"true":"false");
  json+=",\"backBlocked\":"+String(backUnsafe?"true":"false");
  json+=",\"firmware\":\"jerry-ir-safety-1\"";
  json+=",\"frontEchoStatus\":\""+String(frontStatus)+"\"";
  json+=",\"backEchoStatus\":\""+String(backStatus)+"\"";
  json+=",\"frontSamples\":"+String(front.samples);
  json+=",\"backSamples\":"+String(back.samples);
  json+=",\"rearTrigPin\":"+String(backTrig)+",\"rearEchoPin\":"+String(backEcho);
  json+=",\"frontIrConfigured\":"+String(FRONT_IR_CONFIGURED?"true":"false");
  json+=",\"frontIrDetected\":"+String(ir.detected?"true":"false");
  json+=",\"frontIrPin\":"+String(FRONT_IR_PIN);
  json+=",\"motorFault\":"+String(motorFault.load()?"true":"false");
  json+=",\"safetyCore\":"+String(core);
  json+=",\"wifiRssiDbm\":"+String(WiFi.RSSI());
  json+=",\"frontSampleGapMs\":"+String(front.sampleGapMs);
  json+=",\"backSampleGapMs\":"+String(back.sampleGapMs);
  json+=",\"emergencyStop\":"+String(readings.emergencyStopTriggered?"true":"false");
  json+=",\"safetyTaskReady\":"+String(readings.safetyTaskReady?"true":"false");
  json+=",\"motion\":"+String((int)motion);
  json+=",\"pitch\":"+String(readings.pitch,2);
  json+=",\"roll\":"+String(readings.roll,2);
  json+=",\"yaw\":"+String(readings.yaw,2)+"}";
  server.sendHeader("Cache-Control","no-store");
  server.send(200,"application/json",json);
}
