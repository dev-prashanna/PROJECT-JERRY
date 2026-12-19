// Adapted from /home/prashanna/Downloads/robot.ino; original web controls.
#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <math.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/semphr.h>
#include "secrets.h"

const int motor1Pin1=18,motor1Pin2=19,motor2Pin1=21,motor2Pin2=22;
const int ena=5,enb=23;
const uint8_t trigPins[2]={4,15},echoPins[2]={34,32};
constexpr float MAX_DISTANCE_CM=400.0f,OBSTACLE_STOP_CM=13.0f;
constexpr uint32_t OBSTACLE_PING_INTERVAL_MS=65;
constexpr uint32_t MAX_ECHO_TIME_US=25000UL;
SemaphoreHandle_t motorMutex=nullptr;
bool obstacleBlocked[2]={false,false},sensorTaskReady=false;
char motorAction='S';
uint32_t motorLeaseStart=0,motorLeaseMs=0;
int speed1=200,speed2=200;
float rawDistances[2]={-1,-1},filteredDistances[2]={-1,-1};
unsigned long echoDurationsUs[2]={0,0};
uint32_t sensorSampleCounts[2]={0,0};
unsigned int nextSensor=0;
WebServer server(80);
void handleRoot();void moveForward();void moveBackward();void turnLeft();void turnRight();
void stop();void setSpeed1();void setSpeed2();void getSensorData();void checkObstacleAndStop();
void obstacleTask(void*);
// All motor writes, including the independent sonar stop, share this short lock.
// Never hold it across a network operation or an echo wait.
void stopMotorOutputs(){
  analogWrite(ena,0);analogWrite(enb,0);
  digitalWrite(motor1Pin1,LOW);digitalWrite(motor1Pin2,LOW);
  digitalWrite(motor2Pin1,LOW);digitalWrite(motor2Pin2,LOW);
  motorAction='S';motorLeaseMs=0;
}
void stopMotors(){
  if(motorMutex)xSemaphoreTake(motorMutex,portMAX_DELAY);
  stopMotorOutputs();
  if(motorMutex)xSemaphoreGive(motorMutex);
}
bool actionBlockedByObstacle(char action){
  if(action=='F')return obstacleBlocked[0];
  if(action=='B')return obstacleBlocked[1];
  // A single obstacle permits pivoting away; only a boxed-in rover blocks turns.
  return obstacleBlocked[0]&&obstacleBlocked[1];
}
bool tryStartMotors(char action,uint32_t leaseMs=0){
  if(!motorMutex)return false;
  xSemaphoreTake(motorMutex,portMAX_DELAY);
  if(!sensorTaskReady||actionBlockedByObstacle(action)){
    stopMotorOutputs();xSemaphoreGive(motorMutex);return false;
  }
  // Change polarity with both enables off, then apply configured PWM.
  analogWrite(ena,0);analogWrite(enb,0);
  bool aForward=action=='F'||action=='R',bForward=action=='F'||action=='L';
  digitalWrite(motor1Pin1,aForward?HIGH:LOW);digitalWrite(motor1Pin2,aForward?LOW:HIGH);
  digitalWrite(motor2Pin1,bForward?HIGH:LOW);digitalWrite(motor2Pin2,bForward?LOW:HIGH);
  motorLeaseStart=millis();motorLeaseMs=leaseMs;
  motorAction=action;analogWrite(ena,speed1);analogWrite(enb,speed2);
  xSemaphoreGive(motorMutex);return true;
}
class Kalman {
  public:
    Kalman(float q = 0.125, float r = 4, float p = 1, float initial_value = 0) {
      this->q = q;
      this->r = r;
      this->p = p;
      this->x = initial_value;
    }

    float filter(float measurement) {
      // prediction update
      p = p + q;

      // measurement update
      float k = p / (p + r);
      x = x + k * (measurement - x);
      p = (1 - k) * p;

      return x;
    }

  private:
    float q; // process noise covariance
    float r; // measurement noise covariance
    float p; // estimation error covariance
    float x; // value
};
Kalman distanceFilters[2];
void setup(){
  // Initialize stopped outputs before networking; never move during startup.
  for(int pin:{ena,enb,motor1Pin1,motor1Pin2,motor2Pin1,motor2Pin2}){
    digitalWrite(pin,LOW);pinMode(pin,OUTPUT);
  }
  motorMutex=xSemaphoreCreateMutex();
  stopMotors();Serial.begin(115200);
  for(unsigned int i=0;i<2;++i){digitalWrite(trigPins[i],LOW);pinMode(trigPins[i],OUTPUT);pinMode(echoPins[i],INPUT);}
  if(!motorMutex||xTaskCreatePinnedToCore(obstacleTask,"sonar-safety",4096,nullptr,4,nullptr,1)!=pdPASS)
    Serial.println("Sonar safety task unavailable; motor commands blocked");
  Serial.println("robot.ino adapted for installed motors and two HC-SR04 sensors; stopped");
  Serial.printf("Connecting to WiFi: %s\n",ssid);
  WiFi.begin(ssid,password);
  while(WiFi.status()!=WL_CONNECTED){delay(100);}
  Serial.println("Connected to WiFi");Serial.print("IP Address: ");Serial.println(WiFi.localIP());
  server.on("/forward",HTTP_GET,moveForward);server.on("/backward",HTTP_GET,moveBackward);
  server.on("/left",HTTP_GET,turnLeft);server.on("/right",HTTP_GET,turnRight);
  server.on("/stop",HTTP_GET,stop);server.on("/getSensorData",HTTP_GET,getSensorData);
  server.on("/setSpeed1",HTTP_GET,setSpeed1);server.on("/setSpeed2",HTTP_GET,setSpeed2);
  server.on("/",HTTP_GET,handleRoot);server.begin();
}
void loop(){server.handleClient();delay(1);}
void handleRoot() {
  server.send(200, "text/html", R"rawliteral(
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NATERIDA</title>
    <style>
        body {
            margin: 0;
            padding: 0;
            font-family: 'Courier New', monospace;
            background-color: #000;
            background-image: linear-gradient(to right, rgba(255, 0, 0, 0.2), rgba(0, 255, 0, 0.2), rgba(0, 0, 255, 0.2));
            background-size: 200% 200%;
            animation: gradientAnimation 8s ease infinite;
            color: #fff;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: flex-start;
            height: 100vh;
            overflow-y: auto;
            text-shadow: 0 0 20px rgba(255, 255, 255, 0.8);
        }

        @keyframes gradientAnimation {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        .header {
            display: flex;
            align-items: center;
            margin: 20px 0;
            flex-direction: column;
        }

        h1 {
            font-size: 3em;
            animation: flicker 1s infinite;
            margin: 0;
            color: #00ff00;
        }

        @keyframes flicker {
            0% { opacity: 1; }
            50% { opacity: 0.7; }
            100% { opacity: 1; }
        }

        .footer {
            font-size: 1em;
            animation: hackerEffect 1s infinite;
            color: #00ffff;
        }

        @keyframes hackerEffect {
            0%, 100% { opacity: 0.8; }
            50% { opacity: 1; }
        }

        .button {
            background-color: rgba(0, 0, 0, 0.8);
            border: 2px solid #00ff00;
            color: #00ff00;
            padding: 15px 25px;
            margin: 5px;
            transition: background-color 0.4s, transform 0.4s, box-shadow 0.4s;
            cursor: pointer;
            border-radius: 12px;
            box-shadow: 0 0 15px #00ff00, 0 0 30px #00ff00, 0 0 45px #00ff00;
            font-size: 1.5em;
            min-width: 100px;
            animation: pulse 1s infinite alternate;
        }

        @keyframes pulse {
            0% { transform: scale(1); }
            100% { transform: scale(1.1); }
        }

        .button:hover {
            background-color: rgba(0, 255, 0, 0.5);
            transform: scale(1.1);
            box-shadow: 0 0 25px #00ff00, 0 0 50px #00ff00, 0 0 75px #00ff00;
        }

        .control-container {
            border: 2px solid #00ff00;
            padding: 20px;
            border-radius: 12px;
            margin: 10px;
            text-align: center;
            width: 90%;
            background-color: rgba(0, 0, 0, 0.6);
            box-shadow: 0 0 20px #00ff00;
        }

        #cube-container {
            margin: 10px;
            border: 2px solid #00ff00;
            padding: 20px;
            border-radius: 12px;
            display: flex;
            flex-direction: column;
            align-items: center;
            width: 90%;
            background-color: rgba(0, 0, 0, 0.6);
            box-shadow: 0 0 20px #00ff00;
        }

        #cube {
            width: 80px;
            height: 80px;
            background: rgba(255, 165, 0, 0.7);
            position: relative;
            transform-style: preserve-3d;
            transition: transform 0.1s;
            box-shadow: 0 0 20px rgba(255, 165, 0, 0.7);
        }

        .face {
            position: absolute;
            width: 80px;
            height: 80px;
            background: rgba(255, 0, 0, 0.7);
            border: 1px solid #fff;
        }

        .front { transform: translateZ(40px); }
        .back { transform: rotateY(180deg) translateZ(40px); }
        .left { transform: rotateY(-90deg) translateZ(40px); }
        .right { transform: rotateY(90deg) translateZ(40px); }
        .top { transform: rotateX(90deg) translateZ(40px); }
        .bottom { transform: rotateX(-90deg) translateZ(40px); }

        #angles { margin-top: 10px; font-size: 1.2em; color: #00ff00; }
        #sensor-data { margin-top: 10px; font-size: 1em; text-align: center; color: #00ff00; width: 90%; }
        .sensor-title { font-weight: bold; margin-bottom: 10px; animation: fadeIn 1s; }

        @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }

        .sensor-table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 10px;
        }

        .sensor-table th, .sensor-table td {
            border: 2px solid #00ff00;
            padding: 10px;
            text-align: center;
            background-color: rgba(0, 255, 0, 0.2);
        }

        footer { position: absolute; bottom: 10px; }

        .direction-buttons {
            display: flex;
            flex-direction: column;
            align-items: center;
            width: 100%;
        }

        .direction-buttons .button-row {
            display: flex;
            justify-content: center;
            flex-direction: row;
        }

        @media (max-width: 600px) {
            h1 { font-size: 2.5em; }
            .button { font-size: 1em; }
            #angles { font-size: 1em; }
        }
        #speed-inputs{
           border: 2px solid #00ff00;
            padding: 20px;
            border-radius: 12px;
            margin: 10px;
            text-align: center;
            width: 90%;
            background-color: rgba(0, 0, 0, 0.6);
            box-shadow: 0 0 20px #00ff00;
        }
        #morse-code{
            border: 2px solid #00ff00;
            padding: 20px;
            border-radius: 12px;
            margin: 10px;
            text-align: center;
            width: 90%;
            background-color: rgba(0, 0, 0, 0.6);
            box-shadow: 0 0 20px #00ff00;
        }
    </style>
    <script>
        const cm=value=>typeof value==='number'?value.toFixed(1)+' cm':'No echo';
        async function pollSensors(){
            try{const response=await fetch('/getSensorData',{cache:'no-store'});const data=await response.json();
                document.getElementById('front').innerText=cm(data.front_cm);
                document.getElementById('rear').innerText=cm(data.rear_cm);
                document.getElementById('wifi').innerText='Wi-Fi: '+data.ip+' ('+data.rssi_dbm+' dBm)';
            }catch(error){document.getElementById('wifi').innerText='ESP32 unreachable';}
            setTimeout(pollSensors,1000);
        }
        addEventListener('DOMContentLoaded',pollSensors);
        async function sendCommand(path){
            try{const response=await fetch(path,{cache:'no-store'});if(!response.ok)throw Error(await response.text());
                document.getElementById('command-status').innerText=await response.text();
            }catch(error){document.getElementById('command-status').innerText='Request failed: '+error.message;}
        }
        function setMotorSpeed(motor,speed){return sendCommand('/setSpeed'+motor+'?speed='+speed);}
        function moveRobot(direction){return sendCommand('/'+direction);}
    </script>
</head>
<body>
    <div class='header'>
        <h1>NATERIDA</h1>
        <div class='footer'>Developed by TIWARI</div>
    </div>
    <div id='sensor-data'>
        <div class='sensor-title'>Sensor Values</div>
        <p id="wifi">Connecting to ESP32…</p>
        <table class='sensor-table'>
            <tr><th>Front distance</th><th>Rear distance</th></tr>
            <tr><td id="front">—</td><td id="rear">—</td></tr>
        </table>
    </div>
    <div class='control-container'>
        <h2>Direction Control</h2>
        <div class='direction-buttons'>
            <div class='button-row'>
                <button class='button' onclick="moveRobot('backward')">↓</button>
            </div>
            <div class='button-row'>
                <button class='button' onclick="moveRobot('left')">←</button>
                <div style='width: 30px;'></div>
                <button class='button' onclick="moveRobot('stop')">Stop</button>
                <div style='width: 30px;'></div>
                <button class='button' onclick="moveRobot('right')">→</button>
            </div>
            <div class='button-row'>
                <button class='button' onclick="moveRobot('forward')">↑</button>
            </div>
        </div>
    </div>
     <div id="speed-inputs">
        <h2>Motor Speed Control</h2>
        <form onsubmit="event.preventDefault(); setMotorSpeed(1, document.getElementById('speed1').value); setMotorSpeed(2, document.getElementById('speed2').value);">
            <label for="speed1">Motor 1 Speed: </label>
            <input type="number" id="speed1" min="0" max="255" value="200">
            <label for="speed2">Motor 2 Speed: </label>
            <input type="number" id="speed2" min="0" max="255" value="200">
            <input type="submit" value="Set Speed">
        </form>
    </div>
    <p id="command-status">Stopped. Click a direction to drive; click Stop to stop.</p>
</body>
</html>
)rawliteral");
}

// Control motor functions
void moveForward() {
  if(!tryStartMotors('F',constrain(server.arg("duration_ms").toInt(),0L,5000L))){
    server.send(409,"text/plain","Stopped: front obstacle at 13 cm or closer, or sensor task unavailable");return;
  }
  server.send(200,"text/html","<h1>Moving Forward</h1><a href=\"/stop\">Stop</a>");
}

void moveBackward() {
  if(!tryStartMotors('B',constrain(server.arg("duration_ms").toInt(),0L,5000L))){
    server.send(409,"text/plain","Stopped: rear obstacle at 13 cm or closer, or sensor task unavailable");return;
  }
  server.send(200,"text/html","<h1>Moving Backward</h1><a href=\"/stop\">Stop</a>");
}

void turnLeft() {
  if(!tryStartMotors('L',constrain(server.arg("duration_ms").toInt(),0L,5000L))){
    server.send(409,"text/plain","Stopped: both zones blocked at 13 cm or closer, or sensor task unavailable");return;
  }
  server.send(200,"text/html","<h1>Turning Left</h1><a href=\"/stop\">Stop</a>");
}

void turnRight() {
  if(!tryStartMotors('R',constrain(server.arg("duration_ms").toInt(),0L,5000L))){
    server.send(409,"text/plain","Stopped: both zones blocked at 13 cm or closer, or sensor task unavailable");return;
  }
  server.send(200,"text/html","<h1>Turning Right</h1><a href=\"/stop\">Stop</a>");
}

void stop() {
  stopMotors();
  server.send(200,"text/plain","Stopped");
}
void setSpeed1() {
    if (server.hasArg("speed")) {
        speed1 = constrain(server.arg("speed").toInt(),0L,255L);
    }
    server.send(200, "text/plain", "Speed1 set to " + String(speed1));
}

void setSpeed2() {
    if (server.hasArg("speed")) {
        speed2 = constrain(server.arg("speed").toInt(),0L,255L);
    }
    server.send(200, "text/plain", "Speed2 set to " + String(speed2));
}
float pingSensorFast(unsigned int index,unsigned long& durationUs){
  digitalWrite(trigPins[index],LOW);delayMicroseconds(2);
  digitalWrite(trigPins[index],HIGH);delayMicroseconds(10);digitalWrite(trigPins[index],LOW);
  durationUs=pulseIn(echoPins[index],HIGH,MAX_ECHO_TIME_US);
  float distance=durationUs*0.0343f/2.0f;
  return durationUs==0||distance>MAX_DISTANCE_CM?-1.0f:distance;
}
void checkObstacleAndStop(){
  unsigned int index=nextSensor;nextSensor=1-nextSensor;
  unsigned long durationUs=0;
  float distance=pingSensorFast(index,durationUs);
  xSemaphoreTake(motorMutex,portMAX_DELAY);
  rawDistances[index]=distance;
  echoDurationsUs[index]=durationUs;++sensorSampleCounts[index];
  // Unknown echoes cannot clear a previously detected obstacle.
  if(distance>0)obstacleBlocked[index]=distance<=OBSTACLE_STOP_CM;
  if(actionBlockedByObstacle(motorAction)||(motorLeaseMs&&millis()-motorLeaseStart>=motorLeaseMs))stopMotorOutputs();
  xSemaphoreGive(motorMutex);
  // Telemetry filtering runs only AFTER the direct raw-distance cutoff.
  float filtered=distance>0?distanceFilters[index].filter(distance):-1;
  xSemaphoreTake(motorMutex,portMAX_DELAY);
  filteredDistances[index]=filtered;
  xSemaphoreGive(motorMutex);
}
void obstacleTask(void*){
  xSemaphoreTake(motorMutex,portMAX_DELAY);sensorTaskReady=true;xSemaphoreGive(motorMutex);
  TickType_t nextWake=xTaskGetTickCount();
  for(;;){
    checkObstacleAndStop();
    vTaskDelayUntil(&nextWake,pdMS_TO_TICKS(OBSTACLE_PING_INTERVAL_MS));
  }
}
void getSensorData(){
  float raw[2],filtered[2];unsigned long echoUs[2];uint32_t samples[2];bool blocked[2],ready;char action;
  if(motorMutex)xSemaphoreTake(motorMutex,portMAX_DELAY);
  for(unsigned int i=0;i<2;++i){raw[i]=rawDistances[i];filtered[i]=filteredDistances[i];echoUs[i]=echoDurationsUs[i];samples[i]=sensorSampleCounts[i];blocked[i]=obstacleBlocked[i];}
  ready=sensorTaskReady;action=motorAction;
  if(motorMutex)xSemaphoreGive(motorMutex);
  String body="{\"front_cm\":"+(raw[0]>0?String(raw[0],2):String("null"));
  body+=",\"rear_cm\":"+(raw[1]>0?String(raw[1],2):String("null"));
  body+=",\"front_filtered_cm\":"+(filtered[0]>0?String(filtered[0],2):String("null"));
  body+=",\"rear_filtered_cm\":"+(filtered[1]>0?String(filtered[1],2):String("null"));
  body+=",\"ip\":\""+WiFi.localIP().toString()+"\",\"rssi_dbm\":"+String(WiFi.RSSI());
  body+=",\"uptime_ms\":"+String(millis())+",\"speed1\":"+String(speed1)+",\"speed2\":"+String(speed2);
  body+=",\"obstacle_stop_cm\":"+String(OBSTACLE_STOP_CM,1)+",\"sensor_task_ready\":"+(ready?"true":"false");
  body+=",\"front_obstacle\":"+String(blocked[0]?"true":"false")+",\"rear_obstacle\":"+String(blocked[1]?"true":"false");
  body+=",\"front_echo_gpio\":"+String(echoPins[0])+",\"rear_echo_gpio\":"+String(echoPins[1]);
  body+=",\"front_echo_us\":"+String(echoUs[0])+",\"rear_echo_us\":"+String(echoUs[1]);
  body+=",\"front_samples\":"+String(samples[0])+",\"rear_samples\":"+String(samples[1]);
  body+=",\"motion_lease_supported\":true";
  body+=",\"motor_action\":\""+String(action)+"\"}";
  server.sendHeader("Cache-Control","no-store");server.send(200,"application/json",body);
}
