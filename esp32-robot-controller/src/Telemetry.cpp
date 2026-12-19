#include <Arduino.h>
#include <WiFi.h>
#include <esp_system.h>
#include <ESPmDNS.h>
#include <esp_http_server.h>
#include <lwip/sockets.h>
#include <lwip/tcp.h>
#include <lwip/netif.h>
#include <lwip/tcpip.h>
#include <tcpip_adapter.h>
#include "Telemetry.h"
#include "secrets.h"
#include "DashboardHtml.h"

namespace {
struct Measurements {
  uint32_t motorTime=0;
  bool armed=false;
  RangeState ranges[2];
  uint32_t wifiDisconnects=0,wifiConnections=0;
  unsigned int wifiLastReason=0;
  char action='S'; unsigned int pwm=0,pwmA=0,pwmB=0;
  const char* reason="startup_disarmed";
} latest;
portMUX_TYPE telemetryMux=portMUX_INITIALIZER_UNLOCKED;
httpd_handle_t web=nullptr,controlWeb=nullptr;
bool mdnsUp=false;
bool smallMtuQueued=false;
char networkAddress[16]={};
WirelessRequest motorRequest;
WirelessReply motorReply;
bool motorPending=false;
uint32_t motorRequestId=0;

Measurements snapshot(){portENTER_CRITICAL(&telemetryMux);Measurements result=latest;portEXIT_CRITICAL(&telemetryMux);return result;}
String boolean(bool value){return value?"true":"false";}
String number(float value,bool valid=true){return valid&&std::isfinite(value)?String(value,4):String("null");}
String age(uint32_t now,uint32_t updated,bool valid){return valid?String(uint32_t(now-updated)):String("null");}
String rangeJson(const RangeState& r,uint32_t now){
  bool fresh=r.valid&&uint32_t(now-r.updated)<=RobotSafety::SENSOR_STALE_MS;
  return "{\"valid\":"+boolean(fresh)+",\"raw_cm\":"+number(r.raw,fresh)+",\"filtered_cm\":"+number(r.filtered,fresh&&r.ready)
    +",\"age_ms\":"+age(now,r.updated,r.attempts>0)+",\"ready\":"+boolean(fresh&&r.ready)
    +",\"valid_streak\":"+String(r.validStreak)+",\"attempts\":"+String(r.attempts)+",\"invalid_count\":"+String(r.invalidCount)+",\"fault\":\""+r.fault+"\"}";
}
String armBlocker(const Measurements& s,uint32_t now){
  if(uint32_t(now-s.motorTime)>250)return "motor_loop_stale";
  RobotSafety policy;policy.ranges[0]=s.ranges[0];policy.ranges[1]=s.ranges[1];policy.action=s.action;
  return policy.armBlocker(now);
}
String wifiJson(const Measurements& s){
  return "{\"connected\":"+boolean(WiFi.status()==WL_CONNECTED)+",\"ip\":\""+WiFi.localIP().toString()
    +"\",\"rssi_dbm\":"+String(WiFi.status()==WL_CONNECTED?WiFi.RSSI():0)+",\"disconnects\":"+String(s.wifiDisconnects)
    +",\"connections\":"+String(s.wifiConnections)+",\"last_disconnect_reason\":"+String(s.wifiLastReason)+"}";
}
String controlStatusJson(){
  Measurements s=snapshot();uint32_t now=millis();
  String out="{\"schema_version\":1,\"control_port\":81,\"uptime_ms\":"+String(now)+",\"reset_reason\":"+String(esp_reset_reason());
  out+=",\"wifi\":"+wifiJson(s)+",\"arm_blocker\":\""+armBlocker(s,now)+"\",\"sensors\":{\"ultrasonic\":{\"front\":"+rangeJson(s.ranges[0],now)+",\"back\":"+rangeJson(s.ranges[1],now)+"}}";
  out+=",\"motor\":{\"valid\":"+boolean(uint32_t(now-s.motorTime)<=250)+",\"armed\":"+boolean(s.armed)+",\"action\":\""+String(s.action)+"\",\"pwm\":"+String(s.pwm)+",\"pwm_a\":"+String(s.pwmA)+",\"pwm_b\":"+String(s.pwmB)+",\"reason\":\""+s.reason+"\",\"stop_cm\":4,\"watchdog_ms\":400}}";
  return out;
}
String telemetryJson(){
  Measurements s=snapshot();uint32_t now=millis();
  bool motorFresh=uint32_t(now-s.motorTime)<250;
  String out;out.reserve(1200);
  out="{\"schema_version\":1,\"control_port\":81,\"device\":\"jerry-esp32\",\"uptime_ms\":"+String(now);
  out+=",\"wifi\":"+wifiJson(s)+",\"arm_blocker\":\""+armBlocker(s,now)+"\"";
  out+=",\"sensors\":{\"ldr\":{\"enabled\":false,\"valid\":false,\"raw_adc\":null,\"error\":\"disabled\"}";
  out+=",\"dht\":{\"enabled\":false,\"valid\":false,\"temperature_c\":null,\"humidity_pct\":null,\"error\":\"disabled\"}";
  out+=",\"mpu6050\":{\"enabled\":false,\"valid\":false,\"error\":\"disabled\"}";
  out+=",\"ultrasonic\":{\"front\":"+rangeJson(s.ranges[0],now)+",\"back\":"+rangeJson(s.ranges[1],now)+"}}";
  out+=",\"motor\":{\"valid\":"+boolean(motorFresh)+",\"armed\":"+boolean(s.armed)+",\"action\":\""+String(s.action)+"\",\"pwm\":"+String(s.pwm)+",\"pwm_a\":"+String(s.pwmA)+",\"pwm_b\":"+String(s.pwmB)+",\"reason\":\""+s.reason+"\",\"stop_cm\":4,\"watchdog_ms\":400}}";
  return out;
}
esp_err_t jsonReply(httpd_req_t* request,const String& body,const char* status="200 OK"){
  httpd_resp_set_status(request,status);httpd_resp_set_type(request,"application/json");
  httpd_resp_set_hdr(request,"Cache-Control","no-store");
  return httpd_resp_send(request,body.c_str(),body.length());
}
esp_err_t api(httpd_req_t* req){return jsonReply(req,telemetryJson());}
bool controlCors(httpd_req_t* req){
  // Only the dedicated control HTTP task uses this buffer. Header values must
  // survive until the response is sent, after this helper returns.
  static char origin[128];origin[0]=0;
  if(httpd_req_get_hdr_value_str(req,"Origin",origin,sizeof(origin))==ESP_OK){
    String local="http://"+WiFi.localIP().toString();
    if(local!=origin&&strcmp(origin,"http://jerry-esp32.local")!=0)return false;
    httpd_resp_set_hdr(req,"Access-Control-Allow-Origin",origin);
    httpd_resp_set_hdr(req,"Vary","Origin");
  }else if(httpd_req_get_hdr_value_len(req,"Origin")>0)return false;
  return true;
}
esp_err_t controlOptions(httpd_req_t* req){
  if(!controlCors(req))return jsonReply(req,"{\"error\":\"Origin not allowed\"}","403 Forbidden");
  httpd_resp_set_hdr(req,"Access-Control-Allow-Methods","GET, POST, OPTIONS");
  httpd_resp_set_hdr(req,"Access-Control-Allow-Headers","X-Jerry-Control, Content-Type");
  httpd_resp_set_hdr(req,"Access-Control-Max-Age","600");
  httpd_resp_set_status(req,"204 No Content");return httpd_resp_send(req,nullptr,0);
}
esp_err_t controlStatus(httpd_req_t* req){
  if(!controlCors(req))return jsonReply(req,"{\"error\":\"Origin not allowed\"}","403 Forbidden");
  return jsonReply(req,controlStatusJson());
}
esp_err_t legacyControl(httpd_req_t* req){
  return jsonReply(req,"{\"error\":\"Use the dedicated HTTP control server on port 81\"}","410 Gone");
}
esp_err_t disabledSensorFeature(httpd_req_t* req){
  return jsonReply(req,"{\"error\":\"This sensor is not used by the current firmware\"}","410 Gone");
}
String executeControl(WirelessRequest request,const char*& status){
  request.received=millis();
  portENTER_CRITICAL(&telemetryMux);
  request.id=++motorRequestId;if(!request.id)request.id=++motorRequestId;
  motorRequest=request;motorPending=true;
  portEXIT_CRITICAL(&telemetryMux);
  while(uint32_t(millis()-request.received)<150){
    portENTER_CRITICAL(&telemetryMux);WirelessReply reply=motorReply;portEXIT_CRITICAL(&telemetryMux);
    if(reply.id==request.id){
      String out="{\"ok\":"+boolean(reply.ok)+",\"armed\":"+boolean(reply.armed)+",\"action\":\""+String(reply.action)+"\",\"pwm\":"+String(reply.pwm);
      out+=",\"pwm_a\":"+String(reply.pwmA)+",\"pwm_b\":"+String(reply.pwmB)+",\"token\":"+String(reply.token)+",\"token_ttl_ms\":300,\"queue_ms\":"+String(reply.queueMs)+",\"arm_blocker\":\""+reply.armBlocker+"\",\"reason\":\""+reply.reason+"\"}";
      status=reply.ok?"200 OK":"409 Conflict";return out;
    }
    vTaskDelay(1);
  }
  status="503 Service Unavailable";return "{\"ok\":false,\"error\":\"Motor control loop unavailable\"}";
}
esp_err_t control(httpd_req_t* req){
  if(!controlCors(req))return jsonReply(req,"{\"error\":\"Origin not allowed\"}","403 Forbidden");
  char permission[8]={};
  if(httpd_req_get_hdr_value_str(req,"X-Jerry-Control",permission,sizeof(permission))!=ESP_OK||strcmp(permission,"1"))
    return jsonReply(req,"{\"error\":\"Missing control header\"}","403 Forbidden");
  if(req->content_len<=0||req->content_len>63)
    return jsonReply(req,"{\"error\":\"Invalid control command\"}","400 Bad Request");
  char body[64]={};int received=0;
  while(received<req->content_len){
    int n=httpd_req_recv(req,body+received,req->content_len-received);
    if(n<=0)return ESP_FAIL;received+=n;
  }
  WirelessRequest request;
  if(memchr(body,0,received)||!parseWireless(body,request))
    return jsonReply(req,"{\"error\":\"Expected PING, ARM, STOP or MOVE token F/B/L/R PWM\"}","400 Bad Request");
  const char* status="200 OK";
  String out=executeControl(request,status);
  return jsonReply(req,out,status);
}
esp_err_t socketControl(httpd_req_t* req){
  if(req->method==HTTP_GET){
    if(!controlCors(req)){jsonReply(req,"{\"error\":\"Origin not allowed\"}","403 Forbidden");return ESP_FAIL;}
    return ESP_OK;
  }
  httpd_ws_frame_t frame={};
  if(httpd_ws_recv_frame(req,&frame,0)!=ESP_OK||frame.type!=HTTPD_WS_TYPE_TEXT||!frame.final||frame.len<3||frame.len>80)return ESP_FAIL;
  char body[81]={};frame.payload=reinterpret_cast<uint8_t*>(body);
  if(httpd_ws_recv_frame(req,&frame,80)!=ESP_OK||memchr(body,0,frame.len))return ESP_FAIL;
  char* command=body;uint32_t id=0;
  while(*command>='0'&&*command<='9'){
    unsigned int digit=*command++-'0';
    if(id>UINT32_MAX/10||(id==UINT32_MAX/10&&digit>UINT32_MAX%10))return ESP_FAIL;
    id=id*10+digit;
  }
  if(!id||*command++!=' ')return ESP_FAIL;
  WirelessRequest request;
  if(!parseWireless(command,request))return ESP_FAIL;
  const char* status="200 OK";
  String out=executeControl(request,status);
  out.remove(0,1);out="{\"request_id\":"+String(id)+","+out;
  httpd_ws_frame_t reply={};reply.type=HTTPD_WS_TYPE_TEXT;
  reply.payload=reinterpret_cast<uint8_t*>(const_cast<char*>(out.c_str()));reply.len=out.length();
  return httpd_ws_send_frame(req,&reply);
}

esp_err_t home(httpd_req_t* req){
  httpd_resp_set_type(req,"text/html; charset=utf-8");httpd_resp_set_hdr(req,"Content-Encoding","gzip");
  httpd_resp_set_hdr(req,"Cache-Control","no-store");
  return httpd_resp_send(req,reinterpret_cast<const char*>(DASHBOARD_HTML),sizeof(DASHBOARD_HTML));
}
void startWeb(){
  if(web)return;
  httpd_config_t config=HTTPD_DEFAULT_CONFIG();config.server_port=80;config.core_id=0;config.stack_size=10000;
  config.max_uri_handlers=5;config.max_open_sockets=4;config.task_priority=3;
  config.lru_purge_enable=true;config.recv_wait_timeout=1;config.send_wait_timeout=5;
  config.open_fn=[](httpd_handle_t,int socket)->esp_err_t{
    int enabled=1;
    return setsockopt(socket,IPPROTO_TCP,TCP_NODELAY,&enabled,sizeof(enabled))==0?ESP_OK:ESP_FAIL;
  };
  if(httpd_start(&web,&config)!=ESP_OK){web=nullptr;return;}
  httpd_uri_t routes[]={
    {"/",HTTP_GET,home,nullptr}, {"/api/sensors",HTTP_GET,api,nullptr},
    {"/api/calibrate",HTTP_POST,disabledSensorFeature,nullptr},
    {"/api/config",HTTP_POST,disabledSensorFeature,nullptr},
    {"/api/control",HTTP_POST,legacyControl,nullptr}
  };
  for(auto& route:routes)if(httpd_register_uri_handler(web,&route)!=ESP_OK){httpd_stop(web);web=nullptr;return;}
}
void startControlWeb(){
  if(controlWeb)return;
  httpd_config_t config=HTTPD_DEFAULT_CONFIG();config.server_port=81;config.ctrl_port=32769;
  config.core_id=0;config.task_priority=6;config.stack_size=8192;
  config.max_uri_handlers=5;config.max_open_sockets=3;
  config.lru_purge_enable=true;config.recv_wait_timeout=1;config.send_wait_timeout=1;
  config.open_fn=[](httpd_handle_t,int socket)->esp_err_t{
    int enabled=1;return setsockopt(socket,IPPROTO_TCP,TCP_NODELAY,&enabled,sizeof(enabled))==0?ESP_OK:ESP_FAIL;
  };
  if(httpd_start(&controlWeb,&config)!=ESP_OK){controlWeb=nullptr;return;}
  httpd_uri_t routes[]={
    {"/api/control",HTTP_POST,control,nullptr},{"/api/status",HTTP_GET,controlStatus,nullptr},
    {"/api/control",HTTP_OPTIONS,controlOptions,nullptr},{"/api/status",HTTP_OPTIONS,controlOptions,nullptr}
  };
  httpd_uri_t socketRoute={};socketRoute.uri="/api/drive";socketRoute.method=HTTP_GET;
  socketRoute.handler=socketControl;socketRoute.is_websocket=true;
  if(httpd_register_uri_handler(controlWeb,&socketRoute)!=ESP_OK){httpd_stop(controlWeb);controlWeb=nullptr;return;}
  for(auto& route:routes)if(httpd_register_uri_handler(controlWeb,&route)!=ESP_OK){httpd_stop(controlWeb);controlWeb=nullptr;return;}
}
void setSmallMtu(void*){
  // IPv4's standard minimum MTU also limits the TCP MSS advertised to peers.
  // Apply on the TCP/IP thread so browsers and Python both avoid large packets.
  void* implementation=nullptr;
  if(tcpip_adapter_get_netif(TCPIP_ADAPTER_IF_STA,&implementation)==ESP_OK&&implementation)
    static_cast<struct netif*>(implementation)->mtu=576;
}
void sensorTask(void*){
  uint32_t lastWifi=millis(),lastReport=0;
  IPAddress reported;
  WiFi.persistent(false);WiFi.mode(WIFI_STA);WiFi.setHostname("jerry-esp32");WiFi.setAutoReconnect(true);WiFi.setSleep(false);
  Serial.printf("[wifi] connecting to \"%s\"; sensor readings are not required\n",WIFI_SSID);
  WiFi.begin(WIFI_SSID,WIFI_PASSWORD);
  for(;;){
    uint32_t now=millis();
    if(WiFi.status()==WL_CONNECTED){
      if(!smallMtuQueued)smallMtuQueued=tcpip_callback(setSmallMtu,nullptr)==ERR_OK;
      String ip=WiFi.localIP().toString();
      portENTER_CRITICAL(&telemetryMux);snprintf(networkAddress,sizeof(networkAddress),"%s",ip.c_str());portEXIT_CRITICAL(&telemetryMux);
      startControlWeb();startWeb();
      if(!mdnsUp&&web&&MDNS.begin("jerry-esp32")){MDNS.addService("http","tcp",80);mdnsUp=true;}
      if(WiFi.localIP()!=reported||uint32_t(now-lastReport)>=30000){
        reported=WiFi.localIP();lastReport=now;
        Serial.printf("[dashboard] http://%s/  [python] http://%s/api/sensors\n",reported.toString().c_str(),reported.toString().c_str());
      }
    }else {
      smallMtuQueued=false;
      portENTER_CRITICAL(&telemetryMux);networkAddress[0]=0;portEXIT_CRITICAL(&telemetryMux);
      if(mdnsUp){MDNS.end();mdnsUp=false;}
      if(uint32_t(now-lastWifi)>=30000){
        lastWifi=now;Serial.printf("[wifi] no connection after 30s (status=%d); retrying\n",int(WiFi.status()));
        WiFi.reconnect();
      }
    }
    vTaskDelay(pdMS_TO_TICKS(20));
  }
}

} // namespace

void publishTelemetrySafety(const RobotSafety& safety){
  static uint32_t last=0;uint32_t now=millis();if(now-last<10&&last!=0)return;last=now;
  portENTER_CRITICAL(&telemetryMux);
  latest.armed=safety.armed;latest.action=safety.action;latest.pwmA=safety.speed;latest.pwmB=safety.speedB;
  latest.pwm=safety.speed>safety.speedB?safety.speed:safety.speedB;latest.reason=safety.reason;latest.motorTime=now;
  latest.ranges[0]=safety.ranges[0];latest.ranges[1]=safety.ranges[1];
  portEXIT_CRITICAL(&telemetryMux);
}
void beginTelemetry(){
  WiFi.onEvent([](WiFiEvent_t event,WiFiEventInfo_t info){
    portENTER_CRITICAL(&telemetryMux);
    if(event==ARDUINO_EVENT_WIFI_STA_DISCONNECTED){++latest.wifiDisconnects;latest.wifiLastReason=info.wifi_sta_disconnected.reason;}
    else if(event==ARDUINO_EVENT_WIFI_STA_GOT_IP)++latest.wifiConnections;
    portEXIT_CRITICAL(&telemetryMux);
    if(event==ARDUINO_EVENT_WIFI_STA_DISCONNECTED)
      Serial.printf("[wifi] disconnected reason=%u; reconnecting\n",info.wifi_sta_disconnected.reason);
    else if(event==ARDUINO_EVENT_WIFI_STA_GOT_IP)
      Serial.printf("[wifi] connected ip=%s rssi=%d dBm\n",WiFi.localIP().toString().c_str(),WiFi.RSSI());
  });
  if(xTaskCreatePinnedToCore(sensorTask,"wifi-http",6000,nullptr,1,nullptr,0)!=pdPASS)
    Serial.println("[wifi] task creation failed; motor safety remains active");
}
void telemetryDashboardUrl(char* destination,unsigned int capacity){
  char address[16];portENTER_CRITICAL(&telemetryMux);memcpy(address,networkAddress,sizeof(address));portEXIT_CRITICAL(&telemetryMux);
  snprintf(destination,capacity,address[0]?"http://%s/":"%s",address);
}
void telemetrySerialSensors(uint32_t id){
  String data=telemetryJson();
  data.remove(0,1);
  Serial.printf("{\"id\":%lu,\"ok\":true,%s\n",static_cast<unsigned long>(id),data.c_str());
}
bool telemetryTakeMotorRequest(WirelessRequest& request){
  portENTER_CRITICAL(&telemetryMux);
  bool ready=motorPending;if(ready){request=motorRequest;motorPending=false;}
  portEXIT_CRITICAL(&telemetryMux);return ready;
}
void telemetryCompleteMotorRequest(const WirelessReply& reply){
  portENTER_CRITICAL(&telemetryMux);motorReply=reply;portEXIT_CRITICAL(&telemetryMux);
}
uint32_t telemetryMotorToken(){return esp_random();}
