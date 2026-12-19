#pragma once
#include "Safety.h"
#include <cstring>
#include <cstdio>
#include <cstdlib>

struct WirelessRequest {
  uint32_t id=0,received=0,token=0;
  char operation='?',direction='S';
  unsigned int pwm=0,pwmB=0;
};
struct WirelessReply {
  uint32_t id=0,token=0,queueMs=0;
  bool ok=false,armed=false;
  char action='S';
  unsigned int pwm=0,pwmA=0,pwmB=0;
  const char* reason="invalid_command";
  const char* armBlocker="not_ready";
};

inline bool parseWireless(const char* text,WirelessRequest& out){
  if(std::strcmp(text,"ARM")==0){out.operation='A';return true;}
  if(std::strcmp(text,"STOP")==0){out.operation='S';return true;}
  if(std::strcmp(text,"PING")==0){out.operation='Q';return true;}
  if(std::strncmp(text,"MOVE ",5)!=0)return false;
  const char* p=text+5;uint32_t token=0;
  if(*p<'0'||*p>'9')return false;
  while(*p>='0'&&*p<='9'){
    unsigned int digit=*p++-'0';
    if(token>UINT32_MAX/10||(token==UINT32_MAX/10&&digit>UINT32_MAX%10))return false;
    token=token*10+digit;
  }
  if(*p++!=' ')return false;
  char direction=*p;
  if(!direction||!std::strchr("FBLR",direction))return false;
  ++p;if(*p++!=' ')return false;
  unsigned int pwm=0;
  if(*p<'0'||*p>'9')return false;
  while(*p>='0'&&*p<='9'){pwm=pwm*10+(*p++-'0');if(pwm>255)return false;}
  unsigned int pwmB=pwm;
  if(*p==' '){
    ++p;pwmB=0;if(*p<'0'||*p>'9')return false;
    while(*p>='0'&&*p<='9'){pwmB=pwmB*10+(*p++-'0');if(pwmB>255)return false;}
  }else if(!pwm)return false;
  if(*p||!token||(!pwm&&!pwmB))return false;
  out.operation='M';out.token=token;out.direction=direction;out.pwm=pwm;out.pwmB=pwmB;return true;
}

// Only the motor loop owns this object and RobotSafety. Network handlers queue work.
class WirelessControl {
 public:
  static const uint32_t TOKEN_MS=300,QUEUE_MS=100;
  void tick(RobotSafety& safety,uint32_t now){
    if(token_&&(!safety.armed||uint32_t(now-issued_)>=TOKEN_MS)){
      if(safety.armed)safety.stop("wireless_timeout");
      token_=0;
    }
  }
  void usbTakeover(RobotSafety& safety){
    if(token_)safety.stop("usb_takeover");
    token_=0;
  }
  WirelessReply execute(const WirelessRequest& request,RobotSafety& safety,uint32_t now,uint32_t nextToken){
    safety.check(now);tick(safety,now);
    bool ok=false;const char* error=nullptr;
    if(request.operation=='S'){safety.stop("wireless_stop");token_=0;ok=true;}
    else if(uint32_t(now-request.received)>=QUEUE_MS)error="expired_command";
    else if(request.operation=='Q')ok=true;
    else if(request.operation=='A'){
      if(safety.armed)error="already_armed";
      else if((ok=safety.arm(now))){token_=nextToken?nextToken:1;issued_=now;}
    }else if(request.operation=='M'){
      if(!token_||request.token!=token_)error="expired_or_replayed_token";
      else if((ok=safety.move(request.direction,request.pwm,request.pwmB,now))){
        token_=nextToken?nextToken:1;
        if(token_==request.token)token_=request.token==UINT32_MAX?1:request.token+1;
        issued_=now;
      }
    }else error="invalid_command";
    WirelessReply reply;reply.id=request.id;reply.ok=ok;
    reply.token=ok&&(request.operation=='A'||request.operation=='M')?token_:0;
    reply.armed=safety.armed;reply.action=safety.action;
    reply.pwmA=safety.speed;reply.pwmB=safety.speedB;
    reply.pwm=safety.speed>safety.speedB?safety.speed:safety.speedB;
    reply.queueMs=uint32_t(now-request.received);
    reply.armBlocker=safety.armBlocker(now);
    reply.reason=error?error:safety.reason;return reply;
  }
 private:
  uint32_t token_=0,issued_=0;
};
