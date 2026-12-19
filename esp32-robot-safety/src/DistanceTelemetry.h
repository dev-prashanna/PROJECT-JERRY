#pragma once
#include <stdint.h>
#include <math.h>

// Distance telemetry has no motor state and makes no obstacle decisions.
constexpr uint32_t MAX_DISTANCE_AGE_MS=500;
struct SonarState {
  float rawCm=-1, displayCm=-1,recent[5]={};
  uint8_t count=0,next=0;
  bool idleHigh=false,hasValid=false;
  uint32_t echoUs=0,samples=0,lastSampleMs=0,sampleGapMs=0,lastValidMs=0;
};
inline void updateSonar(SonarState& s,float cm,uint32_t echoUs,bool idleHigh,uint32_t now){
  s.sampleGapMs=s.samples?uint32_t(now-s.lastSampleMs):0;
  s.lastSampleMs=now;s.echoUs=echoUs;s.idleHigh=idleHigh;++s.samples;
  s.hasValid=isfinite(cm) && cm>=2 && cm<=400 && !idleHigh;
  s.rawCm=s.hasValid?cm:-1;
  if(!s.hasValid){s.count=0;s.next=0;s.displayCm=-1;return;}
  s.lastValidMs=now;
  s.recent[s.next]=cm;s.next=(s.next+1)%5;
  if(s.count<5)++s.count;
  float sorted[5];
  for(uint8_t i=0;i<s.count;++i)sorted[i]=s.recent[i];
  for(uint8_t i=1;i<s.count;++i){
    float value=sorted[i];int j=i-1;
    while(j>=0 && sorted[j]>value){sorted[j+1]=sorted[j];--j;}
    sorted[j+1]=value;
  }
  s.displayCm=s.count%2?sorted[s.count/2]:(sorted[s.count/2-1]+sorted[s.count/2])*0.5f;
}
inline bool distanceFresh(const SonarState& s,uint32_t now){
  return s.hasValid && uint32_t(now-s.lastSampleMs)<=MAX_DISTANCE_AGE_MS;
}
