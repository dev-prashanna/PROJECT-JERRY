#pragma once
#include <stdint.h>

// Called under echoMux from both the ISR and the sampling task.
// Integer timestamps use unsigned subtraction so micros() rollover is safe.
struct EchoCapture {
  static constexpr uint32_t TIMEOUT_US=25000;
  bool listening=false, rose=false, done=false, malformed=false;
  uint32_t started=0, rise=0, duration=0;

  void begin(uint32_t now){
    listening=true;rose=false;done=false;malformed=false;
    started=now;rise=0;duration=0;
  }
  __attribute__((always_inline)) inline void edge(bool high,uint32_t now){
    if(!listening)return;
    uint32_t elapsed=now-started;
    // Ignore activity during the trigger pulse and after the measurement window.
    if(elapsed<12)return;
    if(elapsed>=TIMEOUT_US){listening=false;return;}
    if(high){
      if(rose){malformed=true;listening=false;return;}
      rise=now;rose=true;
    }else if(rose){
      duration=now-rise;done=duration>0;listening=false;
      if(!done)malformed=true;
    }
  }
  bool finished(uint32_t now) const{
    return done || malformed || uint32_t(now-started)>=TIMEOUT_US;
  }
};
