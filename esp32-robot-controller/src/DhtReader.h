#pragma once
#include <cmath>
#include <stdint.h>

struct DhtReading {
  float temperature=NAN,humidity=NAN;
  const char* error="not_read";
  bool valid=false;
};

// IO provides pin operations and a microsecond clock. All edge waits are bounded.
template<class IO> DhtReading readDht(IO& io,uint8_t model){
  DhtReading result;
  if(model!=11&&model!=22){result.error="select_dht_model";return result;}
  io.prepare();
  if(!io.level()){result.error="data_line_stuck_low_check_wiring_and_pullup";return result;}
  io.startLow(model==11?20:2);
  struct CaptureLock {
    IO& io;
    CaptureLock(IO& value):io(value){io.beginCapture();}
    ~CaptureLock(){io.endCapture();}
  } lock(io);
  io.release();
  auto pulse=[&](bool level,uint32_t limit)->int {
    uint32_t start=io.now();
    while(io.level()==level)if(uint32_t(io.now()-start)>=limit)return -1;
    return int(uint32_t(io.now()-start));
  };
  if(pulse(true,120)<0){result.error="no_response_check_power_data_pin";return result;}
  if(pulse(false,120)<0){result.error="response_stuck_low";return result;}
  if(pulse(true,120)<0){result.error="response_stuck_high";return result;}
  uint8_t bytes[5]={};
  for(unsigned int bit=0;bit<40;++bit){
    int low=pulse(false,120),high=pulse(true,120);
    if(low<=0||high<=0){result.error="data_pulse_timeout_check_signal";return result;}
    bytes[bit/8]=(bytes[bit/8]<<1)|(high>50?1:0);
  }
  if(uint8_t(bytes[0]+bytes[1]+bytes[2]+bytes[3])!=bytes[4]){
    result.error="checksum_failed_check_signal_and_pullup";return result;
  }
  if(model==11){
    result.humidity=bytes[0]+bytes[1]*.1f;
    result.temperature=bytes[2]+(bytes[3]&0x7f)*.1f;
    if(bytes[3]&0x80)result.temperature=-1-result.temperature;
  }else{
    result.humidity=((uint16_t(bytes[0])<<8)|bytes[1])*.1f;
    result.temperature=((uint16_t(bytes[2]&0x7f)<<8)|bytes[3])*.1f;
    if(bytes[2]&0x80)result.temperature=-result.temperature;
  }
  result.valid=result.humidity>=0&&result.humidity<=100
      &&result.temperature>=-40&&result.temperature<=80;
  result.error=result.valid?"none":"out_of_range_check_sensor_model";
  return result;
}
