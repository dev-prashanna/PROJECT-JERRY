#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>

namespace UdpSensorProtocol {
constexpr uint16_t PORT=4210, CHUNK_SIZE=480, HEADER_SIZE=20;
constexpr char SUBSCRIBE[]="JERRY_SENSORS_V1\n";
inline bool isSubscription(const char* request,size_t received,size_t packetSize){
  return packetSize==sizeof(SUBSCRIBE)-1&&received==sizeof(SUBSCRIBE)-1
      &&memcmp(request,SUBSCRIBE,sizeof(SUBSCRIBE)-1)==0;
}
inline void write32(uint8_t* out,uint32_t value){
  out[0]=value>>24;out[1]=value>>16;out[2]=value>>8;out[3]=value;
}
inline void write16(uint8_t* out,uint16_t value){out[0]=value>>8;out[1]=value;}
inline void header(uint8_t* out,uint32_t session,uint32_t sequence,
                   uint16_t index,uint16_t count,uint32_t total){
  memcpy(out,"JRY1",4);write32(out+4,session);write32(out+8,sequence);
  write16(out+12,index);write16(out+14,count);write32(out+16,total);
}
}
