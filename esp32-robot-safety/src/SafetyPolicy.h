#pragma once
#include <stdint.h>

enum MotionState { STOPPED, FORWARD, BACKWARD, TURN_LEFT, TURN_RIGHT };

// Detection blocks immediately. Release requires 50 ms continuously clear.
// Clearing never starts motors: a fresh movement command is still required.
struct FrontIrState {
  bool initialized=false, detected=false, blocked=true, clearing=false;
  uint32_t clearSince=0;
  void observe(bool objectDetected,uint32_t now){
    initialized=true;detected=objectDetected;
    if(objectDetected){blocked=true;clearing=false;}
    else if(blocked){
      if(!clearing){clearing=true;clearSince=now;}
      if(uint32_t(now-clearSince)>=50){blocked=false;clearing=false;}
    }
  }
};
inline bool obstacleFor(MotionState motion,const FrontIrState& ir){
  return motion==FORWARD && (!ir.initialized || ir.blocked);
}
inline bool motorAIn1High(MotionState motion){return motion==BACKWARD || motion==TURN_RIGHT;}
inline bool motorBIn3High(MotionState motion){return motion==BACKWARD || motion==TURN_LEFT;}
inline bool leaseExpired(MotionState motion,uint32_t start,uint32_t duration,uint32_t now){
  return motion!=STOPPED && duration && uint32_t(now-start)>=duration;
}
