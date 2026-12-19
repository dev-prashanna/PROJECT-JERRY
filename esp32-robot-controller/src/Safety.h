#pragma once

#include <stdint.h>
#include <cstring>
#include "../../esp32-hcsr04/src/MedianFilter.h"

struct RangeState {
  float raw = -1.0f;
  float filtered = -1.0f;
  uint32_t updated = 0;
  bool valid = false;
  bool ready = false;
  uint32_t attempts = 0, invalidCount = 0;
  unsigned int validStreak = 0;
  const char* fault = "not_measured";
  MedianFilter3 median;
};

// Hardware-independent policy. All command entry points consult this policy.
class RobotSafety {
 public:
  static constexpr float STOP_CM = 4.0f;
  static constexpr float CLEAR_CM = 6.0f;
  static const uint32_t SENSOR_STALE_MS = 250;
  static const uint32_t COMMAND_TIMEOUT_MS = 400;
  RangeState ranges[2];
  bool armed = false;
  char action = 'S';
  unsigned int speed = 0;
  unsigned int speedB = 0;
  const char* reason = "startup_disarmed";

  void stop(const char* why) {
    armed = false;
    action = 'S';
    speed = 0;
    speedB = 0;
    reason = why;
  }
  void observe(unsigned int index, float cm, uint32_t now, const char* captureFault=nullptr) {
    RangeState& sample = ranges[index];
    sample.raw = cm;
    sample.updated = now;
    sample.valid = std::isfinite(cm) && cm > 0.0f && cm <= 400.0f;
    ++sample.attempts;
    if(sample.valid){if(sample.validStreak<3)++sample.validStreak;sample.fault="none";}
    else{++sample.invalidCount;sample.validStreak=0;sample.fault=captureFault?captureFault:(cm>400?"out_of_range":"invalid_echo");}
    sample.ready = sample.median.update(sample.valid ? cm : -1.0f, sample.filtered);
    if (!sample.ready) sample.filtered = -1.0f;
    if (!sample.valid) stop(index == 0 ? "front_invalid" : "back_invalid");
    else if (sample.raw < STOP_CM) stop(index == 0 ? "front_obstacle" : "back_obstacle");
  }
  bool check(uint32_t now) {
    for (unsigned int i = 0; i < 2; ++i) {
      const RangeState& sample = ranges[i];
      if (!sample.valid) { if (armed) stop(i == 0 ? "front_invalid" : "back_invalid"); return false; }
      if (uint32_t(now - sample.updated) > SENSOR_STALE_MS) {
        stop(i == 0 ? "front_stale" : "back_stale"); return false;
      }
      if (sample.raw < STOP_CM) { stop(i == 0 ? "front_obstacle" : "back_obstacle"); return false; }
    }
    if (action != 'S' && uint32_t(now - lastMotion_) >= COMMAND_TIMEOUT_MS) {
      stop("command_timeout"); return false;
    }
    return true;
  }
  bool arm(uint32_t now) {
    // ARM never extends an active movement deadline or replays motion.
    if (action != 'S') return false;
    if(!check(now)){reason=armBlocker(now);return false;}
    const char* blocker=armBlocker(now);
    if(std::strcmp(blocker,"none")!=0){reason=blocker;return false;}
    armed = true; reason = "armed"; return true;
  }
  const char* armBlocker(uint32_t now) const {
    if(action!='S')return "motors_moving";
    for(unsigned int i=0;i<2;++i){
      const RangeState& r=ranges[i];
      if(!r.valid)return i==0?"front_invalid":"back_invalid";
      if(uint32_t(now-r.updated)>SENSOR_STALE_MS)return i==0?"front_stale":"back_stale";
      if(r.raw<CLEAR_CM)return i==0?"front_clearance_below_6cm":"back_clearance_below_6cm";
      if(!r.ready)return i==0?"front_needs_three_valid_samples":"back_needs_three_valid_samples";
      if(r.filtered<CLEAR_CM)return i==0?"front_filtered_clearance_below_6cm":"back_filtered_clearance_below_6cm";
    }
    return "none";
  }
  bool move(char requested, unsigned int pwm, uint32_t now) {
    if(pwm==0)return false;
    return move(requested,pwm,pwm,now);
  }
  bool move(char requested,unsigned int pwmA,unsigned int pwmB,uint32_t now){
    if ((requested != 'F' && requested != 'B' && requested != 'L' && requested != 'R') || pwmA>255 || pwmB>255 || (pwmA==0&&pwmB==0)) return false;
    if (!check(now) || !armed) return false;
    action = requested; speed = pwmA;speedB=pwmB; lastMotion_ = now; reason = "moving"; return true;
  }
 private:
  uint32_t lastMotion_ = 0;
};
