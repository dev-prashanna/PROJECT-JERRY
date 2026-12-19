#pragma once
// Front digital output on GPIO32; LOW means object detected, matching the IR test sketch.
constexpr int FRONT_IR_PIN=32;
constexpr int FRONT_IR_DETECTED_LEVEL=0;
constexpr bool FRONT_IR_CONFIGURED=FRONT_IR_PIN>=0 &&
  (FRONT_IR_DETECTED_LEVEL==0 || FRONT_IR_DETECTED_LEVEL==1);
