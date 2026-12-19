#include <Arduino.h>
#include "MedianFilter.h"

struct UltrasonicSensor {
  uint8_t trig;
  uint8_t echo;
};

static const UltrasonicSensor SENSORS[] = {
  {4, 34},  // Sensor 1; GPIO34 is input only.
  {15, 32}, // Sensor 2.
};
static MedianFilter3 filters[sizeof(SENSORS) / sizeof(SENSORS[0])];

#define SOUND_SPEED_CM 0.0343f
#define MAX_DISTANCE_CM 400.0f

// Trigger one sensor at a time; allow echoes to settle before the next ping.
static const unsigned long SENSOR_GAP_MS = 65;

static float readDistanceCm(const UltrasonicSensor& sensor) {
  digitalWrite(sensor.trig, LOW);
  delayMicroseconds(2);
  digitalWrite(sensor.trig, HIGH);
  delayMicroseconds(10);
  digitalWrite(sensor.trig, LOW);

  unsigned long duration = pulseIn(sensor.echo, HIGH, 30000UL);
  if (duration == 0) {
    return -1.0f;
  }
  float cm = (duration * SOUND_SPEED_CM) / 2.0f;
  if (cm > MAX_DISTANCE_CM) {
    return -1.0f;
  }
  return cm;
}

void setup() {
  Serial.begin(115200);
  for (const auto& sensor : SENSORS) {
    digitalWrite(sensor.trig, LOW);
    pinMode(sensor.trig, OUTPUT);
    pinMode(sensor.echo, INPUT);
  }
  Serial.println("HC-SR04 sensor 1 ready (TRIG=GPIO4, ECHO=GPIO34)");
  Serial.println("HC-SR04 sensor 2 ready (TRIG=GPIO15, ECHO=GPIO32)");
  Serial.println("Per-sensor median-of-three filter enabled; invalid echoes reset the filter");
}

void loop() {
  for (unsigned int i = 0; i < sizeof(SENSORS) / sizeof(SENSORS[0]); ++i) {
    float cm = readDistanceCm(SENSORS[i]);
    float filtered = 0.0f;
    bool ready = filters[i].update(cm, filtered);
    if (cm < 0.0f) {
      Serial.printf("Sensor %u: out of range\n", i + 1);
    } else if (!ready) {
      Serial.printf("Sensor %u: warming up (raw: %.2f cm)\n", i + 1, cm);
    } else {
      Serial.printf("Sensor %u: %.2f cm (raw: %.2f cm)\n", i + 1, filtered, cm);
    }
    delay(SENSOR_GAP_MS);
  }
}
