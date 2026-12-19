#include <Arduino.h>

const uint8_t TRIG_PIN = 4;
const uint8_t ECHO_PIN = 34;

void setup() {
  Serial.begin(115200);
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  digitalWrite(TRIG_PIN, LOW);
}

void loop() {
  // Use the same HC-SR04 trigger sequence as the rear sensor check.
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(3);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  // Match the rear sensor check's timeout (25 ms).
  unsigned long duration = pulseIn(ECHO_PIN, HIGH, 25000UL);

  if (duration == 0) {
    Serial.println("No echo");
  } else {
    float distanceCm = (duration * 0.0343f) / 2.0f;
    Serial.print("Distance: ");
    Serial.print(distanceCm, 1);
    Serial.println(" cm");
  }

  delay(200);
}
