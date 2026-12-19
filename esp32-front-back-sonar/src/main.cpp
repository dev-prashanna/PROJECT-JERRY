#include <Arduino.h>

// Front HC-SR04: TRIG GPIO15, ECHO GPIO4.
// Rear  HC-SR04: TRIG GPIO13, ECHO GPIO14.
// Never feed a 5 V ECHO straight into the ESP32; level-shift to 3.3 V.
constexpr uint8_t FRONT_TRIG = 15;
constexpr uint8_t FRONT_ECHO = 4;
constexpr uint8_t BACK_TRIG = 13;
constexpr uint8_t BACK_ECHO = 14;

constexpr unsigned long ECHO_TIMEOUT_US = 25000UL;
constexpr float SOUND_CM_PER_US = 0.0343f;
constexpr uint8_t PINGS_PER_CYCLE = 5;
constexpr uint8_t MIN_VALID_PINGS = 3;
constexpr unsigned long PING_GAP_MS = 60;
constexpr float OUTLIER_TOLERANCE = 0.25f;  // 25% from last accepted median.
constexpr uint8_t MAX_REJECT_STREAK = 2;    // Accept after 2 rejections in a row.

struct Sonar {
  const char* name;
  uint8_t trig;
  uint8_t echo;
  float lastAccepted;
  uint8_t rejectStreak;
  bool skipFirstPing;
};

Sonar kSonars[] = {
  {"front", FRONT_TRIG, FRONT_ECHO, NAN, 0, false},
  {"back", BACK_TRIG, BACK_ECHO, NAN, 0, false},
};

float pingOnce(const Sonar& sonar) {
  digitalWrite(sonar.trig, LOW);
  delayMicroseconds(3);
  digitalWrite(sonar.trig, HIGH);
  delayMicroseconds(10);
  digitalWrite(sonar.trig, LOW);

  unsigned long echoUs = pulseIn(sonar.echo, HIGH, ECHO_TIMEOUT_US);
  if (echoUs == 0) {
    return NAN;
  }
  return (echoUs * SOUND_CM_PER_US) / 2.0f;
}

float medianOf(const float* values, uint8_t count) {
  float sorted[5];
  for (uint8_t i = 0; i < count; i++) sorted[i] = values[i];
  for (uint8_t i = 1; i < count; i++) {
    float key = sorted[i];
    int j = i - 1;
    while (j >= 0 && sorted[j] > key) {
      sorted[j + 1] = sorted[j];
      j--;
    }
    sorted[j + 1] = key;
  }
  return sorted[count / 2];
}

void setup() {
  Serial.begin(115200);
  for (Sonar& s : kSonars) {
    pinMode(s.trig, OUTPUT);
    pinMode(s.echo, INPUT);
    digitalWrite(s.trig, LOW);
  }
  Serial.println("Ultrasonic reader ready (front: trig 15 / echo 4, back: trig 13 / echo 14)");
  Serial.println("Median-of-5 filter, 25% outlier rejection");
  delay(200);
  if (digitalRead(FRONT_ECHO) == HIGH) {
    Serial.println("WARN: front ECHO idles HIGH - check level shifter / wiring");
  }
  if (digitalRead(BACK_ECHO) == HIGH) {
    Serial.println("WARN: back ECHO idles HIGH - check level shifter / wiring");
  }
}

void loop() {
  for (Sonar& s : kSonars) {
    float samples[5];
    uint8_t valid = 0;
    uint8_t attempts = 0;

    while (valid < PINGS_PER_CYCLE && attempts < PINGS_PER_CYCLE + 1) {
      attempts++;
      if (s.skipFirstPing && attempts == 1) {
        pingOnce(s);  // Settle: discard the first ping after a no-echo cycle.
        delay(PING_GAP_MS);
        continue;
      }
      float cm = pingOnce(s);
      if (!isnan(cm)) samples[valid++] = cm;
      delay(PING_GAP_MS);
    }

    Serial.print(s.name);
    Serial.print(": ");

    if (valid < MIN_VALID_PINGS) {
      s.skipFirstPing = true;
      Serial.println("no echo");
      continue;
    }
    s.skipFirstPing = false;

    float med = medianOf(samples, valid);

    if (!isnan(s.lastAccepted)) {
      float dev = fabsf(med - s.lastAccepted) / s.lastAccepted;
      if (dev > OUTLIER_TOLERANCE && s.rejectStreak < MAX_REJECT_STREAK) {
        s.rejectStreak++;
        Serial.print("outlier rejected (");
        Serial.print(med, 1);
        Serial.print(" cm, keeping ");
        Serial.print(s.lastAccepted, 1);
        Serial.println(" cm)");
        continue;
      }
    }
    s.rejectStreak = 0;
    s.lastAccepted = med;

    Serial.print(med, 1);
    Serial.print(" cm (median of ");
    Serial.print(valid);
    Serial.println(")");
  }
}
