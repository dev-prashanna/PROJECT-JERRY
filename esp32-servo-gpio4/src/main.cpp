#include <Arduino.h>

// Servo signal on GPIO4. Use a separate, suitable servo power supply and
// connect its ground to the ESP32 ground.
constexpr uint8_t SERVO_PIN = 4;
constexpr uint8_t TRIG_PIN = 15;
constexpr uint8_t ECHO_PIN = 34;  // HC-SR04 Echo must be level-shifted to 3.3 V.
constexpr uint8_t PWM_CHANNEL = 0;
constexpr uint32_t PWM_FREQUENCY_HZ = 50;
constexpr uint8_t PWM_BITS = 16;
constexpr uint32_t PWM_PERIOD_US = 20000;
constexpr uint32_t SERVO_STEP_MS = 30;
constexpr uint32_t SONAR_INTERVAL_MS = 150;
constexpr uint32_t ECHO_TIMEOUT_US = 25000;

int servoAngle = 0;
int servoStep = 2;
uint32_t lastServoStepMs = 0;
uint32_t lastSonarReadMs = 0;

void writeAngle(int angle) {
  const uint32_t pulseUs = map(constrain(angle, 0, 180), 0, 180, 500, 2500);
  const uint32_t duty = (pulseUs * ((1UL << PWM_BITS) - 1)) / PWM_PERIOD_US;
  ledcWrite(PWM_CHANNEL, duty);
}

void setup() {
  Serial.begin(115200);
  pinMode(TRIG_PIN, OUTPUT);
  digitalWrite(TRIG_PIN, LOW);
  pinMode(ECHO_PIN, INPUT);
  ledcSetup(PWM_CHANNEL, PWM_FREQUENCY_HZ, PWM_BITS);
  ledcAttachPin(SERVO_PIN, PWM_CHANNEL);
  writeAngle(servoAngle);
  lastServoStepMs = millis();
  lastSonarReadMs = millis();
}

void loop() {
  const uint32_t now = millis();
  if (now - lastServoStepMs >= SERVO_STEP_MS) {
    lastServoStepMs = now;
    servoAngle += servoStep;
    if (servoAngle >= 180) {
      servoAngle = 180;
      servoStep = -2;
    } else if (servoAngle <= 0) {
      servoAngle = 0;
      servoStep = 2;
    }
    writeAngle(servoAngle);
  }

  if (now - lastSonarReadMs >= SONAR_INTERVAL_MS) {
    lastSonarReadMs = now;
    digitalWrite(TRIG_PIN, LOW);
    delayMicroseconds(2);
    digitalWrite(TRIG_PIN, HIGH);
    delayMicroseconds(10);
    digitalWrite(TRIG_PIN, LOW);

    const uint32_t echoUs = pulseIn(ECHO_PIN, HIGH, ECHO_TIMEOUT_US);
    // HC-SR04's useful range is about 2–400 cm. Reject missing or implausible pulses.
    if (echoUs < 116 || echoUs > 23200) {
      Serial.printf("{\"distance_cm\":null,\"echo_us\":%lu,\"servo_angle\":%d}\n",
                    static_cast<unsigned long>(echoUs), servoAngle);
    } else {
      const float distanceCm = echoUs / 58.0f;
      Serial.printf("{\"distance_cm\":%.1f,\"echo_us\":%lu,\"servo_angle\":%d}\n",
                    distanceCm, static_cast<unsigned long>(echoUs), servoAngle);
    }
  }
}
