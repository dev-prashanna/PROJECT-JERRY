#include <Arduino.h>

// IR object detection + motor stop.
// Left IR: GPIO35, Right IR: GPIO32 (LOW = object detected).
// Motor pins taken from esp32-robot-safety / esp32-motor-driver firmware:
//   ENA=5, IN1=18, IN2=19 (motor A)   ENB=23, IN3=21, IN4=22 (motor B)
constexpr uint8_t LEFT_IR = 35;
constexpr uint8_t RIGHT_IR = 32;

constexpr uint8_t ENA = 5;
constexpr uint8_t IN1 = 18;
constexpr uint8_t IN2 = 19;
constexpr uint8_t ENB = 23;
constexpr uint8_t IN3 = 21;
constexpr uint8_t IN4 = 22;

// Installed drivetrain moves forward with IN1/IN3 LOW (esp32-robot-safety).
// If the robot runs the wrong way, swap the two bools below.
constexpr bool FORWARD_IN1_HIGH = false;
constexpr uint8_t MOTOR_SPEED = 200;  // 0..255
constexpr unsigned long DEBOUNCE_MS = 50;
constexpr unsigned long PRINT_INTERVAL_MS = 200;

struct IrSensor {
  uint8_t pin;
  bool stable;
  unsigned long lastChangeMs;
};

IrSensor kSensors[] = {
  {LEFT_IR, false, 0},
  {RIGHT_IR, false, 0},
};

bool objectActive(uint8_t pin) {
  return digitalRead(pin) == LOW;  // active-LOW modules
}

void setupPwm() {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  analogWriteResolution(ENA, 8);
  analogWriteResolution(ENB, 8);
  analogWriteFrequency(ENA, 5000);
  analogWriteFrequency(ENB, 5000);
#else
  analogWriteResolution(8);
  analogWriteFrequency(5000);
#endif
}

void driveForward() {
  analogWrite(ENA, MOTOR_SPEED);
  analogWrite(ENB, MOTOR_SPEED);
  digitalWrite(IN1, FORWARD_IN1_HIGH ? HIGH : LOW);
  digitalWrite(IN2, FORWARD_IN1_HIGH ? LOW : HIGH);
  digitalWrite(IN3, FORWARD_IN1_HIGH ? HIGH : LOW);
  digitalWrite(IN4, FORWARD_IN1_HIGH ? LOW : HIGH);
}

void stopMotors() {
  analogWrite(ENA, 0);
  analogWrite(ENB, 0);
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, LOW);
}

void setup() {
  Serial.begin(115200);

  pinMode(LEFT_IR, INPUT);
  pinMode(RIGHT_IR, INPUT);
  pinMode(ENA, OUTPUT);
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  pinMode(ENB, OUTPUT);
  pinMode(IN3, OUTPUT);
  pinMode(IN4, OUTPUT);

  setupPwm();
  stopMotors();

  delay(100);
  for (IrSensor& s : kSensors) s.stable = objectActive(s.pin);

  Serial.println("IR obstacle stop ready (left: GPIO35, right: GPIO32)");
  Serial.println("Motors: ENA 5 / 18 19, ENB 23 / 21 22");
  Serial.println("Drives forward; stops while an IR sensor sees an object.");
}

void loop() {
  unsigned long now = millis();

  for (IrSensor& s : kSensors) {
    bool current = objectActive(s.pin);
    if (current != s.stable && now - s.lastChangeMs >= DEBOUNCE_MS) {
      s.stable = current;
      s.lastChangeMs = now;
    }
  }

  bool objectSeen = kSensors[0].stable || kSensors[1].stable;
  static bool wasStopped = true;
  static unsigned long lastPrintMs = 0;

  if (objectSeen) stopMotors();
  else driveForward();

  if (objectSeen != wasStopped || now - lastPrintMs >= PRINT_INTERVAL_MS) {
    wasStopped = objectSeen;
    lastPrintMs = now;
    Serial.print(objectSeen ? "STOPPED" : "driving forward");
    Serial.print("  left: ");
    Serial.print(kSensors[0].stable ? "OBJECT" : "clear");
    Serial.print(" (raw ");
    Serial.print(digitalRead(LEFT_IR));
    Serial.print(")  right: ");
    Serial.print(kSensors[1].stable ? "OBJECT" : "clear");
    Serial.print(" (raw ");
    Serial.print(digitalRead(RIGHT_IR));
    Serial.println(")");
  }

  delay(20);
}
