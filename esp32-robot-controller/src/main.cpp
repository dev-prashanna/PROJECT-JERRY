#include <Arduino.h>
#include "Safety.h"
#include "WirelessControl.h"
#ifndef ROBOT_NO_TELEMETRY
#include "Telemetry.h"
#else
static void beginTelemetry() {}
static void publishTelemetrySafety(const RobotSafety&) {}
static void telemetryDashboardUrl(char* destination, unsigned int capacity) { if(capacity)destination[0]=0; }
static void telemetrySerialSensors(uint32_t) {}
static bool telemetryTakeMotorRequest(WirelessRequest&) { return false; }
static void telemetryCompleteMotorRequest(const WirelessReply&) {}
static uint32_t telemetryMotorToken() { return 123; }
#endif
#include <ctype.h>
#include <stdlib.h>
#include <string.h>

// L298N: remove ENA/ENB jumpers for PWM control.
static const uint8_t ENA = 5, IN1 = 18, IN2 = 19;
static const uint8_t ENB = 23, IN3 = 21, IN4 = 22;
static const uint8_t TRIG[2] = {4, 15}, ECHO[2] = {34, 32};
static RobotSafety safety;
static WirelessControl wireless;

struct EchoCapture {
  volatile bool listening = false, rose = false, done = false;
  volatile uint32_t rise = 0, duration = 0;
};
static EchoCapture echoes[2];
static portMUX_TYPE echoMux = portMUX_INITIALIZER_UNLOCKED;
static int activeSensor = -1;
static unsigned int nextSensor = 0;
static uint32_t pingStartUs = 0, lastPingMs = 0;

static void IRAM_ATTR echoChanged(unsigned int index) {
  uint32_t now = micros();
  bool high = digitalRead(ECHO[index]) == HIGH;
  portENTER_CRITICAL_ISR(&echoMux);
  EchoCapture& sample = echoes[index];
  if (sample.listening) {
    if (high && !sample.rose) { sample.rise = now; sample.rose = true; }
    else if (!high && sample.rose) {
      sample.duration = now - sample.rise;
      sample.done = true; sample.listening = false;
    }
  }
  portEXIT_CRITICAL_ISR(&echoMux);
}
static void IRAM_ATTR frontEcho() { echoChanged(0); }
static void IRAM_ATTR backEcho() { echoChanged(1); }

static void setupPwm() {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  analogWriteResolution(ENA, 8); analogWriteResolution(ENB, 8);
  analogWriteFrequency(ENA, 5000); analogWriteFrequency(ENB, 5000);
#else
  analogWriteResolution(8); analogWriteFrequency(5000);
#endif
}
static char appliedAction = '?';
static unsigned int appliedSpeed = 256;
static unsigned int appliedSpeedB = 256;
static void applyMotors() {
  char action = safety.armed ? safety.action : 'S';
  unsigned int pwm = action == 'S' ? 0 : safety.speed;
  unsigned int pwmB = action == 'S' ? 0 : safety.speedB;
  if (action == appliedAction && pwm == appliedSpeed && pwmB == appliedSpeedB) return;
  // Drop enables before changing polarity, then apply the requested duty.
  analogWrite(ENA, 0); analogWrite(ENB, 0);
  // Match the supplied robot.ino direction technique on the installed pins.
  bool aForward = action == 'F' || action == 'R';
  bool bForward = action == 'F' || action == 'L';
  digitalWrite(IN1, action != 'S' && aForward ? HIGH : LOW);
  digitalWrite(IN2, action != 'S' && !aForward ? HIGH : LOW);
  digitalWrite(IN3, action != 'S' && bForward ? HIGH : LOW);
  digitalWrite(IN4, action != 'S' && !bForward ? HIGH : LOW);
  if (pwm) analogWrite(ENA, pwm);
  if (pwmB) analogWrite(ENB, pwmB);
  appliedAction = action; appliedSpeed = pwm;appliedSpeedB=pwmB;
}
static void enforceSafety() { safety.check(millis()); wireless.tick(safety,millis()); applyMotors(); }
static void pollWirelessControl(){
  WirelessRequest request;
  if(telemetryTakeMotorRequest(request)){
    WirelessReply reply=wireless.execute(request,safety,millis(),telemetryMotorToken());
    applyMotors();telemetryCompleteMotorRequest(reply);
  }
}

static void pollSensors() {
  if (activeSensor >= 0) {
    bool done; uint32_t duration;
    portENTER_CRITICAL(&echoMux);
    done = echoes[activeSensor].done;
    duration = echoes[activeSensor].duration;
    portEXIT_CRITICAL(&echoMux);
    if (done || uint32_t(micros() - pingStartUs) >= 30000UL) {
      portENTER_CRITICAL(&echoMux);
      echoes[activeSensor].listening = false;
      portEXIT_CRITICAL(&echoMux);
      float cm = done && duration > 0 ? duration * 0.0343f / 2.0f : -1.0f;
      safety.observe(activeSensor, cm, millis(),done?nullptr:"echo_timeout");
      activeSensor = -1;
      enforceSafety();
    }
  }
  if (activeSensor < 0 && uint32_t(millis() - lastPingMs) >= 65) {
    activeSensor = nextSensor; nextSensor = 1 - nextSensor;
    lastPingMs = millis(); pingStartUs = micros();
    portENTER_CRITICAL(&echoMux);
    EchoCapture& sample = echoes[activeSensor];
    sample.rose = false; sample.done = false; sample.duration = 0;
    sample.listening = true;
    portEXIT_CRITICAL(&echoMux);
    // A stuck-high echo is a fault, not a new valid measurement.
    if (digitalRead(ECHO[activeSensor]) == HIGH) {
      portENTER_CRITICAL(&echoMux); sample.listening = false; portEXIT_CRITICAL(&echoMux);
      safety.observe(activeSensor, -1, millis(),"echo_stuck_high"); activeSensor = -1; enforceSafety();
    } else {
      digitalWrite(TRIG[activeSensor], LOW); delayMicroseconds(2);
      digitalWrite(TRIG[activeSensor], HIGH); delayMicroseconds(10);
      digitalWrite(TRIG[activeSensor], LOW);
    }
  }
}

static void reply(uint32_t id, bool ok) {
  enforceSafety();
  const auto& front = safety.ranges[0]; const auto& back = safety.ranges[1];
  char dashboardUrl[64]; telemetryDashboardUrl(dashboardUrl,sizeof(dashboardUrl));
  Serial.printf("{\"id\":%lu,\"ok\":%s,\"armed\":%s,\"action\":\"%c\",\"pwm\":%u,\"pwm_a\":%u,\"pwm_b\":%u,\"front_raw_cm\":%.2f,\"back_raw_cm\":%.2f,\"front_cm\":%.2f,\"back_cm\":%.2f,\"reason\":\"%s\",\"stop_cm\":4,\"watchdog_ms\":400,\"dashboard_url\":\"%s\"}\n",
    (unsigned long)id, ok ? "true" : "false", safety.armed ? "true" : "false",
    safety.action, safety.speed>safety.speedB?safety.speed:safety.speedB, safety.speed, safety.speedB, front.valid ? front.raw : -1, back.valid ? back.raw : -1,
    front.ready ? front.filtered : -1, back.ready ? back.filtered : -1, safety.reason, dashboardUrl);
}
static bool unsignedValue(const char* value, uint32_t maximum, uint32_t& result) {
  if (!value || !*value) return false;
  uint32_t parsed = 0;
  for (const char* p = value; *p; ++p) {
    if (*p < '0' || *p > '9') return false;
    unsigned int digit = *p - '0';
    if (parsed > maximum / 10 || (parsed == maximum / 10 && digit > maximum % 10)) return false;
    parsed = parsed * 10 + digit;
  }
  result = parsed; return true;
}
static void command(char* line) {
  char* fields[6]; unsigned int count = 0; char* save;
  for (char* p = strtok_r(line, " ", &save); p && count < 6; p = strtok_r(nullptr, " ", &save)) fields[count++] = p;
  uint32_t id = 0, speed = 0, speedB = 0;
  if (count < 2 || !unsignedValue(fields[1], 0xffffffffUL, id)) { reply(0, false); return; }
  enforceSafety(); bool ok = false;
  if(strcmp(fields[0],"STOP")==0||strcmp(fields[0],"ARM")==0||strcmp(fields[0],"MOVE")==0)
    wireless.usbTakeover(safety);
  if (count == 2 && strcmp(fields[0], "Q") == 0) ok = true;
  else if (count == 2 && strcmp(fields[0], "T") == 0 && !safety.armed) { telemetrySerialSensors(id); return; }
  else if (count == 2 && strcmp(fields[0], "STOP") == 0) { safety.stop("user_stop"); ok = true; }
  else if (count == 2 && strcmp(fields[0], "ARM") == 0) ok = safety.arm(millis());
  else if (count == 4 && strcmp(fields[0], "MOVE") == 0 && strlen(fields[2]) == 1 && unsignedValue(fields[3], 255, speed))
    ok = safety.move(fields[2][0], speed, millis());
  else if(count==5 && strcmp(fields[0],"MOVE")==0 && strlen(fields[2])==1 && unsignedValue(fields[3],255,speed) && unsignedValue(fields[4],255,speedB))
    ok=safety.move(fields[2][0],speed,speedB,millis());
  applyMotors(); reply(id, ok);
}
static void pollSerial() {
  static char line[64]; static unsigned int size = 0;
  static bool discard = false; static uint32_t lastByteMs = 0;
  if ((size || discard) && uint32_t(millis() - lastByteMs) > 100) { size = 0; discard = true; }
  // A bounded byte budget keeps sensor checks and the watchdog running under traffic.
  for (unsigned int n = 0; n < 64 && Serial.available(); ++n) {
    char c = Serial.read(); lastByteMs = millis();
    if (c == '\n') {
      if (!discard && size) { line[size] = 0; command(line); }
      size = 0; discard = false; break;
    }
    if (c == '\r') continue;
    if (c < 32 || c > 126 || size >= sizeof(line) - 1) { discard = true; size = 0; }
    if (!discard) line[size++] = c;
  }
}
static void printRangeMonitor() {
  static uint32_t lastReport = 0;
  uint32_t now = millis();
  if (safety.armed || uint32_t(now - lastReport) < 1000) return;
  char values[2][20];
  for (unsigned int i = 0; i < 2; ++i) {
    const RangeState& range = safety.ranges[i];
    if (!range.valid) snprintf(values[i], sizeof(values[i]), "INVALID");
    else if (uint32_t(now - range.updated) > RobotSafety::SENSOR_STALE_MS)
      snprintf(values[i], sizeof(values[i]), "STALE");
    else snprintf(values[i], sizeof(values[i]), "%.2f", range.raw);
  }
  char line[96];
  int length = snprintf(line, sizeof(line), "[ranges] front=%s rear=%s (cm)\n", values[0], values[1]);
  // Skip diagnostics rather than wait for UART space in the safety loop.
  if (length > 0 && length < int(sizeof(line)) && Serial.availableForWrite() >= length) {
    Serial.printf("%s", line);
    lastReport = now;
  }
}
void setup() {
  // Motor outputs are configured before serial, sensors or other initialization.
  const uint8_t outputs[] = {ENA, ENB, IN1, IN2, IN3, IN4};
  for (uint8_t pin : outputs) { digitalWrite(pin, LOW); pinMode(pin, OUTPUT); }
  setupPwm(); applyMotors();
  Serial.begin(115200);
  for (unsigned int i = 0; i < 2; ++i) {
    digitalWrite(TRIG[i], LOW); pinMode(TRIG[i], OUTPUT); pinMode(ECHO[i], INPUT);
  }
  attachInterrupt(digitalPinToInterrupt(ECHO[0]), frontEcho, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ECHO[1]), backEcho, CHANGE);
  lastPingMs = millis() - 65;
  publishTelemetrySafety(safety);
  beginTelemetry();
  Serial.println("Jerry combined motor/range controller ready; disarmed; USB serial 115200");
}
void loop() {
  pollSensors(); enforceSafety(); pollSerial(); enforceSafety();pollWirelessControl();enforceSafety();
  publishTelemetrySafety(safety);
  printRangeMonitor();
  delay(1);
}
