import processing.serial.*;

// ESP32 firmware: servo GPIO4, HC-SR04 TRIG GPIO15, ECHO GPIO34.
// Stable device path even if Linux changes ttyUSB0 to ttyUSB1.
final String PORT = "/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0";
final int BAUD = 115200;
final float MAX_RANGE_CM = 40.0;
final int TARGET_AGE_MS = 2500;

Serial esp32;
volatile int currentAngle = 0;
volatile float currentDistance = Float.NaN;
volatile int lastPacketAt = 0;
String connectionMessage = "Connecting...";
float[] targets = new float[181];
int[] targetTimes = new int[181];

void setup() {
  size(1200, 700);
  smooth();
  frameRate(60);
  for (int angle = 0; angle <= 180; angle++) targets[angle] = Float.NaN;
  try {
    esp32 = new Serial(this, PORT, BAUD);
    esp32.clear();
    esp32.bufferUntil('\n');
    connectionMessage = PORT + " @ " + BAUD;
  } catch (RuntimeException error) {
    connectionMessage = "Cannot open " + PORT + ": " + error.getMessage();
  }
}

void serialEvent(Serial source) {
  String line = source.readStringUntil('\n');
  if (line == null) return;
  line = trim(line);
  if (line.length() < 2 || line.length() > 160 ||
      !line.startsWith("{") || !line.endsWith("}")) return;

  try {
    JSONObject packet = parseJSONObject(line);
    if (packet == null) return;
    int angle = packet.getInt("servo_angle");
    if (angle < 0 || angle > 180) return;

    float distance = Float.NaN;
    if (!packet.isNull("distance_cm")) {
      distance = packet.getFloat("distance_cm");
      if (distance < 2 || distance > 400) distance = Float.NaN;
    }

    currentAngle = angle;
    currentDistance = distance;
    lastPacketAt = millis();
    targets[angle] = distance;
    targetTimes[angle] = lastPacketAt;
  } catch (RuntimeException ignored) {
    // Ignore an incomplete serial line and wait for the next JSON record.
  }
}

float radiusFor(float cm) {
  return cm / MAX_RANGE_CM * min(width * 0.46, height * 0.78);
}

float pointX(float radius, int angle) {
  return width / 2.0 + radius * cos(radians(angle));
}

float pointY(float radius, int angle) {
  return height - 70.0 - radius * sin(radians(angle));
}

void draw() {
  background(0);
  float cx = width / 2.0;
  float cy = height - 70.0;
  float outer = radiusFor(MAX_RANGE_CM);

  noFill();
  stroke(50, 180, 70);
  strokeWeight(2);
  for (int cm = 10; cm <= 40; cm += 10) {
    float radius = radiusFor(cm);
    arc(cx, cy, radius * 2, radius * 2, PI, TWO_PI);
  }

  for (int angle = 0; angle <= 180; angle += 30) {
    line(cx, cy, pointX(outer, angle), pointY(outer, angle));
  }

  textSize(16);
  fill(100, 230, 110);
  noStroke();
  for (int cm = 10; cm <= 40; cm += 10) {
    text(cm + " cm", cx + radiusFor(cm) - 20, cy - 8);
  }
  for (int angle = 30; angle < 180; angle += 30) {
    text(angle + " deg", pointX(outer + 23, angle) - 22,
         pointY(outer + 23, angle));
  }

  stroke(255, 55, 55);
  strokeWeight(5);
  for (int angle = 0; angle <= 180; angle++) {
    float distance = targets[angle];
    if (Float.isNaN(distance) || distance > MAX_RANGE_CM ||
        millis() - targetTimes[angle] > TARGET_AGE_MS) continue;
    float radius = radiusFor(distance);
    line(pointX(radius, angle), pointY(radius, angle),
         pointX(min(radius + 16, outer), angle),
         pointY(min(radius + 16, outer), angle));
  }

  if (lastPacketAt > 0 && millis() - lastPacketAt < 2000) {
    stroke(65, 255, 95);
    strokeWeight(4);
    line(cx, cy, pointX(outer, currentAngle), pointY(outer, currentAngle));
  }

  noStroke();
  fill(0);
  rect(0, height - 49, width, 49);
  fill(100, 230, 110);
  textSize(20);
  String distanceText = Float.isNaN(currentDistance) ? "No echo" :
                        nf(currentDistance, 0, 1) + " cm";
  text("Angle: " + currentAngle + " deg", 25, height - 17);
  text("Distance: " + distanceText, 260, height - 17);
  textSize(14);
  if (lastPacketAt > 0 && millis() - lastPacketAt >= 2000) {
    text("No recent serial data", width - 230, height - 19);
  } else {
    text(connectionMessage, width - 300, height - 19);
  }
}
