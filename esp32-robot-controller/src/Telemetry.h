#pragma once
#include "Safety.h"
#include "WirelessControl.h"
void beginTelemetry();
void publishTelemetrySafety(const RobotSafety& safety);
void telemetryDashboardUrl(char* destination, unsigned int capacity);
void telemetrySerialSensors(uint32_t id);
bool telemetryTakeMotorRequest(WirelessRequest& request);
void telemetryCompleteMotorRequest(const WirelessReply& reply);
uint32_t telemetryMotorToken();
