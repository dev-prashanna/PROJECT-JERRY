# ESP32 robot project: errors and fixes

Notes from firmware bring-up. No Wi-Fi passwords are stored here.

| Symptom | What we found / what to do |
|---|---|
| Dashboard only partially loaded with `ERR_INCOMPLETE_CHUNKED_ENCODING` (2026-12-13) | After stable power was restored, status APIs responded but Chrome received an incomplete chunked dashboard. The compressed page now uses a fixed Content-Length response and `Cache-Control: no-store`; the port-80 send timeout is 5 seconds. The independent control server and motor watchdog deadlines are unchanged. |
| Board unreachable and repeatedly restarting (2026-12-13) | USB serial showed repeated `Brownout detector was triggered` followed by `rst:0xc (SW_CPU_RESET)`. This is a power stability fault, so Wi-Fi cannot stay up. Test the ESP32 alone on a reliable USB cable/supply with external loads disconnected, then restore peripherals individually. Check the supply and wiring under Wi-Fi load; do not disable brownout detection to hide the resets. |
| Serial output repeated `pi/sensors`, but no distances appeared | Those lines were topic labels, not distance values. Check the actual serial payload/JSON and the firmware’s `[ranges]` output. |
| DHT11 temperature stayed unavailable | Trying alternate pins did not make it reliable. DHT was removed from this firmware; it no longer reads or reserves a DHT pin. |
| Dashboard showed `front invalid` and motors `disarmed` | This is the safety interlock. Both sonars need fresh valid readings; ARM needs three readings each with raw and filtered clearance ≥6 cm. Either raw range <4 cm, invalid/missing echo, or stale data stops and disarms. |
| Front range returned `echo_timeout` / `out_of_range` | The flashed firmware currently uses front TRIG/ECHO GPIO4/34 and rear GPIO15/32. The latest status showed front echo timeouts, so motion remained blocked. Check sensor power, common ground, echo level shifting, pin wiring, and sensor aim; don’t bypass the interlock. |
| Wireless commands timed out | The ESP32 initially reported Wi-Fi disconnected and `0.0.0.0`. It later joined `Prakash 2g` at `192.168.1.89` after its reconnect attempt; the HTTP status endpoint then responded. Allow time for association and read the board’s Wi-Fi diagnostics before treating a timeout as a motor/code fault. Wi-Fi signal and packet delivery were intermittent. |
| Dashboard repeatedly said `Control connection lost` despite live telemetry (2026-12-13) | Chrome control requests exceeded the 250 ms deadline while the board's motor mailbox took only 0–2 ms. A failed final STOP also hid the original error. Direct browser control now uses a persistent WebSocket on port 81; telemetry polls once a second as in the reference `robot.ino`. STOP acknowledgements allow 3 seconds; movement deadlines and board expiry remain unchanged. After flashing with verified hashes, Chrome had 1 timeout in 30 probes at the movement deadline and no failures in 6 probes with the normal PING/STOP budget. Wi-Fi delay can still stop movement; router distance/interference was not isolated. Motors were not driven during validation. |
| Serial query/upload said `/dev/ttyUSB0` was busy | Arduino’s serial monitor held the CP2102 port. Close the monitor before using USB control or flashing. Reopening USB can reset the ESP32, so keep one serial session open when observing Wi-Fi startup. |
| Flash stopped responding early in the write | One upload failed at 2%; retrying the same image completed and verified hashes. Don’t call a flash successful until esptool reports hash verification. |
| Forward/backward direction was reversed | The reference sketch’s method is forward HIGH/LOW on both motor channels, backward LOW/HIGH; pivots reverse one side. Keep this truth table while using the installed pin map below. Physical wheel direction still needs confirmation. |
| Copying all pins from `robot.ino` caused conflicts | The old sketch assigns pins for different hardware, including motor enables and I²C that overlap this build’s wiring. Keep the installed map; don’t copy its pin numbers wholesale. |

## Current pin map

- L298N: ENA GPIO5, IN1/IN2 GPIO18/19; ENB GPIO23, IN3/IN4 GPIO21/22.
- Front HC-SR04: TRIG GPIO4, ECHO GPIO34.
- Rear HC-SR04: TRIG GPIO15, ECHO GPIO32.
- Each ultrasonic sensor has its own median-of-three filter; raw near readings
  stop immediately. Other sensors from `robot.ino` are not used.
