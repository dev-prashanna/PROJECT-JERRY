# App 1.4 validation — 2026-12-13

The signed APK at `dist/jerry-phone-camera.apk` builds with Android SDK 35,
uses package `org.jerry.phonecamera`, versionCode 5 / versionName 1.4, and passes
APK v1/v2/v3 signature verification. It retains the existing local signing key.
The APK hash and size are recorded in `dist/release.json`.

Host verification passed:

- 70 tests across AURA end-to-end, TTS, phone controls/panel, Python camera,
  performance timing, bounded speech backend and actual MCP stdio handshake.
- Two additional AURA tests verify combined audio/performance delivery and
  preservation of animation through a normal agent response.
- Six existing Java/Python HTTP integration tests verify streaming and legacy
  audio, torch and location controls.
- Following the last Python changes, all 16 affected phone control/backend/MCP
  tests passed again. Python compilation checks passed.

Android API 36 emulator verification used explicitly simulated front and rear
cameras, with the app selecting **front** and reporting unmirrored output.
A real locally synthesized 5.375-second Kokoro utterance produced 91 cues using
model phoneme durations. Runtime samples observed closed/open/rest/round/small/
wide mouth shapes, happy-to-shy expression timing, and 91 distinct received
camera frames during speech. This frame count is a sampling observation, not a
camera frame-rate benchmark or a measured audiovisual sync error.

Expression changes/expiry, gestures, invalid timeline rejection before playback
replacement, speaker-route completion, and cancellation/reset passed. Camera
and playback continued across Home; reopening retained the same utterance and
advanced playback position. No AndroidRuntime crash was logged during checks.
The neutral and affectionate face renderings were visually inspected.

An actual MCP client exercised get_status, set_expression, gesture, speak and
reset_face against the emulator. Kokoro loaded locally and a multi-expression
speech request reached preparing -> playing -> completed. Model logs did not
corrupt the MCP protocol. Cancellation during synthesis, queue bounds and late
result suppression were exercised by host tests.

Detailed runtime reports, real WAV/timing files and screenshots are under the
ignored local directory `outputs/phone_face_validation/`.

The user's physical phone was **not connected, updated, or tested** in this
session, as requested. Physical sound quality, perceived lip sync, front-camera
orientation and Wi-Fi performance remain to be checked after installation.
The emulator used a disabled host audio sink; speaker completion/route checks
are Android runtime evidence, not a listening assessment.
