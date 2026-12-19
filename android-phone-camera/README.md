# Jerry Phone Camera

## Version 1.5: public sharing link

The phone controls now include an editable **Password-protected public camera link** and **Copy public link**. Share this HTTPS link with remote viewers; the password is checked by the computer sharing server, not stored in the APK. **Copy PC link** remains the private LAN source used by Jerry and must not be shared publicly. Keep the computer and phone stream running. Update the public link field when a new tunnel is started; copying a link does not create a tunnel. See [password-protected sharing](../phone_camera/README.md#password-protected-sharing-from-other-networks).


**Version 1.4:** front-camera streaming, fullscreen animated anime face, synchronized Kokoro mouth cues, and LLM/MCP controls. See [phone face setup](../phone_camera/FACE.md).

Version **1.3** adds Jerry dashboard controls for phone speaker output,
flashlight and opt-in GPS. Install the updated APK with the same signing key,
start streaming again, and replace the PC's `url.txt` with the new video link.
See [dashboard controls](../phone_camera/README.md#phone-speaker-flashlight-and-gps).

Jerry synthesizes speech on the PC and uploads mono PCM16 WAV to the phone;
the app selects the built-in speaker and reports playback state and confirmed
route. The phone's media volume is respected. Stop speaking cancels playback.
Flashlight changes are applied on the camera thread without restarting video.
For GPS, tap **Enable GPS** in the visible Android app and grant location;
the dashboard then reports the fix, accuracy, provider and age. Location
updates stop with the stream, and start disabled for a new stream session.
No microphone or background-location permission is needed.

Control endpoints under the private viewer URL:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `controls` | Version, torch, audio and location status |
| POST | `torch/on`, `torch/off` | Rear-camera flashlight |
| POST | `audio` | Play mono PCM16 WAV, 8–48 kHz, at most 120 s and 8 MiB |
| POST | `audio/stop` | Cancel phone speech |
| POST | `location/on`, `location/off` | Start/stop permitted location updates |

All POSTs require `X-Jerry-Control: 1`; audio also requires `Content-Type:
audio/wav` and a bounded Content-Length. These controls use the existing
private URL, grant no CORS access, and expose no unauthenticated discovery.
The older camera-only endpoints remain compatible. The private link now
authorizes controls and location as well as video, so keep it private.

Version 1.3 validation: host Java/Python HTTP tests passed, the signed APK built
successfully, and the API 36 emulator exercised native speaker routing,
background playback, speech cancellation, torch on/off and GPS with injected
emulator coordinates. Version 1.3 was also installed on the connected physical
phone (23129RAA4G): live 640×480 video, flashlight toggle and restoration,
Kokoro speech completed on the confirmed built-in speaker, and a live location
fix were verified over Wi-Fi. That location fix reported approximately 119 m
accuracy, so it is an approximate position. Android emulator GPS
injection may be reported by Android as a non-mock GPS provider; host fixtures
explicitly mark their synthetic locations as mock.

A standalone Android 6+ camera app for streaming to Jerry's Linux PC over the
local network. Includes a signed, locally built APK in `dist/jerry-phone-camera.apk`.
No account, cloud service, audio capture, or desktop app is required.

## Install and use

1. Copy `dist/jerry-phone-camera.apk` to your Android phone and open it. Android
   may ask you to allow installation from that browser or file manager.
2. Connect the phone and computer to the same Wi-Fi network.
3. Open **Jerry Phone Camera**, tap **Start streaming**, and allow camera access.
4. Open the full URL displayed in the app on the computer. **Copy video link**
   copies it to the phone clipboard. The random link changes each time you start.
5. Start streaming while the app is visible. You can then press Home or Back,
   switch apps, or lock the screen. A camera foreground service keeps the same
   server and video link alive. Stop using the app button or notification action.
   Allow notification permission to make the notification controls accessible.

The phone serves a viewer, multipart MJPEG video, snapshots and status on port
8080. Given the full viewer address `http://PHONE_IP:8080/RANDOM_TOKEN/`:

- viewer: that address
- video: append `stream`
- snapshot: append `capture`
- status JSON: append `status`

The PC's browser or VLC can consume the stream. Existing project Python reader:

```bash
python3 esp32-cam-streamer/stream.py stream --url 'http://PHONE_IP:8080/RANDOM_TOKEN/stream'
```

For OpenCV, pass that full stream URL to `cv2.VideoCapture`. Do not use the
reader's `--ip` shortcut or capture command; those assume the ESP32's ports and
endpoint layout. No robot motor commands or firmware changes are involved.

## Behaviour and limits

Version 1.4 defaults to the front camera (rear selectable while stopped), selecting the preview size nearest 640x480, with JPEG
quality 65 and requests the advertised camera mode closest to fixed 30 FPS.
Every available camera frame is encoded, without the old 10 FPS time gate. Actual rate depends on the
phone and Wi-Fi. Frames are kept in memory; the app does not record video.
The HTTP server holds only the latest frame, bounds client workers, and closes
all clients on Stop. Local HTTP is unencrypted; anyone with the random URL and
network access can view it. Use a trusted LAN and do not forward the port.
A guest network with client isolation can prevent PC access. If the phone
changes networks, stop and restart to update its displayed IP. Android can still
stop capture when camera access is revoked, another app takes the camera, the
app is force-stopped, or the vendor terminates its process. It does not silently
restart camera capture after a process kill; open the app and tap Start again.
On phones that aggressively restrict background apps, choose No restrictions
for this app in battery settings if streaming stops despite the notification.

## Build

Needs JDK, Python 3, Android SDK platform 35 and build-tools 35.0.0, with no
Gradle or downloaded dependencies:

```bash
./android-phone-camera/build.sh
```

Set `ANDROID_SDK_ROOT` if your SDK is not at `~/Android/Sdk`. The build signs the
APK with a local development key stored in `build/local-signing.p12`. Keep that
key to install future updates without uninstalling. This is a sideload build,
not a Play Store release.

## Verify

```bash
python3 -m unittest discover -s android-phone-camera/tests -v
```

This host integration test uses actual HTTP sockets, verifies the private link,
viewer, status, capture, multipart JPEG decoding and shutdown with an active
stream. Requires Pillow. Physical phone capture and Wi-Fi access still need
validation on the user's phone.

Local validation: APK signature verification passed. Installed and launched in
an Android API 36 emulator with its simulated rear camera. The PC received and
decoded a 640x480 snapshot, fetched camera status, and opened the live multipart
stream. The existing Python reader consumed 20 frames; it also emitted a
shutdown-thread exception in its own HTTP cleanup, so use the browser viewer
for the initial phone test. This app has not yet been tested on a physical phone.


## Background streaming implementation (1.1)

A camera-type foreground service owns camera capture, HTTP serving, a partial
CPU wake lock and a Wi-Fi performance lock. Camera callbacks and JPEG encoding
run on a dedicated HandlerThread. Its own offscreen EGL surface drains camera
preview frames even after the activity surface is destroyed. The activity binds
to this service and displays sampled JPEG previews; it releases only its binding
when hidden. Returning does not reopen the camera or regenerate the token.
Stop releases camera, network clients, EGL objects and both power locks.
The service uses START_NOT_STICKY, respecting camera foreground-start rules.

Android foreground service requirements:
https://developer.android.com/develop/background-work/services/fgs/service-types

Version 1.1 validation: built and verified the APK signature, then installed on
the connected physical phone. In the API 36 emulator, a single MJPEG connection
continued delivering decoded 640x480 frames across Home, activity return, Back,
screen off and screen on, with the same token and increasing frame count. Stop
closed the HTTP listener and released the CPU wake lock. Host HTTP regression
tests passed. Physical-phone background validation awaits tapping Start on the
phone, since that phone blocks injected touch events.


## Smoother streaming (1.2)

The original phone stream measured 7.7 FPS on the local Wi-Fi. Version 1.2
removes the 100 ms encoding gate, requests an advertised capture mode near
30 FPS, and reuses JPEG encoding storage. The visible phone preview refreshes
up to 30 times per second instead of four. Socket output is coalesced per frame
and the kernel send buffer is limited to reduce queued stale video for slow
receivers. The latest-frame policy remains in effect. Status now includes
measured camera publishing `fps` and `frame_bytes`; this is distinct from the
frame rate a particular PC receives. A 30 FPS request is not a guarantee.

Measure delivered performance after starting the updated app and replacing
`url.txt` with its current viewer URL:

```bash
python3 android-phone-camera/tests/measure_stream.py --seconds 10
```

This decodes every received JPEG and reports delivered FPS and inter-frame gaps.
Gap measurements are receiver timing, not an end-to-end camera latency estimate.

Version 1.2 validation: host HTTP regression tests and APK signature verification
passed. Reinstalled on the physical phone and copied the APK to Downloads.
The API 36 emulator delivered 30.1 FPS at 640x480 over five seconds (median gap
33.5 ms; p95 41.0 ms). Background connection tests passed again across Home,
Back and screen off/on. The previous physical-phone Wi-Fi baseline was 7.7 FPS;
the phone disconnected before a post-update physical benchmark could complete.
These measurements use different sources, so no physical-phone speedup is claimed.
