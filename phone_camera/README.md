# Phone camera → local Python / VLM

**Version 1.4:** front-camera streaming, fullscreen animated anime face, synchronized Kokoro mouth cues, and LLM/MCP controls. See [phone face setup](../phone_camera/FACE.md).

Run from the workspace root. Keep the phone on the same Wi-Fi and start the
Jerry Phone Camera app. Put its complete current viewer URL in `url.txt`.
No cloud service, camera firmware, or model download is needed.

## Phone speaker, flashlight and GPS

Install the updated [Jerry Phone Camera 1.4 APK](../android-phone-camera/dist/jerry-phone-camera.apk)
on the phone. Updating restarts its stream: tap **Start streaming**, then put
the new full viewer link in the workspace `url.txt`. Launch `./run_phone_jerry.sh`.

The dashboard's **Phone** panel provides:

- **Phone speaker / Computer speaker**: choose where Jerry's spoken replies
  play. Phone camera sessions default to the phone speaker; other sessions
  default to the computer. The existing Kokoro voice is synthesized on the PC
  and sent as PCM WAV to the phone. Set the phone's media volume above zero.
- **Flashlight on / Flashlight off**: changes the rear camera's torch while
  video continues. The button is disabled if the phone reports no torch.
- **Enable GPS / Disable GPS**: controls location updates. First tap **Enable
  GPS** in the Android app and allow location while it is visible. The panel
  shows latitude, longitude, accuracy, provider and fix age; a fix older than
  15 seconds is labeled stale. Approximate permission may provide only a coarse
  network position. GPS indoors can be unavailable or inaccurate.

Ask **“Where am I?”**, **“Where are you?”**, or **“What is my GPS location?”**
in Jerry's conversation panel. These read the phone's location evidence and
work with local routing, including offline mode. No address is invented from
coordinates, and GPS is not used as an indoor room or obstacle sensor.

**Speak replies** enables speech as before. **Stop speaking** cancels queued
speech and requests cancellation on the phone. The dashboard reports playback
state, routing and phone media volume; accepting an audio upload alone is not
reported as completed playback. A phone playback failure is shown rather than
silently sending the audio to the laptop. The dropdown lets you select the
computer explicitly. `TTS_OUTPUT_TARGET=phone|computer|auto` sets the startup
choice in `AURA/.env`.

The private stream link also authorizes audio, torch and enabled location
access. Keep it private on a trusted LAN. No external service is needed for
phone controls. The Android app's **Stop streaming** releases camera/torch,
speaker playback and location updates together. Location is opt-in each stream
session; no background location permission or microphone permission is added.

Programmatic access uses the same reloadable URL file:

```python
from phone_camera.control import PhoneClient, location_summary

phone = PhoneClient()
phone.set_torch(True)
print(location_summary(phone.status()))
phone.set_torch(False)
# phone.play_audio(mono_float32_array, 24000)
# phone.stop_audio()
```

For verification:

```bash
.venv-jerry/bin/python -m unittest discover -s android-phone-camera/tests -p 'test_*.py' -v
QT_QPA_PLATFORM=offscreen .venv-jerry/bin/python -m pytest AURA/tests/test_phone_controls.py AURA/tests/test_phone_panel.py -q
```

## Jerry's integrated dashboard, VLM, depth and LLM

Launch the existing AURA dashboard with the phone as its camera:

```bash
./run_phone_jerry.sh
```

The RGB preview, Moondream visual questions, Depth Anything V2 depth preview,
and existing LLM response pipeline all use AURA's shared camera buffer.
Ask a visual question in the dashboard, or use the terminal:

```bash
.venv-jerry/bin/python AURA/main.py --phone-camera --cli
.venv-jerry/bin/python AURA/main.py --phone-camera --no-speak --text "What do you see?"
```

The configured LLM provider is reused. Add `--offline` for local routing and
local VLM responses without a hosted LLM call. Existing local model weights
are reused. Depth is relative near/far information, not a calibrated distance
sensor. The phone input does not enable physical motor control.

For smoother live depth, select `DEPTH_DEVICE=auto`, `DEPTH_INPUT_SIZE=280`
and `DEPTH_MAX_FPS=30` in `AURA/.env`. This uses CUDA when available and
trades some fine detail for faster inference. The map is still resized to the
camera's full dimensions. `DEPTH_SMOOTHING=true` and `DEPTH_SMOOTH_ALPHA=0.65`
reduce display flicker while leaving raw depth predictions intact. The depth
preview reports actual update FPS, processing time, device and frame age.

`--camera-url URL` overrides the URL file; `--camera-url-file /path/to/url.txt`
selects a different file. Both imply phone input. These options also work when
launching `AURA/main.py` from inside `AURA/`. For persistent configuration in
`AURA/.env`, use `CAMERA_SOURCE=phone`; optional `CAMERA_URL` and
`CAMERA_URL_FILE` provide the same overrides. Without a phone selection,
AURA continues to use its configured webcam.

Frame IDs and receive timestamps reach the existing VLM evidence and depth
interfaces. The adapter clears disconnected or stale video, and reconnects
using the current URL file. Capture continues during slow inference.

The standalone depth viewer accepts the same phone options:

```bash
.venv-jerry/bin/python realtime_depth_app/main.py --phone-camera
.venv-jerry/bin/python realtime_depth_app/main.py --phone-camera --headless 5
```

For YAML configuration set `source.type: phone`, with optional `source.url`
or `source.url_file`. Relative YAML paths resolve against the depth app root;
the default phone URL file is always the workspace's `url.txt`. Use a new
calibration profile and camera intrinsics for the phone if you enable metric
measurements or undistortion; an old webcam profile is not transferable.

## Check video on the PC

```bash
.venv-jerry/bin/python -m phone_camera --seconds 10 --save /tmp/phone-frame.jpg
.venv-jerry/bin/python -m phone_camera --seconds 60 --preview
```

The check prints the decoded resolution, frame rate, connection count and last
error. `--preview` opens an OpenCV window; Q closes it. `--url` can override
`url.txt`, and accepts either the viewer link or its `/stream` endpoint.
Dependencies are NumPy, OpenCV and Pillow, already available in `.venv-jerry`.

## Use with any local VLM

```python
from phone_camera import PhoneCamera

with PhoneCamera() as camera:       # Reads project url.txt.
    while True:
        snapshot = camera.read(timeout=8, max_age=1.0)
        image = snapshot.to_pil()   # RGB PIL.Image for a VLM.
        # answer = your_model.query(image, "What do you see?")
        # Or use snapshot.bgr: uint8 OpenCV array shaped (height, width, 3).
        break
```

One background thread continuously reads and decodes video. Only its newest
frame is retained, so slow inference skips intermediate images. `read()` returns
an owned copy and can wait for a newer image with `after_id=previous.frame_id`.
PIL conversion explicitly changes BGR to RGB. Timestamps and IDs can be attached
to inference results to identify the source image.

On disconnect, the last frame is cleared and the connection retries. `url.txt`
is reloaded on each attempt, allowing a new app session's token to be picked up.
No frame older than `max_age` at read time is returned. This age measures local
PC reception, not camera exposure or end-to-end network latency. If the phone
stops sending, `read()` times out rather than silently returning stale footage.
Use the context manager to stop and close the reader after inference.

## Existing local Moondream model

A separate command connects this reader to the existing Moondream engine and
configuration in `moondream-live-vqa/`. It verifies camera access before loading
the installed weights; capture stays active while inference is busy.

```bash
.venv-jerry/bin/python -m phone_camera.vlm --question "Describe what you see."
.venv-jerry/bin/python -m phone_camera.vlm --question "What obstacles are visible?" --repeat
```

`--repeat` takes the latest fresh frame after each answer. Ctrl+C stops it.
This is a camera/inference command; it sends no motor commands. Existing local
model settings and offline loading behaviour are reused. This does not change
the existing VQA GUI's camera selector; use the command above for phone input.

## Verification

```bash
python3 -m unittest discover -s tests/phone_camera -v
```

The socket tests exercise decoding, BGR/RGB conversion, independent copies,
skipping frames during slow consumption, stale frame rejection, corrupt JPEGs,
and reconnecting using a changed token in a URL file. They use a real local HTTP
server. A live phone check still requires a reachable current stream URL.

## Password-protected sharing from other networks

The read-only sharing server publishes one public HTTPS viewer through the
installed `cloudflared` client. Viewers sign in with the sharing password.
Only video and a basic live/offline status are exposed; the phone's original
private URL, GPS, audio, flashlight and face-control endpoints are not proxied.

1. Start streaming in the Android app and put its **complete Copy link URL**
   in the workspace `url.txt`. The phone must be reachable from this computer.
2. Store the chosen password in `phone_camera/.share/password` with mode `600`.
   This directory is ignored by Git. Passwords are not command-line arguments.
3. From the project root run:

   ```bash
   .venv-jerry/bin/python -m phone_camera.share
   ```

4. Share the printed HTTPS address and the password. The current address is
   also saved in `phone_camera/.share/public_url.txt`.
5. Keep the computer, phone stream and sharing process running. Ctrl+C stops
   the viewer and its owned tunnel. Sign out revokes that browser's session.

A restarted phone stream can be connected by updating `url.txt`; the reader
reloads it on reconnect. Updating the phone source does not restart the tunnel.
`--url-file /path/to/source.txt` selects another source file. `--local` serves
only local HTTP for testing, without a public tunnel; the public mode uses
Secure, HttpOnly session cookies, eight-hour sessions and login rate limiting.
The listener binds only to `127.0.0.1` and public requests arrive through the
HTTPS tunnel. No router port forwarding is configured.

The URL is a temporary Quick Tunnel hostname, **not a permanent public IP**.
It changes when a new tunnel is created, and has no uptime guarantee. A fixed
hostname requires a configured named tunnel/domain. See
[Cloudflare Quick Tunnel documentation](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/).

Verify sharing authentication with:

```bash
.venv-jerry/bin/python -m unittest discover -s tests/phone_camera -p test_share.py -v
```
