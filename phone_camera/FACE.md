# Jerry phone face (app 1.4)

## Version 1.5: public sharing link

The phone controls now include an editable **Password-protected public camera link** and **Copy public link**. Share this HTTPS link with remote viewers; the password is checked by the computer sharing server, not stored in the APK. **Copy PC link** remains the private LAN source used by Jerry and must not be shared publicly. Keep the computer and phone stream running. Update the public link field when a new tunnel is started; copying a link does not create a tunnel. See [password-protected sharing](README.md#password-protected-sharing-from-other-networks).


The phone displays a fullscreen anime face while its **front camera** streams
unmirrored video to Jerry. Kokoro runs on the computer, and the phone plays the
result on its built-in speaker. Mouth shapes follow phoneme duration cues and
the phone's actual AudioTrack playback position. No cloud synthesis is needed.

## Install later

The signed APK is `android-phone-camera/dist/jerry-phone-camera.apk`.
It uses the existing development signing key and updates app 1.3 in place.
When the phone is connected with USB debugging authorized:

```bash
adb devices -l
adb -s PHONE_SERIAL install -r android-phone-camera/dist/jerry-phone-camera.apk
adb -s PHONE_SERIAL shell am start -n org.jerry.phonecamera/.MainActivity
```

Or copy the APK to the phone and open it. Tap **Controls → Start streaming**,
allow camera access, and use **Copy link** to put the new private viewer URL in
the workspace's `url.txt`. The URL changes after a stream restart. Keep the
phone and computer on the same trusted Wi-Fi.

Tap the face to show/hide controls. Camera selection is editable when streaming
is stopped. A mirrored local preview is optional; the PC feed stays unmirrored.
The face keeps the screen awake while the activity is visible. Streaming and
speaker playback continue through the existing foreground service when hidden;
face animation resumes at the current playback position when reopened.

Controls include an expression picker, intensity, blush, blink, wink, reset,
Stop speaking, camera preview, and opt-in GPS. Phone media volume still applies.

## Use with ordinary Jerry conversations

```bash
./run_phone_jerry.sh
```

Phone speech now retains Kokoro's phonemes and predicted durations and delivers
one audio/timeline package per spoken response or streamed sentence. Pauses close
the mouth. With **LLM expressions** enabled in the dashboard's **Phone & face**
panel (the default), the existing main reply LLM selects facial emotion, intensity
and blush while composing the same response. No second sentiment model or extra
LLM request is used. Hidden delivery metadata is removed before chat display,
conversation memory and speech, including when model tokens arrive incrementally.
The selected expression is applied with the response audio, using the phone's
playback clock. Agent states also drive listening and thinking modes.

When the model omits or supplies invalid delivery metadata, direct/offline answers
use the existing phrase/emoji rules. Turning off **LLM expressions** also uses
that fallback. Those rules are a heuristic rather than contextual sentiment
understanding. **Speak replies** in Voice controls enables/disables speech;
**Phone speaker** selects the phone. Stop speaking cancels queued playback and
closes the mouth.

The Phone & face panel reports camera, playback, active expression and the last
reply's expression source/timing method. Choose an expression, intensity and blush
and click **Apply face**, or use **Blink**, **Wink**, and **Reset face**. The next
spoken response applies its own expression. **Test LLM reply** submits a short
greeting through the ordinary conversation scheduler and main model, enabling
Speak replies and LLM expressions. It is available when a face-capable phone is
connected and phone output is selected. It does not use a separate speech queue.

Set `TTS_PHONE_FACE_EMOTIONS=false` in `AURA/.env` to default to local expression
rules. This integration reuses the configured `LLM_PROVIDER` / `LLM_MODEL` and
Kokoro voice. The existing 1.4 Android app needs no further update.

Facial expression is independent of vocal acting. Kokoro supports voice and speed
selection here; arbitrary emotional vocal delivery is not promised. Timing without
model durations is explicitly reported as `audio_energy` (approximate mouth motion).
Normal Kokoro timing is reported as `kokoro_durations`.

## Connect your LLM through MCP

Use `config/jerry/phone-face-mcp.toml` as the Codex MCP configuration snippet, or
configure another MCP client with:

```json
{
  "mcpServers": {
    "jerry_phone_face": {
      "command": "/bin/bash",
      "args": ["/home/prashanna/Documents/PROJECT VBMD/run_phone_face_mcp.sh"]
    }
  }
}
```

The server uses `.venv-jerry` and the existing local Kokoro weights/voice settings.
It reads `url.txt` on each new job, pinning that entire job to one phone session.
For a separate test phone, set `JERRY_PHONE_URL` in the MCP server's environment.
Model output/logging goes to stderr, preserving MCP stdout framing.

| Tool | Parameters / behavior |
|---|---|
| `get_status` | Optional `utterance_id`; connection, phone, playback and retained job status |
| `speak` | `text`, optional `emotion`, `intensity`, `blush`, `voice`, `speed`; OR `segments` |
| `set_expression` | `emotion`, `intensity`, `blush`, `duration_s`, `gaze_x`, `gaze_y` |
| `gesture` | `name`: blink, wink_left, wink_right, blush, look_left, look_right, look_up, look_center |
| `stop_speaking` | Cancel this server's queued/preparing work and current phone playback |
| `reset_face` | Restore neutral/idle expression without cancelling speech |

Call `speak` with:

```json
{"text":"You came back!","emotion":"happy","intensity":0.8,"blush":0.35}
```

Or make emotion change at a spoken phrase boundary:

```json
{
  "segments": [
    {"text":"I missed you.","emotion":"sad","intensity":0.5},
    {"text":"I'm so glad you're here!","emotion":"happy","intensity":0.8,"blush":0.5}
  ]
}
```

Supported emotions: neutral, happy, excited, sad, crying, angry, annoyed,
surprised, confused, shy, affectionate, sleepy, thinking. Intensity/blush are
0–1; gaze coordinates are -1–1. Expression duration 0 holds until replaced;
positive durations (up to 300 s) expire. A speech timeline applies its expression
when it begins; a manual expression can override it during playback. Gestures
briefly overlay the current expression. Reset does not cancel speaking mouth cues.

`speak` returns immediately with an utterance ID and `queued` state. Poll
`get_status(utterance_id)` for `preparing`, `playing`, `completed`, `cancelled`,
or `failed`. Completion requires phone-confirmed speaker playback. Requests are
bounded to 2000 characters, 32 segments, 120 seconds audio, four pending jobs,
and 64 retained results. Speed is 0.5–2.0. An unsupported voice fails the job.

Use one speech controller at a time. AURA and MCP have independent local queues;
speech from another controller supersedes active phone playback and is reported
as an interruption. Network failures do not replay an uncertain utterance. Model
inference already in progress cannot be instantly aborted, but cancellation
prevents its result from being uploaded or played.

## Python and HTTP

```python
from phone_camera.control import PhoneClient
phone = PhoneClient()
phone.set_expression('shy', intensity=.7, blush=.8, duration_s=4)
phone.gesture('wink_left')
phone.reset_face()
```

`FaceBackend` in `phone_camera.backend` provides the same asynchronous synthesis
queue without MCP. Existing camera/audio/torch/GPS endpoints remain compatible;
controls still report `api_version: 1`, with additional `face_api_version: 1`.
`camera_facing`, `stream_mirrored`, and `face` expose active state.

New authenticated POST endpoints under the existing private viewer URL:

- `face`: JSON expression, gesture, mode, or reset command, maximum 4 KiB.
- `speech`: `application/x-jerry-speech`; 4-byte big-endian metadata byte length,
  UTF-8 JSON metadata (maximum 1 MiB), then mono PCM16 WAV (maximum 8 MiB).
  Metadata includes `utterance_id`, `expression`, `cues`, optional `expressions`,
  and `timing_source`. Audio and its complete timeline are validated before
  replacing playback. Cues are bounded, ordered, nonoverlapping, and within WAV
  duration. All mutations require `X-Jerry-Control: 1` and the private URL token.

## Build and verify

```bash
./android-phone-camera/build.sh
.venv-jerry/bin/python -m unittest discover -s android-phone-camera/tests -p 'test_*.py' -v
.venv-jerry/bin/python -m unittest discover -s tests/phone_camera -v
QT_QPA_PLATFORM=offscreen .venv-jerry/bin/python -m pytest AURA/tests/test_tts.py AURA/tests/test_phone_controls.py AURA/tests/test_phone_panel.py AURA/tests/test_end_to_end.py -q
```

`android-phone-camera/tests/check_face.py` exercises a running phone/emulator with
real Kokoro WAV/timing files: expressions and expiry, timed emotion changes,
playback-driven visemes, continued video, invalid timeline rejection and
cancellation. It requires explicit URL, WAV, performance JSON and report paths.
Physical-phone appearance, sound and measured lip-sync accuracy must be checked
on the device after installation; emulator checks do not establish those.
