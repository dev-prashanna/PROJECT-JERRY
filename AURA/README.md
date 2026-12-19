# JERRY — Multimodal Voice Assistant for Robotics

JERRY is a hybrid voice assistant that listens (Whisper STT), reasons (Codex
with AURA MCP tools), sees (Moondream-2 VLM), and speaks (Kokoro-82M TTS)
— orchestrated by a bounded, observable state machine and presented through a
PySide6 dashboard.

```
mic ─► Whisper ─► Codex ─► AURA MCP tools ─► response ─► Kokoro ─► speakers
                         │
                         └─ camera · faces · objects · depth · memory · robot
```

## Quick start

The desktop camera panel includes a left, center and right depth grid and an explicitly started rover navigator. It uses fresh relative depth to rank directions, requires both filtered and raw front ultrasonic distance of at least 60 cm before a 120 ms forward pulse, and stops after 0.6 seconds of cumulative turns without a confirmed forward path. The ESP32 IR sensor independently blocks forward travel. The navigator stays stopped until **Start rover navigation** is pressed; **STOP rover** requests an immediate stop. Set `VBMD_ROBOT_URL` to the rover address before launching. `LLM_RESPONSE_TEMPERATURE` controls the configurable LLM spoken reply path; the Codex reply backend uses prompt guidance instead of a temperature parameter.

```bash
cd AURA
pip install -r requirements.txt -r requirements-desktop.txt   # inside a venv; see docs/SETUP.md
cp .env.example .env                                              # add GROQ_API_KEY
python3 main.py --demo --no-speak          # scripted acceptance run
python3 main.py --text "What do you see?"  # one text turn
python3 main.py --cli                      # interactive terminal
python3 main.py --gui                      # PySide6 dashboard
```

## What each mode does

| Command | Behaviour |
|---|---|
| `main.py --text "…"` | one text command, prints the response, exits |
| `main.py --cli` | interactive REPL (text in, spoken replies out) |
| `main.py --gui` | desktop dashboard: chat, live camera, system monitor |
| `main.py --demo` | runs the three acceptance interactions + offline probe |
| `--no-speak` / `--no-listen` | disable TTS / microphone (useful headless) |
| `--offline` | force the local deterministic router, no cloud calls |
| `--router {llm,deterministic,auto,compare}` | override routing mode |
| `--strategy {auto,full,direct}` | response-composition strategy |

## Architecture at a glance

* `config/` — typed settings (defaults → `.env` → environment → overrides),
  shared model registry. Secrets are never logged.
* `src/speech/` — audio capture, VAD segmentation, Whisper STT, Kokoro TTS,
  non-blocking playback.
* `src/perception/` — camera manager (OpenCV, blank-frame detection), frame
  buffer with id-tagged snapshots, image preprocessing, Moondream-2 engine.
* `src/intelligence/` — Groq client (with fallbacks, timeouts, budget),
  deterministic + LLM intent router, prompt builder, response generator with
  hallucination auditing, conversation memory.
* `src/memory/` — Multimodal Memory System: persistent consent-aware facts,
  faces and objects (SQLite + vector index) plus the Persistent Episodic &
  Conversational Memory layer — a durable event log, FTS5 + semantic hybrid
  retrieval and camera-free historical visual recall. See
  [docs/MMS_OVERVIEW.md](docs/MMS_OVERVIEW.md).
* `src/orchestrator/` — the `AIAgent` state machine, tool registry, bounded
  job scheduler, pydantic schemas, `build_agent()` bootstrap.
* `src/gui/` — PySide6 dashboard (thread-safe via a signal bridge), including
  a Memory panel for browsing stored memories and the recent conversation log.
* `scripts/` — environment inspection, per-model verification, benchmarks
  (`benchmark_pipeline.py`, `benchmark_memory.py`, `benchmark_pecm.py`).
* `tests/` — 338 tests including a fully faked end-to-end acceptance suite and
  the hardware-free MMS + PECM suites (`tests/memory/`).

Details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[docs/MMS_INTEGRATION.md](docs/MMS_INTEGRATION.md).

## Design principles

1. **The cloud proposes, the orchestrator disposes.** The LLM only emits a
   `RoutePlan`; the agent validates it against an allow-list before running any
   tool.
2. **Every answer is traceable.** Visual answers carry a `frame_id`, timestamp
   and inference timing; routing decisions record intent, tool and confidence.
3. **Bounded everything.** Queues, timeouts, token budgets, retries and memory
   are capped; the pipeline degrades gracefully (offline router, direct
   responses) instead of hanging.
4. **One wiring path.** `build_agent()` is the only way components are
   assembled — GUI, CLI, demo and tests all use it.

## Hardware notes (this machine)

Measured on an RTX 4060 Laptop (8 GB VRAM), Python 3.12, CUDA 13 torch with
the CUDA-12 CT2 preload fix (`src/utils/device_manager.py`):

| Stage | Typical latency |
|---|---|
| Whisper small.en (GPU) | ~100–500 ms / utterance |
| Groq `openai/gpt-oss-120b` routing | ~640–730 ms |
| Moondream-2 warm inference | ~530–880 ms (≈4.2 GB VRAM) |
| Kokoro-82M synthesis | RTF ≈ 0.01–0.31 (GPU) |
| Full text turn (general) | ~0.8–1.6 s |
| Full visual turn | ~1.5–5.6 s (incl. VLM) |

Reproduce with `python3 scripts/benchmark_pipeline.py`. More in
[docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Known hardware caveat

On this laptop the webcam's **privacy shutter is engaged**
(`/dev/video0` reports `privacy=1`, read-only via `v4l2-ctl`), so captured
frames are uniformly black. AURA detects this and surfaces a warning in the
GUI and logs. Toggle the physical switch to enable live visual demos; the
benchmark script falls back to a synthetic test card automatically.

## Tests

```bash
python3 -m pytest tests/ -q          # 170 tests, ~7 s, no GPU/network needed
```

## Troubleshooting

See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) for camera, CUDA,
audio-device and Groq-key issues.

## Phone face and main LLM

Run `../run_phone_jerry.sh` from this directory, or `./run_phone_jerry.sh` from the
workspace root. In the dashboard choose **Phone speaker**, keep **Speak replies**
and **LLM expressions** enabled, and type or speak to Jerry. The configured main
reply LLM selects emotion, intensity and blush in the same request as its answer;
Kokoro generates the voice and phoneme mouth timing. The phone applies both using
its audio playback position. Metadata stays out of the transcript and memory.
Missing/invalid model emotion falls back to local text rules.

**Camera emotion** uses a local ONNX classifier on recent front-camera face
crops. A short, uncertain expression cue reaches the same reply request and
can influence its words, tone and animated face. It runs on a separate CPU
worker; see the [facial-expression guide](docs/FACE_EMOTION.md).

The **Phone & face** panel shows connection, front/rear camera, live expression,
playback, and the last reply's expression source. It includes manual face, blush,
blink/wink/reset controls and **Test LLM reply**, which uses the normal conversation
flow. No separate MCP process is needed for dashboard speech. See the
[complete phone face guide](../phone_camera/FACE.md).

## Local Codex control

The GUI also starts a private Unix socket bridge for the AURA MCP server and `aura-ctl` CLI. See [AURA local control bridge](aura_mcp/README.md) for commands, memory semantics and the Codex registration block.

AURA defaults to routing locally transcribed speech and typed messages through
the installed Codex CLI. Codex uses its current CLI model
configuration and can call the AURA MCP camera, depth, robot and memory tools.
The final reply returns through the existing conversation panel and Kokoro TTS
path. The call runs on AURA's pipeline worker, so the Qt event loop remains
responsive. `AURA_AGENT_BACKEND=legacy` keeps the earlier router and generator.
The Codex agent may only enroll a pending face after the current speaker states
their own name; unknown visual samples expire after two minutes.

Memory now has four structured compartments: persons, objects, places/scenes,
and knowledge. AURA MCP exposes `memory_search_compartment` and an upsert tool
for each compartment, a compartment deletion tool, and vision identification
and pending enrollment tools. The memory panel can delete compartment records.
Image references are saved under the private memory asset directory only after
enrollment. Embedding search compares vectors only within the same model and
dimension; text-only knowledge and scene records use the local hash embedder.
