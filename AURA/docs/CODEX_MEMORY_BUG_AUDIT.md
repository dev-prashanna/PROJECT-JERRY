# Codex and multimodal memory bug audit

Audited 2026-12-16. This file is the fix checklist for the second pass. Each
item describes a concrete failure in the current code, its reproduction, and
the expected result. Status is updated after implementation and verification.

## B1 — Scene updates erase spatial and depth details

**Where:** `aura_mcp/service.py`, `memory_upsert_scene`.

**Reproduction:** Insert a scene with `spatial_context` and `depth_summary`, then
upsert the same `record_id` with only a new description and
`capture_current=False`. The service passes `{}` for both omitted fields, so
the store overwrites the original values.

**Expected:** Omitted fields retain their existing values. Explicit empty
objects clear them. **Status:** Fixed; regression test added.

## B2 — Legacy forget leaves compartment copies

**Where:** `src/memory/engine.py`, `delete_memory`.

**Reproduction:** Enroll a person or object, or migrate an existing legacy
record, then delete the legacy entity through the memory panel or legacy MCP
delete tool. The matching `compartment_persons` or `compartment_objects` row
survives. Deleting a legacy fact similarly leaves a copied knowledge row.
Face or object recognition can therefore recall data the user forgot.

**Expected:** Legacy entity/fact deletion also removes its compartment copy and
owned snapshot. **Status:** Fixed; regression test added.

## B3 — Object identification skips a configured but unloaded VLM

**Where:** `aura_mcp/service.py`, `vision_identify_object`.

**Reproduction:** Invoke object identification while `agent.vlm` exists but
`is_loaded` is false. The code does not call `ask`, so it returns an unknown
object with an empty description even though the VLM can load on demand.

**Expected:** Invoke the configured VLM and retain its description when it
returns usable evidence. **Status:** Fixed; regression test added.

## B4 — Multi-face selection is bound to a different frame

**Where:** `aura_mcp/service.py`, `vision_identify_person`.

**Reproduction:** The first call sees two faces and returns their observation
IDs. A second call with one of those IDs captures a new frame. Observation IDs
include the frame digest, so any movement makes the selected ID invalid.

**Expected:** A selected ID resolves against the cached frame and detections
from the first call, within the pending-state timeout. **Status:** Fixed; regression test added.

## B5 — Demoted knowledge directives stay active

**Where:** `aura_mcp/service.py`, `memory_upsert_knowledge`.

**Reproduction:** Upsert a `directive`, then update the same record ID as a
`fact`. The directive cache refresh only runs when the new kind is
`directive`, leaving the old instruction in subsequent Codex prompts.

**Expected:** Any update of a current or former directive refreshes the cache.
**Status:** Fixed; regression test added.

## B6 — Editing a visual scene replaces its visual embedding

**Where:** `src/memory/compartments.py`, `CompartmentMemory.upsert`.

**Reproduction:** Insert a scene with a supplied environment embedding and
model ID. Update only its description by record ID. The generic text embedding
path runs whenever `embedding` is omitted, replacing the visual vector and
model ID with `hash-embed-v1`. Future visual matching fails.

**Expected:** Preserve an existing visual embedding on a text-only update.
Recompute a text embedding when the existing record uses the text model.
**Status:** Fixed; regression test added.

## B7 — Replacing a scene snapshot leaves the old private file

**Where:** `aura_mcp/service.py`, `memory_upsert_scene`.

**Reproduction:** Save a scene with `capture_current=True`, then update the
same record with another capture. The row points to the new image, while the
old image remains in the private asset directory. A failed upsert can also
leave the newly captured image without a record.

**Expected:** Remove unreferenced owned snapshots after replacement or a
failed upsert. **Status:** Fixed; regression test added.

## B8 — Text search misses scenes with visual embeddings

**Where:** `src/memory/compartments.py`, `CompartmentMemory.search`.

**Reproduction:** Upsert a scene with a visual embedding and description, then
search `places_scenes` using the description text. Search creates a hash text
vector and drops every row whose vector model differs, even if its label or
description contains the query.

**Expected:** Text query falls back to keyword matching for rows with a
different embedding model. Explicit vector queries stay model restricted.
**Status:** Fixed; regression test added.

## B9 — Object identification skips VLM before warmup creates it

**Where:** `aura_mcp/service.py`, `vision_identify_object`.

**Reproduction:** Invoke object identification immediately after agent start,
before the background warmup assigns `agent.vlm`. The service sees `None` and
skips VLM analysis entirely.

**Expected:** Lazily obtain the configured VLM and ask it about the frame.
**Status:** Fixed; regression test added.

## B10 — Legacy MCP fact edits bypass the compartment copy

**Where:** `aura_mcp/service.py`, `memory_update` and `memory_delete`.

**Reproduction:** A migrated legacy fact exists in `knowledge` under its fact
ID. `memory_update` supersedes the legacy fact but leaves the old compartment
value searchable. `memory_delete` calls the store directly, bypassing the
engine cleanup added for B2, and also leaves the old compartment row.

**Expected:** Supersede moves the knowledge copy to the new fact ID with the
new value; delete removes it. **Status:** Fixed; regression test added.

## B11 — Codex turns do not learn durable facts

**Where:** `src/orchestrator/agent.py`, `_finish_turn`.

**Reproduction:** Tell Codex "My name is Priya" while automatic fact learning is
enabled. The Codex record has no legacy route plan, so the fact-learning branch
is skipped. A later query cannot retrieve the name from structured memory.

**Fix:** Learn explicit facts locally for completed Codex turns and synchronize
the knowledge compartment. Codex context retrieval now includes relevant
compartment knowledge without a synchronous Gemini selection call. **Status:**
Fixed; memory and Codex route regression tests added.

## B12 — Duplex Codex turns stay in the listening state

**Where:** `src/orchestrator/state_machine.py`, `ALLOWED`.

**Reproduction:** Enable duplex, then submit a text command or already
transcribed utterance. The Codex handler requests `LISTENING → INTERPRETING`,
which the state machine rejects; subsequent generation and speech transitions
also fail.

**Fix:** Allow `LISTENING → INTERPRETING` for a turn whose transcript is already
available. **Status:** Fixed; duplex Codex route regression test added.

## B13 — Phone preview competes with perception for CPU/GPU time

**Where:** `src/gui/camera_panel.py`, local depth configuration.

**Reproduction:** With the phone streaming around 30 FPS, the dashboard
renders every preview frame, updates face overlay at 10 FPS, and runs depth
at up to 30 FPS. The GUI process used about 261% CPU and 5.7 GiB GPU memory
in the observed session. The phone stream itself delivered 22.6 FPS with
10.8 ms average ping, so local processing was a major source of delay.

**Fix:** Cap preview near 15 FPS, skip duplicate frames, cap face overlay at
5 FPS, and cap depth at 8 FPS in the local configuration. **Status:** Fixed;
live restart and comparison pending.

## B14 — Cancelled Codex turns surface an exception

**Where:** `src/orchestrator/agent.py`, `_handle_codex_text`.

**Reproduction:** Barge in while a Codex turn finishes. `_finish_turn` checks
the cancelled operation and raises, which escapes the Codex handler into the
scheduler log.

**Fix:** Mark the turn cancelled, avoid speech and memory writes, and return
the listener to its ready state. **Status:** Fixed; route regression test added.

## B15 — Completed index jobs are reported as pending

**Where:** `src/memory/store.py`, `counts_ex`.

**Reproduction:** After the indexer completes all work, the status still shows
620 `pending_index_jobs` because it counts every job row, including completed
ones. Direct SQL inspection showed zero rows with `status='pending'`.

**Fix:** Count only pending rows in the status summary. **Status:** Fixed;
regression assertion added.

## B16 — Duplex ambient noise extends speech and cancels replies

**Where:** `src/speech/duplex_listener.py`, `_on_frame`.

**Reproduction:** The live listener captured speech but often waited for its
20-second hard limit before dispatch. With background input around 0.008 RMS,
the old voice detector used `level >= fixed_threshold OR level >= 3×noise_floor`.
It classified too much room noise as speech, then triggered barge-in during
Codex generation, cancelling speech output. The phone control endpoint showed
completed playback and no phone audio error when audio was actually sent.

**Fix:** Use the shared adaptive VAD and a 0.012 minimum threshold. Surface the
input device and level in status. If the microphone cannot start, keep duplex
disabled and restore the push-to-talk button. Synchronize the dashboard toggle
with MCP changes and identify duplex as using the laptop microphone. **Status:**
Fixed; ambient-noise regression test added. After restart, two live duplex
turns completed with two Whisper transcriptions, two Kokoro utterances, two
phone audio chunks, and no barge-ins. The phone reported completed playback
with no audio error. A phone microphone input is a separate missing feature
in the current Android app.

## B17 — Empty duplex capture displays a false error and cuts off speech

**Where:** `src/orchestrator/agent.py` and `src/speech/duplex_listener.py`.

**Reproduction:** A live push-to-talk utterance transcribed as "Hey what's
up?". During Codex response generation, the duplex listener called barge-in
after 0.35 seconds of sound and cancelled the reply. The follow-up capture
transcribed to an empty string, so the dashboard showed "Sorry, I could not
understand what you said" even though the first transcript was valid.

**Fix:** Continuous-listener empty captures are ignored without a user-facing
error. Barge-in requires active audio playback, 0.60 seconds of sustained
speech, and a stronger threshold. Sounds during response generation can queue
as another turn without cancelling the current answer. **Status:** Fixed;
regression tests cover both cases. The full suite passed **474 tests**. After
the live restart, an empty duplex transcript was logged and ignored while the
dashboard remained in `LISTENING`.

## B18 — Short questions wait behind slow voice turns

**Where:** `src/orchestrator/codex_bridge.py` and
`src/speech/duplex_listener.py`.

**Reproduction:** Live Whisper transcriptions took 0.1–0.6 seconds, but a
simple spoken question took roughly 13 seconds from transcript to completed
response. Camera questions took longer. The Codex bridge used the global
medium reasoning effort for every voice turn, and duplex could hold a noisy
capture for up to 20 seconds before submitting it. The GUI emitted its final
response only after phone audio had finished playing, making a correct answer
appear even later in the conversation panel.

**Fix:** Use low reasoning effort for voice turns while preserving Codex's
selected model and all MCP tools. It can be overridden with
`JERRY_CODEX_VOICE_REASONING_EFFORT`. Shorten the duplex silence endpoint to
0.45 seconds and bound one capture to 12 seconds. Log capture durations for
future diagnosis. **Status:** Fixed; CLI argument and capture-bound regression
tests added. A local low-effort Codex reply completed in about 7 seconds. The
GUI now displays the complete text as soon as Codex returns, while Kokoro and
phone playback continue; an event-order regression test covers this path. The
full suite passed **476 tests** after the capture and CLI changes, and focused
tests passed after the display timing change. In the live restart, a 0.90-second
utterance transcribed in 0.35 seconds and Codex returned in 10.60 seconds.

## Verification

Regression cases are in `tests/memory/test_compartments.py` and cover scene
partial updates, embedding preservation, snapshot cleanup, text fallback,
legacy entity/fact deletion, cold VLM use, cached face selection, directive
demotion, and legacy MCP fact edits. The AURA test suite, including the stdio
MCP tests, passed after the first audit fixes: **467 passed, 1 dependency
warning**. The final suite, including B11–B15, passed **471 tests, 1 dependency
warning**. `git diff --check` and Python compilation also passed.

The duplex pass completed **472 tests, 1 dependency warning** before restarting
the live dashboard.
