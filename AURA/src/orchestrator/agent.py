"""AURA's multimodal agent: the orchestrator that owns the whole pipeline.

State machine (see :mod:`src.orchestrator.state_machine`)::

    IDLE → LISTENING → TRANSCRIBING → INTERPRETING
         → [CAPTURING → PERCEIVING]           (visual requests only)
         → GENERATING → SPEAKING → IDLE

The cloud LLM only *proposes* a route; this class validates it, executes
only allow-listed tools, and keeps every stage bounded and observable.

Public entry points:

* :meth:`AIAgent.handle_text`     – text in, spoken-ready text out (testable)
* :meth:`AIAgent.handle_recording`– audio in, adds the STT stage
* :meth:`AIAgent.run_voice_turn`  – full listen → speak cycle
* :meth:`AIAgent.status`          – everything the GUI needs to render
"""

from __future__ import annotations
from src.utils.cancellation import (Operation, OperationCancelled, checkpoint,
                                    operation_scope, commit_guard)

import re
import threading
import time
from typing import Any, Callable, Iterator, Optional

from config.settings import Settings, get_settings
from src.intelligence.conversation_memory import ConversationMemory
from src.intelligence.intent_classifier import IntentRouter, RouteDecision
from src.intelligence.response_generator import ResponseGenerator
from src.orchestrator.schemas import (
    Intent,
    RequestRecord,
    RoutePlan,
    ToolResult,
    VisualEvidence,
    MEMORY_CAMERA_INTENTS,
    MEMORY_INTENTS,
    VISUAL_INTENTS,
    VISUAL_RECALL_INTENTS,
)
from src.orchestrator.scheduler import Job, PipelineScheduler
from src.orchestrator.state_machine import State, StateMachine
from src.orchestrator.tools import ToolContext, _name_from_transcript, build_registry
from src.utils.exceptions import AURAError, OfflineError, StaleFrameError
from src.utils.logger import get_logger
from src.utils.metrics import REGISTRY, RequestMetrics, StageTimer

log = get_logger("agent")

#: Default persona prepended to every response-generation prompt.
#: AURA is a small home robot: spoken, brief, honest, never hallucinating
#: what the camera saw.  Replaced wholesale only if a caller already set
#: ``generator.system_prompt``.
PERSONA_SYSTEM_PROMPT = """You are JERRY, the conversational voice of a small home robot.

How you speak:
- You are heard, not read: answer in plain spoken English, usually 1-3 short
  sentences unless the user asks for detail.
- No markdown, no lists, no code, no emojis. Contractions are fine.
- Warm, direct and honest. Say "I don't know" instead of guessing.
- Never invent what the camera saw — only describe observations you were given,
  and say so when you cannot see anything.
- If the user interrupts you, stop and listen; never repeat yourself unless asked.
- Keep facts about the user's private life private; use them only when asked.
"""

#: Proactive prompt submitted after a long silence (idle curiosity).
#: The "[pass]" reply means "nothing worth saying" and is never spoken.
CURIOSITY_PROMPT = (
    "Idle curiosity check: glance through the camera and, only if something "
    "genuinely worth mentioning has changed or appeared, remark on it in ONE "
    "short natural sentence. If nothing notable, reply with exactly [pass]."
)

#: Sentence boundary for streamed speech: punctuation followed by whitespace.
_SENTENCE_RE = re.compile(r"[.!?…]+[\"'”’)\]]*\s+")

#: Hard cap so a stream without sentence punctuation still gets spoken.
_MAX_SENTENCE_BUF = 240


class AIAgent:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        camera=None,
        stt=None,
        tts=None,
        player=None,
        router: Optional[IntentRouter] = None,
        response_generator: Optional[ResponseGenerator] = None,
    ):
        self.settings = settings or get_settings()
        self.sm = StateMachine()
        self.memory = ConversationMemory(max_turns=self.settings.orchestrator.memory_turns)
        self.camera = camera
        self.stt = stt
        self.tts = tts
        self.player = player
        self.phone_face_emotions = bool(getattr(self.settings.tts, "phone_face_emotions", True))
        self.face_emotion_enabled = bool(getattr(self.settings.camera, 'face_emotion_enabled', True))
        self.face_emotion = None
        self.face_overlay = None

        self.router = router or IntentRouter()
        self.generator = response_generator or ResponseGenerator()
        # Default persona unless a caller supplied one already.
        if not getattr(self.generator, "system_prompt", None):
            self.generator.system_prompt = PERSONA_SYSTEM_PROMPT
        self.vlm = None  # lazily loaded (GPU)
        self._warm_thread: threading.Thread | None = None

        self.memory_engine = None
        if getattr(self.settings, "memory", None) and self.settings.memory.enabled:
            try:
                from src.memory.engine import MultimodalMemoryEngine

                # The engine needs the chat client for LLM fact extraction
                # and episode summaries; without it only the deterministic
                # patterns ever run.
                self.memory_engine = MultimodalMemoryEngine(
                    self.settings.memory,
                    llm_client=getattr(self.generator, "client", None),
                    allow_cloud=not self.settings.orchestrator.offline,
                )
                self.memory_engine.initialize()
            except Exception as exc:  # noqa: BLE001 - memory must never block AURA
                log.warning("memory engine init failed: %s", exc)
                self.memory_engine = None

        self.ctx = ToolContext(
            camera=self.camera,
            memory=self.memory,
            tool_timeout=self.settings.orchestrator.tool_timeout_s,
            system_status_fn=self.status,
            memory_engine=self.memory_engine,
        )
        # Voice-bar tools (speaker target, view toggles, stop) need these.
        self.ctx.player = self.player
        self.ctx.controls = self
        self.registry = build_registry(self.ctx)
        self.scheduler = PipelineScheduler(
            handler=self._execute_job,
            queue_size=self.settings.orchestrator.queue_size,
            drop_oldest=True,
        )

        self._last_record: Optional[RequestRecord] = None
        self._last_metrics: Optional[RequestMetrics] = None
        # Name waiting on a "yes" after we offered to remember the speaker's
        # face; consumed (or dropped) by the very next turn.
        self._pending_face_enrollment: Optional[str] = None
        self._lock = threading.RLock()
        self._running = False
        self._speaking = threading.Event()
        self._listeners: dict[str, list[Callable[..., None]]] = {
            "state": [], "transcript": [], "route": [], "response": [],
            "error": [], "log": [],
        }
        self._offline_reason: Optional[str] = None
        self._codex_user_text = ''
        self._codex_turn_active = False
        self._codex_bridge = None
        if self.settings.orchestrator.agent_backend == 'codex':
            from src.orchestrator.codex_bridge import CodexBridge
            self._codex_bridge = CodexBridge(timeout_s=self.settings.orchestrator.codex_timeout_s)

        # -- full-duplex mode -------------------------------------------
        #: True when the always-on microphone listener owns the input path.
        self.duplex_enabled: bool = bool(self.settings.orchestrator.duplex_enabled)
        #: DuplexListener, wired by bootstrap; None in headless/test setups.
        self.duplex: Optional[Any] = None
        #: Per-turn cancellation for the streaming-speech loop.  Replaced at
        #: the start of every turn so an interrupt can never cancel the next
        #: one.
        self._turn_cancel = threading.Event()
        #: Timestamp of the last completed turn — drives idle curiosity.
        self._last_activity = time.monotonic()
        self._pinned_context: str = ""
        self._mcp_directives: list[str] = []
        self._curiosity_stop = threading.Event()
        self._curiosity_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # events
    # ------------------------------------------------------------------
    def on(self, event: str, callback: Callable[..., None]) -> None:
        self._listeners.setdefault(event, []).append(callback)

    def _emit(self, event: str, *args: Any, **kwargs: Any) -> None:
        for cb in self._listeners.get(event, ()):
            try:
                cb(*args, **kwargs)
            except Exception:  # pragma: no cover - listeners must not break the pipeline
                log.exception("listener for %s failed", event)

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def start(self, warm_models: bool = True) -> None:
        if self._running:
            return
        self._running = True
        self.scheduler.start()
        if self.sm.state != State.IDLE:
            self.sm.try_transition(State.IDLE, "agent started")
        else:
            self._emit("state", self.sm.snapshot())
        self.sm.on_transition(lambda tr: self._emit("state", tr))

        if self.camera is not None and self.settings.camera.enabled:
            try:
                self.camera.start()
            except AURAError as exc:
                log.warning("camera failed to start: %s", exc)
                self._emit("error", str(exc))
        if self.face_overlay is not None:
            self.face_overlay.start()
        if self.face_emotion is not None:
            self.face_emotion.start()

        if warm_models:
            self._warm_thread = threading.Thread(
                target=self._warm_models, name="aura-warmup", daemon=True
            )
            self._warm_thread.start()
        self._start_curiosity()
        if self.duplex is not None and self.duplex_enabled:
            try:
                self.duplex.start()
                if self.sm.state == State.IDLE:
                    self.sm.try_transition(State.LISTENING, "duplex active")
            except Exception as exc:  # noqa: BLE001 - mic must not block startup
                log.warning("duplex listener failed to start: %s", exc)
        log.info("agent started (mode=%s, router=%s)",
                 self.mode, self.router.mode)

    def _warm_models(self) -> None:
        """Load local models once, off the critical path."""
        try:
            if self.stt is not None:
                self.stt.load()
                log.info("STT ready")
        except Exception as exc:  # noqa: BLE001
            log.warning("STT warmup failed: %s", exc)
        try:
            if self.tts is not None:
                self.tts.load()
                log.info("TTS ready")
        except Exception as exc:  # noqa: BLE001
            log.warning("TTS warmup failed: %s", exc)
        try:
            self.vlm = self._get_vlm()
            self.ctx._vlm = self.vlm
            self.vlm.load()
            log.info("VLM ready")
        except Exception as exc:  # noqa: BLE001
            log.warning("VLM warmup failed: %s", exc)

    def shutdown(self, timeout_s: float = 5.0) -> None:
        if not self._running:
            return
        self._running = False
        log.info("agent shutting down")
        self._stop_curiosity()
        if self.face_emotion is not None:
            self.face_emotion.stop(timeout_s=2.)
        if self.face_overlay is not None:
            self.face_overlay.stop(timeout_s=2.)
        if self.duplex is not None:
            try:
                self.duplex.stop(timeout_s=2.0)
            except Exception:  # pragma: no cover - listener is best-effort
                pass
        if self._warm_thread is not None and self._warm_thread.is_alive():
            self._warm_thread.join(timeout=timeout_s)
        self._warm_thread = None
        try:
            self.stop_speaking()
        except Exception:  # pragma: no cover
            pass
        self.scheduler.shutdown(timeout_s=timeout_s)
        if self.camera is not None:
            try:
                from src.perception.depth_service import stop_depth_service

                stop_depth_service(self.camera)
            except Exception:  # pragma: no cover - depth is optional
                pass
            try:
                self.camera.close()
            except Exception:  # pragma: no cover
                log.exception("camera close failed")
        if self.stt is not None:
            try:
                self.stt.close()
            except Exception:  # pragma: no cover
                pass
        if self.vlm is not None:
            try:
                self.vlm.unload()
            except Exception:  # pragma: no cover
                pass
            self.vlm = None
        if self.memory_engine is not None:
            try:
                self.memory_engine.shutdown()
            except Exception:  # pragma: no cover
                log.exception("memory engine shutdown failed")
        try:
            self.sm.try_transition(State.SHUTDOWN, "shutdown")
        except Exception:  # pragma: no cover
            pass
        log.info("agent stopped")

    # ------------------------------------------------------------------
    # idle curiosity
    # ------------------------------------------------------------------
    def _start_curiosity(self) -> None:
        if not self.settings.orchestrator.curiosity_enabled:
            return
        if self._curiosity_thread is not None and self._curiosity_thread.is_alive():
            return
        self._curiosity_stop.clear()
        self._curiosity_thread = threading.Thread(
            target=self._curiosity_loop, name="aura-curiosity", daemon=True
        )
        self._curiosity_thread.start()

    def _stop_curiosity(self) -> None:
        self._curiosity_stop.set()
        thread = self._curiosity_thread
        self._curiosity_thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def _curiosity_loop(self) -> None:
        """After a long silence, glance around and maybe say something."""
        while not self._curiosity_stop.wait(1.0):
            try:
                if not self._curiosity_should_fire():
                    continue
                # Rate-limit: the fired turn itself resets _last_activity.
                self._last_activity = time.monotonic()
                log.info("idle curiosity: checking the scene")
                job = self.submit_text(
                    {"transcript": CURIOSITY_PROMPT, "speak": True, "internal": True}
                )
                job.done.wait(timeout=120.0)
            except Exception:  # noqa: BLE001 - curiosity must never kill itself
                log.exception("curiosity loop failed")

    def _curiosity_should_fire(self) -> bool:
        if not self._running or not self.settings.orchestrator.curiosity_enabled:
            return False
        if not self.duplex_enabled or self.offline:
            return False
        if self.camera is None or not self.settings.camera.enabled:
            return False
        if self.sm.state not in {State.IDLE, State.LISTENING} or self.is_busy:
            return False
        idle = time.monotonic() - self._last_activity
        return idle >= max(5.0, float(self.settings.orchestrator.curiosity_interval_s))

    def __enter__(self) -> "AIAgent":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.shutdown()

    # ------------------------------------------------------------------
    # mode / status
    # ------------------------------------------------------------------
    @property
    def mode(self) -> str:
        if self._codex_bridge is not None:
            return "online"
        if self.settings.orchestrator.offline or not self.settings.llm.available:
            return "offline"
        return "online"

    @property
    def offline(self) -> bool:
        return self.mode == "offline"

    def status(self) -> dict[str, Any]:
        from src.utils.device_manager import gpu_snapshot

        gpu = gpu_snapshot()
        return {
            "state": self.sm.state.value,
            "mode": self.mode,
            "agent_backend": self.settings.orchestrator.agent_backend,
            "offline_reason": self._offline_reason,
            "router": self.router.mode,
            "response_strategy": self.settings.orchestrator.response_strategy,
            "queue": self.scheduler.status(),
            "camera": self.camera.info() if self.camera else {"status": "not configured"},
            "stt": self.stt.status() if self.stt else {"status": "not configured"},
            "tts": self.tts.status() if self.tts else {"status": "not configured"},
            "vlm": self.vlm.status() if self.vlm else {"status": "not loaded"},
            "player": self.player.status() if self.player else {"status": "not configured"},
            "face_emotion": self.face_emotion.status() if self.face_emotion else {"running": False, "enabled": False},
            "duplex": (
                {**self.duplex.status(), "enabled": self.duplex_enabled}
                if self.duplex is not None
                else {"enabled": self.duplex_enabled, "running": False}
            ),
            "gpu": gpu.get("nvsmi", {}),
            "vram": gpu.get("cuda", {}),
            "llm": {
                "model": self.settings.llm.model,
                "fallback": self.settings.llm.fallback_model,
                "configured": self.settings.llm.available,
            },
            "memory_turns": len(self.memory),
            "memory": self.memory_engine.status() if self.memory_engine else {"enabled": False},
            "last_error": self._last_record.error if self._last_record else None,
            "last_response": self.memory.last_response,
        }

    # ------------------------------------------------------------------
    # voice pipeline
    # ------------------------------------------------------------------
    def start_listening(self) -> None:
        if self.sm.state == State.SPEAKING:
            self.stop_speaking()
        if self.sm.state == State.IDLE:
            self.sm.transition(State.LISTENING, "user interaction started")
        self._emit("state", self.sm.history[-1])

    def listen_once(self, seconds: Optional[float] = None):
        """Push-to-talk: record one utterance and return the Recording."""
        from src.speech.audio_capture import AudioCapture

        if self.stt is None:
            raise AURAError("no STT engine configured")
        self.start_listening()
        capture = AudioCapture(self.settings.stt)
        try:
            capture.open()
            if seconds:
                rec = capture.record_for(seconds)
            else:
                rec = capture.record_utterance()
        finally:
            capture.close()
        self.sm.try_transition(State.TRANSCRIBING, "utterance captured")
        self._emit("state", self.sm.history[-1])
        return rec

    # ------------------------------------------------------------------
    # full-duplex control
    # ------------------------------------------------------------------
    def set_duplex(self, enabled: bool) -> dict[str, Any]:
        """Enable/disable the always-on microphone listener.

        Called by the dashboard's duplex toggle (and by bootstrap when
        ``DUPLEX_ENABLED`` is set).  Safe to call repeatedly; the resting
        state becomes LISTENING while duplex is on.
        """
        enabled = bool(enabled)
        self.duplex_enabled = enabled
        if self.duplex is None:
            # Headless/test setup: nothing owns the microphone.
            return {"enabled": enabled, "running": False}
        if enabled:
            self.duplex.start()
            if not self.duplex.running:
                self.duplex_enabled = False
                return {**self.duplex.status(), "enabled": False}
            if self.sm.state == State.IDLE:
                self.sm.try_transition(State.LISTENING, "duplex enabled")
        else:
            self.duplex.stop()
            if self.sm.state == State.LISTENING:
                self.sm.try_transition(State.IDLE, "duplex disabled")
        if self.sm.history:
            self._emit("state", self.sm.history[-1])
        log.info("duplex %s", "enabled" if enabled else "disabled")
        return {**self.duplex.status(), "enabled": enabled}

    def submit_recording(self, recording) -> Job:
        """Queue a duplex-captured utterance (bounded; never blocks the mic)."""
        self.scheduler.start()
        return self.scheduler.submit(recording)

    def _streaming_enabled(self, speak: bool, internal: bool = False) -> bool:
        """Sentence-level streaming only on the duplex path.

        Push-to-talk keeps the original generate-then-speak flow so its
        metrics and timings stay byte-for-byte stable; internal turns
        (idle curiosity) must see the whole reply before deciding to speak.
        """
        return bool(
            speak
            and not internal
            and self.duplex_enabled
            and self.tts
            and self.player
            and callable(getattr(self.generator, "generate_stream", None))
        )

    def handle_recording(self, recording, metrics: Optional[RequestMetrics] = None, speak: bool = True) -> RequestRecord:
        """Audio → text → full text pipeline."""
        if self.stt is None:
            raise AURAError("no STT engine configured")
        metrics = metrics or REGISTRY.new(f"rec_{int(time.time() * 1000)}")
        if self.sm.state in {State.IDLE, State.LISTENING}:
            self.sm.try_transition(State.TRANSCRIBING, "processing recording")
            self._emit("state", self.sm.history[-1])
        with StageTimer(metrics, "whisper_transcribe"):
            # Capture/duplex already endpointed this clip. A second Silero pass
            # was discarding short, valid utterances before Whisper decoded them.
            result = self.stt.transcribe(recording.samples, recording.sample_rate,
                                         vad_filter=False, metrics=None)
        metrics.stages["whisper_transcribe"] = metrics.stages.get("whisper_transcribe", 0.0)
        metrics.flags["audio_duration_s"] = round(recording.duration_s, 3)
        metrics.flags["capture_to_text_s"] = round(max(0., time.time() -
            (recording.started_at + recording.duration_s)), 3)
        self._emit("transcript", result.text, result)
        log.info("transcript: %r (Whisper %.0f ms, capture-to-text %.0f ms)",
                 result.text, result.latency_s * 1000,
                 metrics.flags["capture_to_text_s"] * 1000)
        metrics.flags["transcript"] = result.text

        if not result.ok:
            log.info("ignoring empty transcript (%s)", result.error or "no speech")
            self.sm.try_transition(State.IDLE, "empty transcript")
            if self.duplex_enabled:
                # Duplex rests in LISTENING, never IDLE.
                self.sm.try_transition(State.LISTENING, "duplex: listening again")
            # A continuous listener will occasionally dispatch room noise.
            # That is not a failed user request and must not replace a valid
            # transcript/reply in the conversation panel with an error.
            if getattr(recording, "device", "") != "duplex":
                self._emit("error", _empty_transcript_message(recording, result))
            return RequestRecord(transcript="", error="empty transcript")

        return self.handle_text(
            result.text,
            metrics=metrics,
            speech_started_at=recording.started_at,
            speech_ended_at=recording.started_at + recording.duration_s,
            speak=speak,
        )

    def handle_text(
        self,
        transcript: str,
        metrics: Optional[RequestMetrics] = None,
        speech_ended_at: Optional[float] = None,
        speech_started_at: Optional[float] = None,
        speak: bool = True,
        internal: bool = False,
    ) -> RequestRecord:
        """Text command → routed, grounded, (optionally) spoken response."""
        observation = None
        if not internal and self.face_emotion_enabled and self.face_emotion is not None:
            observation = self.face_emotion.snapshot()
            if observation is not None:
                observation.pop('observed_at', None)
        if not internal and self.phone_face_emotions:
            face = getattr(self, 'phone_face', None)
            if face is not None:
                from src.perception.face_emotion_service import phone_pose
                visual_pose = phone_pose(observation)
                if visual_pose is None:
                    face.react(transcript)
                else:
                    face.react(transcript, visual_pose=visual_pose)
        if self._codex_bridge is not None:
            return self._handle_codex_text(
                transcript, metrics=metrics, speech_ended_at=speech_ended_at,
                speak=speak, internal=internal, face_observation=observation,
            )
        metrics = metrics or REGISTRY.new(f"txt_{int(time.time() * 1000)}")
        metrics.flags["speech_ended_at"] = speech_ended_at
        record = RequestRecord(transcript=transcript, mode=self.mode)
        if observation is not None:
            record.metadata['face_observation'] = observation
        record.metadata['phone_face_enabled'] = bool(
            self.phone_face_emotions and speak and getattr(self.player, 'output_target', '') == 'phone')
        if internal:
            record.metadata["internal"] = True
        # Fresh cancellation scope for this turn (barge-in targets it).
        turn_cancel = self._turn_cancel = threading.Event()
        self.ctx.turn_transcript = transcript
        metrics.start("route")

        try:
            checkpoint()
            # -- routing ------------------------------------------------
            if self.sm.state in {State.IDLE, State.TRANSCRIBING, State.LISTENING}:
                self.sm.try_transition(State.INTERPRETING, "routing")
            decision = self._face_enrollment_followup(transcript)
            if decision is None:
                decision = self._route(transcript, metrics)
            checkpoint()
            record.plan = decision.plan
            self._emit("route", decision)
            metrics.stop("route")
            metrics.flags.update(
                {
                    "intent": decision.plan.intent.value,
                    "router": decision.router,
                    "tool": decision.plan.tool,
                    "route_confidence": decision.plan.confidence,
                    "requires_camera": decision.plan.requires_camera,
                }
            )

            # -- tool execution (visual path) --------------------------
            if decision.plan.is_visual:
                self._run_visual_tools(record, decision.plan, metrics)
            elif (
                decision.plan.requires_camera
                and decision.plan.intent in MEMORY_CAMERA_INTENTS
            ):
                self._run_memory_vision_tools(record, decision.plan, metrics)
            elif decision.plan.tool not in {"respond_directly", "analyze_camera", "describe_scene"}:
                self._run_tool(record, decision.plan, metrics)

            checkpoint()
            self._apply_memory_tool_effects(record, decision.plan, metrics)

            if decision.plan.tool == "repeat_last_response" and self.memory.last_response:
                record.response = self.memory.last_response
                record.response_strategy = "repeat"
                metrics.flags["intent"] = Intent.REPEAT_RESPONSE.value

            # -- response ----------------------------------------------
            # Tools can supply a complete reply without invoking the LLM.
            # They still need to pass through GENERATING before speech/IDLE.
            if self.sm.state in {State.INTERPRETING, State.CAPTURING, State.PERCEIVING}:
                self.sm.transition(State.GENERATING, "compose response")
            streamed = False
            if not record.response:
                response_history = self.memory.chat_messages()
                if self.memory_engine is not None and decision.plan.intent not in MEMORY_INTENTS:
                    try:
                        response_history, memory_block = self.memory_engine.prepare_conversation_context(
                            transcript, response_history
                        )
                        if memory_block:
                            record.metadata["memory_block"] = memory_block
                    except Exception as exc:
                        log.warning("could not retrieve conversational memory: %s", exc)
                with self._lock:
                    pinned_context = self._pinned_context
                    self._pinned_context = ""
                    directives = list(self._mcp_directives)
                if directives:
                    response_history.insert(0, {"role": "system", "content":
                        "Persistent operator directives:\n" + "\n".join(directives)})
                if pinned_context:
                    response_history.insert(0, {"role": "system", "content":
                        "Pinned context for this turn (operator supplied):\n" + pinned_context})
                streamed = False
                if self._streaming_enabled(speak, internal):
                    # Sentence-level streaming (full duplex): sentence N is
                    # synthesised while the model is still generating N+1.
                    checkpoint()
                    stream = self.generator.generate_stream(
                        record,
                        history=response_history,
                        strategy=self.settings.orchestrator.response_strategy,
                    )
                    self._speak_streaming(stream, record, metrics, speech_ended_at, turn_cancel)
                    streamed = True
                    metrics.flags["response_strategy"] = record.response_strategy
                    for key in (
                        "response_model",
                        "llm_prompt_tokens",
                        "llm_completion_tokens",
                        "response_audit",
                    ):
                        if record.metadata.get(key) is not None:
                            metrics.flags[key] = record.metadata[key]
                else:
                    with StageTimer(metrics, "generate_response"):
                        checkpoint()
                        resp = self.generator.generate(
                            record,
                            history=response_history,
                            strategy=self.settings.orchestrator.response_strategy,
                        )
                    checkpoint()
                    metrics.flags["response_strategy"] = resp.strategy
                    metrics.flags["response_model"] = resp.model
                    metrics.flags["response_audit"] = resp.audit
                    if resp.prompt_tokens:
                        metrics.flags["llm_prompt_tokens"] = resp.prompt_tokens
                        metrics.flags["llm_completion_tokens"] = resp.completion_tokens
                    record.response = resp.text
                    if resp.error:
                        record.error = resp.error
                if internal and _is_pass_reply(record.response):
                    # Idle-curiosity "nothing to say" — never spoken, never
                    # remembered as a conversation turn.
                    record.response = ""

            # -- speech ------------------------------------------------
            checkpoint()
            if speak and record.response and not streamed:
                self._speak(record, metrics, speech_ended_at)

            self._finish_turn(record, metrics)
            return record

        except OperationCancelled:
            record.response = ''
            record.error = 'Request cancelled'
            record.metadata['cancelled'] = True
            self.sm.try_transition(State.ERROR, 'request cancelled')
            self.sm.try_transition(State.IDLE, 'request cancelled')
            if self.duplex_enabled:
                # Duplex rests in LISTENING with the mic always open.
                self.sm.try_transition(State.LISTENING, 'duplex: listening again')
            return record
        except AURAError as exc:
            checkpoint()
            metrics.error = str(exc)
            log.warning("request failed: %s", exc)
            self.sm.try_transition(State.ERROR, str(exc))
            record.error = str(exc)
            record.response = _friendly_error(exc)
            self._emit("error", record.response)
            if speak and record.response:
                try:
                    self._speak(record, metrics, speech_ended_at)
                except Exception:  # pragma: no cover
                    log.exception("speaking the error message failed")
            self._finish_turn(record, metrics)
            return record
        except Exception as exc:  # noqa: BLE001 - last line of defence
            checkpoint()
            metrics.error = str(exc)
            log.exception("unexpected pipeline failure")
            self.sm.try_transition(State.ERROR, "unexpected failure")
            record.error = str(exc)
            record.response = "Sorry, something went wrong inside the pipeline."
            self._emit("error", record.response)
            self._finish_turn(record, metrics)
            return record
        finally:
            metrics.stop("route")

    def _handle_codex_text(self, transcript: str, *, metrics: Optional[RequestMetrics] = None,
                           speech_ended_at: Optional[float] = None, speak: bool = True,
                           internal: bool = False, face_observation: Optional[dict] = None) -> RequestRecord:
        """Keep the STT/Qt/TTS shell while Codex owns reasoning and MCP calls."""
        metrics = metrics or REGISTRY.new(f"codex_{int(time.time() * 1000)}")
        record = RequestRecord(transcript=transcript, mode=self.mode)
        record.response_strategy = 'codex'
        record.metadata['agent_backend'] = 'codex'
        if face_observation is not None:
            record.metadata['face_observation'] = face_observation
        record.metadata['phone_face_enabled'] = bool(
            self.phone_face_emotions and speak and getattr(self.player, 'output_target', '') == 'phone')
        if internal:
            record.metadata['internal'] = True
        cancel = self._turn_cancel = threading.Event()
        try:
            self.sm.try_transition(State.INTERPRETING, 'Codex reasoning')
            self._emit('state', self.sm.history[-1])
            history = self.memory.chat_messages()
            memory_block = ''
            if self.memory_engine is not None:
                try:
                    history, memory_block = self.memory_engine.prepare_conversation_context(
                        transcript, history,
                        cloud_selection=False, include_compartments=True,
                    )
                except Exception as exc:
                    log.warning('Codex memory context unavailable: %s', exc)
            with self._lock:
                directives = list(self._mcp_directives)
                if self._pinned_context:
                    directives.append(self._pinned_context)
                    self._pinned_context = ''
                self._codex_user_text = transcript
                self._codex_turn_active = True
            self.sm.try_transition(State.GENERATING, 'Codex response')
            with StageTimer(metrics, 'codex_turn'):
                record.response = self._codex_bridge.respond(
                    transcript, history=history, memory_block=memory_block,
                    directives=directives, cancel=cancel,
                    face_delivery=record.metadata['phone_face_enabled'],
                    visual_hint=self._face_prompt_hint(face_observation),
                )
            if record.metadata['phone_face_enabled']:
                from src.intelligence.face_delivery import FaceDeliveryDecoder, record_delivery
                decoder = FaceDeliveryDecoder()
                record.response = decoder.feed(record.response) + decoder.finish()
                record_delivery(record, decoder)
            log.info('Codex response ready in %.2fs', metrics.stages.get('codex_turn', 0.0))
            if internal and _is_pass_reply(record.response):
                record.response = ''
        except Exception as exc:
            log.warning('Codex turn failed: %s', exc)
            if cancel.is_set():
                record.error = 'Request cancelled'
                record.response = ''
                record.metadata['cancelled'] = True
            else:
                record.error = str(exc)
                record.response = 'Sorry, my Codex connection failed. Please try again.'
                self._emit('error', record.response)
        finally:
            with self._lock:
                self._codex_user_text = ''
                self._codex_turn_active = False
        if not cancel.is_set() and speak and record.response:
            if not internal:
                # Show the complete text as soon as reasoning ends.  The final
                # response event replaces this bubble after phone playback.
                self._emit('partial', record.response)
            try:
                self._speak(record, metrics, speech_ended_at)
            except Exception as exc:
                log.warning('Codex reply speech failed: %s', exc)
        if cancel.is_set():
            record.error = 'Request cancelled'
            record.response = ''
            record.metadata['cancelled'] = True
            if self.sm.state == State.GENERATING:
                self.sm.try_transition(State.IDLE, 'request cancelled')
                if self.duplex_enabled:
                    self.sm.try_transition(State.LISTENING, 'duplex: listening again')
            return record
        try:
            self._finish_turn(record, metrics)
        except OperationCancelled:
            record.error = 'Request cancelled'
            record.response = ''
            record.metadata['cancelled'] = True
            self.sm.try_transition(State.ERROR, 'request cancelled')
            self.sm.try_transition(State.IDLE, 'request cancelled')
            if self.duplex_enabled:
                self.sm.try_transition(State.LISTENING, 'duplex: listening again')
        return record

    # ------------------------------------------------------------------
    # face enrollment follow-up (offer → "yes")
    # ------------------------------------------------------------------
    def _face_enrollment_followup(self, transcript: str) -> Optional[RouteDecision]:
        """Consume the pending "remember your face?" offer on the next turn."""
        name = self._pending_face_enrollment
        if not name:
            return None
        text = (transcript or "").strip()
        if not text or not is_affirmation(text):
            # An offer lives exactly one turn; anything else drops it.
            self._pending_face_enrollment = None
            return None
        self._pending_face_enrollment = None
        if not self.memory_engine or not getattr(self.memory_engine, "face_service", None):
            return None
        plan = RoutePlan.model_validate(
            {
                "intent": Intent.LEARN_IDENTITY,
                "requires_camera": True,
                "requires_vlm": False,
                "tool": "remember_identity",
                "tool_arguments": {
                    "entity_name": name,
                    "transcript": f"remember my face as {name} (confirmed by: {text})",
                    "capture_mode": "fresh",
                },
                "normalized_question": text[:500],
                "confidence": 0.99,
                "rationale": "user confirmed the pending face-enrollment offer",
            }
        )
        return RouteDecision(plan=plan, router="followup")

    def _remember_fact_reply(self, result: ToolResult, plan: RoutePlan) -> str:
        """Natural confirmation for a stored fact, with the face offer."""
        payload = result.payload or {}
        stored = payload.get("stored") or []
        corrected = payload.get("corrected") or []
        transcript = str(
            (plan.tool_arguments or {}).get("transcript") or self.ctx.turn_transcript or ""
        )
        name = ""
        for fact in [*stored, *corrected]:
            if str(fact.get("predicate") or "") == "name" and fact.get("object_value"):
                name = str(fact["object_value"]).strip()
                break
        if not name:
            name = _name_from_transcript(transcript)

        own_name = bool(name) and _mentions_own_name(transcript)
        robot_name = ""
        if not own_name and not corrected:
            # Facts addressed to AURA itself ("your name is Jerry") land on the
            # assistant entity — the LLM extractor names it inconsistently
            # ("assistant", "self", "aura"), so trust the wording too.
            addressed_to_aura = bool(
                re.search(r"\byour name is\b", transcript or "", re.IGNORECASE)
            )
            for fact in stored:
                if str(fact.get("predicate") or "") != "name":
                    continue
                value = str(fact.get("object_value") or "").strip()
                if not value:
                    continue
                subject = str(fact.get("subject_name") or "").lower()
                if subject in _ROBOT_SUBJECTS or addressed_to_aura:
                    robot_name = value
                    break

        if own_name:
            reply = f"Got it — your name is {name}."
        elif robot_name:
            reply = f"Got it — you can call me {robot_name}."
        elif corrected:
            reply = "Updated."
        elif stored:
            reply = "Saved."
        else:
            # Nothing durable was extracted — the caller falls through to the
            # response generator so the user hears plain words, never the
            # extractor's internal skip reason.
            return ""

        face_service = None
        if self.memory_engine is not None:
            face_service = getattr(self.memory_engine, "face_service", None)
        if not own_name or face_service is None:
            self._pending_face_enrollment = None
            return reply

        enrolled = {
            str(p.get("name") or "").strip().lower() for p in face_service.list_enrolled()
        }
        if name.lower() in enrolled:
            return f"{reply} I already have your face on file."
        self._pending_face_enrollment = name
        return f"{reply} Would you like me to remember your face too?"

    # ------------------------------------------------------------------
    # stages
    # ------------------------------------------------------------------
    def _route(self, transcript: str, metrics: RequestMetrics) -> RouteDecision:
        if self.offline and self.router.mode == "llm":
            # Cloud is not usable; force the local router.
            decision = self.router.deterministic.route(transcript, self.memory.context_summary())
            if decision.error:
                decision.plan = RoutePlan.model_validate(
                    {
                        "intent": Intent.GENERAL_QUESTION,
                        "tool": "respond_directly",
                        "confidence": 0.3,
                        "rationale": "offline fallback",
                        "needs_offline_notice": True,
                    }
                )
            decision.plan.needs_offline_notice = True
            decision.router = "deterministic(offline)"
            self._offline_reason = "no usable cloud LLM"
            return decision

        decision = self.router.route(
            transcript,
            history_context=self.memory.context_summary(),
            history=self.memory.chat_messages(),
        )
        if decision.error:
            log.warning("routing fell back: %s", decision.error)
        return decision

    def _run_visual_tools(self, record: RequestRecord, plan: RoutePlan, metrics: RequestMetrics) -> None:
        """CAPTURING → PERCEIVING with a stable, id-tagged snapshot."""
        assert self.camera is not None, "camera not configured"
        question = (
            plan.tool_arguments.get("question")
            or plan.normalized_question
            or "Describe everything visible in front of the camera."
        )

        # --- CAPTURING
        self.sm.transition(State.CAPTURING, "snapshot")
        with StageTimer(metrics, "camera_snapshot"):
            frame = self.camera.snapshot(wait_s=2.5)
        checkpoint()
        metrics.flags["frame_id"] = frame.tag
        metrics.flags["frame_age_s"] = round(frame.age_s, 3)
        self.ctx.pending_snapshot = frame

        # --- PERCEIVING
        self.sm.transition(State.PERCEIVING, "vlm inference")
        capture_mode = plan.tool_arguments.get("capture_mode", "fresh")
        result = self.registry.execute(
            plan.tool if plan.tool in {"analyze_camera", "describe_scene"} else "analyze_camera",
            {"question": question, "capture_mode": capture_mode},
            default_timeout_s=self.settings.orchestrator.tool_timeout_s,
        )
        checkpoint()
        record.tool_results.append(result)
        evidence = _evidence_from_result(result)
        if evidence is not None:
            record.evidence.append(evidence)
            metrics.flags["vlm_ms"] = evidence.inference_time_ms
        elif not result.ok:
            record.error = result.error
        self._attach_depth(record)

    def _run_memory_vision_tools(
        self, record: RequestRecord, plan: RoutePlan, metrics: RequestMetrics
    ) -> None:
        """CAPTURING for memory tools that need a fresh frame (no VLM)."""
        assert self.camera is not None, "camera not configured"
        if self.sm.state not in {State.CAPTURING, State.PERCEIVING}:
            try:
                self.sm.transition(State.CAPTURING, "memory snapshot")
            except Exception:  # noqa: BLE001 - tolerate odd states
                pass
        with StageTimer(metrics, "camera_snapshot"):
            frame = self.camera.snapshot(wait_s=2.5)
        checkpoint()
        metrics.flags["frame_id"] = frame.tag
        metrics.flags["frame_age_s"] = round(frame.age_s, 3)
        self.ctx.pending_snapshot = frame
        self._run_tool(record, plan, metrics)

    def _apply_memory_tool_effects(
        self, record: RequestRecord, plan: RoutePlan, metrics: RequestMetrics
    ) -> None:
        """Turn memory tool results into spoken answers / prompt evidence."""
        if plan.intent not in MEMORY_INTENTS or not plan.tool:
            return
        result = None
        for r in record.tool_results:
            if r.tool == plan.tool or (
                plan.tool in {"correct_memory", "remember_fact"}
                and r.tool in {"correct_memory", "remember_fact"}
            ):
                result = r
        if result is None:
            return
        metrics.flags["memory_ok"] = result.ok
        metrics.flags["memory_tool"] = result.tool

        direct_tools = {
            "remember_fact",
            "correct_memory",
            "remember_identity",
            "learn_visual_object",
            "forget_memory",
            "list_memories",
        }
        # Historical recall tools carry the answer in the payload; offline we
        # speak it directly, online we inject episodic context so the LLM can
        # answer naturally grounded in the retrieved events.
        recall_tools = {"recall_memory", "recall_visual_memory"}
        if plan.tool in recall_tools or plan.intent in VISUAL_RECALL_INTENTS or plan.intent is Intent.RECALL_MEMORY:
            record.metadata["episodic_context"] = self._episodic_block(result)
            record.metadata["recall_status"] = (result.payload or {}).get("status", "")
            if result.ok:
                if self.offline:
                    events = (result.payload or {}).get("events") or []
                    direct = (result.payload or {}).get("direct_answer") or result.text
                    if not direct and events:
                        direct = str(events[0].get("content") or "")
                    if direct:
                        record.response = direct
                        record.response_strategy = "memory_offline"
            elif result.error and not record.response:
                record.response = _memory_error_message(result)
                record.response_strategy = "memory_error"
            return

        if plan.tool in direct_tools:
            if result.ok:
                if plan.tool == "remember_fact":
                    reply = self._remember_fact_reply(result, plan)
                    # An empty reply means nothing durable was stored: let the
                    # generator explain that in natural language instead of
                    # leaking extractor diagnostics.
                    if reply:
                        record.response = reply
                        record.response_strategy = "memory_direct"
                    else:
                        record.metadata["memory_note"] = (
                            "MEMORY WRITE NOTE: nothing durable could be extracted "
                            "from the transcript, so NOTHING was stored. Say plainly "
                            "that you did not catch anything to remember; do not "
                            "claim it was saved."
                        )
                else:
                    record.response = result.text or "Done."
                    record.response_strategy = "memory_direct"
            elif result.error and not record.response:
                record.response = _memory_error_message(result)
                record.response_strategy = "memory_error"
            return

        # Query / recognition tools: attach memory evidence for the generator.
        memory_block = (result.payload or {}).get("memory_block")
        if memory_block:
            record.metadata["memory_block"] = memory_block
        if result.payload:
            record.metadata["memory_payload"] = {
                k: v
                for k, v in result.payload.items()
                if k in {"matches", "entity_name", "direct_answer", "context", "facts"}
            }
        offline = self.offline
        if not result.ok:
            record.error = record.error or result.error
            if offline:
                record.response = _memory_error_message(result)
            return
        if offline:
            record.response = (
                str(result.payload.get("direct_answer") or result.text or "")
            )
            record.response_strategy = "memory_offline"

    @staticmethod
    def _episodic_block(result: ToolResult) -> str:
        """Format a recall tool result into the RAG context block for the LLM."""
        payload = result.payload or {}
        events = payload.get("events") or []
        episodes = payload.get("episodes") or []
        if not events and not episodes:
            return ""
        lines: list[str] = []
        for ep in episodes[:3]:
            lines.append(f"[{ep.get('episode_type', 'episode')}] {ep.get('summary', '')}")
        for ev in events[:5]:
            label = str(ev.get("event_type", "event")).replace("_", " ")
            lines.append(f"({label}) {ev.get('content', '')}")
        if not lines:
            return ""
        return (
            "Relevant past observations and conversation (local memory):\n"
            + "\n".join(f"- {l}" for l in lines)
        )

    def _attach_depth(self, record: RequestRecord) -> None:
        """Best-effort monocular depth summary for near/far reasoning."""
        try:
            if not getattr(self.settings, "depth", None) or not self.settings.depth.enabled:
                return
            from src.perception.depth_service import get_depth_service

            svc = get_depth_service(self.camera)
            if not svc.running:
                svc.start()
            if svc.latest() is None:
                svc.wait_until_ready(timeout_s=5.0)
            summary = svc.summarize_for_vlm()
            if summary:
                record.metadata["depth"] = summary
        except Exception as exc:  # noqa: BLE001 - depth is optional enrichment
            log.debug("depth summary skipped: %s", exc)

    def _run_tool(self, record: RequestRecord, plan: RoutePlan, metrics: RequestMetrics) -> None:
        checkpoint()
        tool = plan.tool
        if not self.registry.get(tool):
            log.info("tool %s not registered; falling back to direct response", tool)
            return
        if not self.registry.authorize(tool, plan.requires_camera):
            record.tool_results.append(
                ToolResult.failure(tool, "tool not authorised for this plan")
            )
            return
        started = time.perf_counter()
        with StageTimer(metrics, f"tool:{tool}"):
            result = self.registry.execute(tool, plan.tool_arguments)
        checkpoint()
        metrics.stop(f"tool:{tool}")
        record.tool_results.append(result)
        log.info("tool %s -> ok=%s in %.2fs", tool, result.ok, time.perf_counter() - started)

        # Some tools carry the answer themselves.
        if tool == "repeat_last_response" and result.ok and result.payload.get("available"):
            record.response = str(result.payload.get("response", ""))
        if tool == "explain_limitation" and result.ok:
            record.response = result.text
        if tool == "get_phone_location":
            record.response = result.text if result.ok else "Phone location is unavailable. Check the phone connection and location permission."
            record.response_strategy = "phone_location"

    def _synthesize_for_output(self, text, record=None):
        import uuid
        # Keep fake/third-party engines and computer playback compatible.
        if (getattr(self.player, 'output_target', '') == 'phone'
                and hasattr(self.tts, 'synthesize_performance')):
            result = self.tts.synthesize_performance(text)
            performance = dict(result.performance) if result.performance is not None else None
            if performance is not None and record is not None:
                performance['utterance_id'] = record.request_id + '-' + uuid.uuid4().hex[:8]
                pose = record.metadata.get('face_expression')
                if pose is not None:
                    performance['expression'] = dict(pose)
                    performance['expression_source'] = 'main_llm'
                else:
                    performance['expression_source'] = 'text_rules'
                record.metadata['phone_face_delivery'] = {
                    'expression': performance.get('expression'),
                    'source': performance['expression_source'],
                    'timing_source': performance.get('timing_source')}
            return result.audio, {'performance': performance}
        return self.tts.synthesize(text), {}

    @staticmethod
    def _face_prompt_hint(observation):
        from src.perception.face_emotion_service import prompt_hint
        return prompt_hint(observation)

    def _speak(self, record: RequestRecord, metrics: RequestMetrics, speech_ended_at: Optional[float]) -> None:
        checkpoint()
        if not self.tts or not self.player or not record.response:
            return
        if not self.sm.try_transition(State.SPEAKING, "tts"):
            log.warning("could not enter SPEAKING from %s", self.sm.state.value)
        self._speaking.set()
        try:
            with StageTimer(metrics, "kokoro_synth"):
                audio, animation = self._synthesize_for_output(record.response, record)
            checkpoint()
            if audio.size == 0:
                log.warning("TTS produced no audio")
                return
            started = time.perf_counter()
            with commit_guard():
                ok = self.player.play(audio, self.tts.sample_rate, tag=record.request_id, **animation)
            if not ok:
                log.warning("audio chunk rejected by the player queue")
                return
            if speech_ended_at:
                metrics.stages["time_to_first_audio"] = time.time() - speech_ended_at
            metrics.flags["speech_duration_s"] = round(audio.size / self.tts.sample_rate, 2)
            metrics.stages["playback_overhead"] = time.perf_counter() - started
        finally:
            # Half-duplex: we stay in SPEAKING until the buffer drains.
            completed = False
            try:
                self._wait_for_playback()
                completed = True
            finally:
                self._speaking.clear()
                if completed:
                    self._hold_reply_face(record)

    def _speak_streaming(
        self,
        stream: Iterator[str],
        record: RequestRecord,
        metrics: RequestMetrics,
        speech_ended_at: Optional[float],
        cancel: threading.Event,
    ) -> None:
        """Sentence-level streaming TTS for the full-duplex path.

        Pulls the LLM stream sentence by sentence: each finished sentence is
        synthesised and handed to the (non-blocking) player, so sentence N
        plays while sentence N+1 is still being generated.  ``cancel`` is the
        per-turn event set by :meth:`interrupt` on barge-in — playback is
        drained only when the turn runs to completion.
        """
        if not self.tts or not self.player:
            return
        if not self.sm.try_transition(State.SPEAKING, "tts(stream)"):
            log.warning("could not enter SPEAKING from %s", self.sm.state.value)
        self._speaking.set()
        spoken_s = 0.0
        enqueue_s = 0.0
        spoken_sentences: list[str] = []
        try:
            for sentence in _iter_sentences(stream, cancel, metrics):
                if cancel.is_set():
                    break
                checkpoint()
                with StageTimer(metrics, "kokoro_synth"):
                    audio, animation = self._synthesize_for_output(sentence, record)
                if audio is None or getattr(audio, "size", 0) == 0:
                    log.warning("TTS produced no audio for a streamed sentence")
                    continue
                t_play = time.perf_counter()
                with commit_guard():
                    ok = self.player.play(audio, self.tts.sample_rate, tag=record.request_id, **animation)
                enqueue_s += time.perf_counter() - t_play
                if not ok:
                    log.warning("audio chunk rejected by the player queue")
                    break
                spoken_sentences.append(sentence)
                # Let the dashboard render the reply while it is still being
                # spoken (thread-safe: the bridge queues onto the GUI thread).
                self._emit("partial", " ".join(spoken_sentences))
                if "time_to_first_audio" not in metrics.stages and speech_ended_at:
                    metrics.stages["time_to_first_audio"] = time.time() - speech_ended_at
                spoken_s += audio.size / max(1, self.tts.sample_rate)
            if spoken_s:
                metrics.flags["speech_duration_s"] = round(spoken_s, 2)
            metrics.stages["playback_overhead"] = (
                metrics.stages.get("playback_overhead", 0.0) + enqueue_s
            )
            if not cancel.is_set():
                checkpoint()
                self._wait_for_playback()
                self._hold_reply_face(record)
        finally:
            self._speaking.clear()

    def _hold_reply_face(self, record: RequestRecord) -> None:
        face = getattr(self, 'phone_face', None)
        delivery = record.metadata.get('phone_face_delivery') or {}
        if (face is not None and callable(getattr(face, 'finish_reply', None))
                and self.phone_face_emotions and delivery.get('expression')):
            face.finish_reply(delivery['expression'])

    def _wait_for_playback(self, timeout_s: float = 60.0) -> None:
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            checkpoint()
            if not self.player.is_playing and self.player.pending == 0:
                return
            time.sleep(0.05)

    def _finish_turn(self, record: RequestRecord, metrics: RequestMetrics) -> None:
        checkpoint()
        internal = bool(record.metadata.get("internal"))
        if record.transcript and record.response and not internal:
            turn = self.memory.record(
                user_transcript=record.transcript,
                final_response=record.response,
                intent=record.plan.intent.value if record.plan else None,
                frame_id=metrics.flags.get("frame_id"),
                visual_observation=record.evidence_text or None,
                route_tool=record.plan.tool if record.plan else None,
                error=record.error,
            )
            # Durable PECM event log — original interaction first; embedding
            # and episode build jobs are queued afterwards (non-blocking).
            if self.memory_engine is not None and not record.error:
                try:
                    self.memory_engine.record_turn(
                        transcript=record.transcript,
                        observation=record.evidence_text or "",
                        response=record.response,
                        turn_id=turn.turn_id,
                        frame_id=metrics.flags.get("frame_id") or "",
                        vlm_model=(record.evidence[0].source if record.evidence else ""),
                    )
                except Exception as exc:  # noqa: BLE001 - never block the turn
                    log.debug("durable event recording skipped: %s", exc)
            # Background fact learning for ordinary conversation turns.
            if self.memory_engine is not None and record.response_strategy == 'codex' and not record.error:
                try:
                    self.memory_engine.learn_codex_turn(record.transcript, turn_id=turn.turn_id)
                except Exception as exc:  # noqa: BLE001
                    log.debug("Codex fact learning skipped: %s", exc)
            elif (
                self.memory_engine is not None
                and record.plan is not None
                and record.plan.intent not in MEMORY_INTENTS
                and not record.error
            ):
                try:
                    self.memory_engine.maybe_learn_facts(
                        record.transcript, turn_id=turn.turn_id
                    )
                except Exception as exc:  # noqa: BLE001
                    log.debug("background fact learning skipped: %s", exc)
        self._last_record = record
        self._last_metrics = metrics
        self._last_activity = time.monotonic()
        metrics.stages["total"] = metrics.total_s
        if not (internal and not record.response):
            # An internal "[pass]" curiosity check produces no user-visible turn.
            self._emit("response", record)
        if self.duplex_enabled:
            # Duplex rests in LISTENING (mic always open), never IDLE.
            if self.sm.state != State.LISTENING:
                if not self.sm.try_transition(State.LISTENING, "duplex: back to listening"):
                    self.sm.try_transition(State.IDLE, "turn complete")
        else:
            self.sm.try_transition(State.IDLE, "turn complete")

    # ------------------------------------------------------------------
    # interruption
    # ------------------------------------------------------------------
    def stop_speaking(self) -> None:
        """Barge-in: cancel speech and return to listening."""
        if self.player:
            self.player.stop()
        self._speaking.clear()
        ev = self._turn_cancel
        if ev is not None:
            ev.set()
        if self.scheduler.busy:
            self.scheduler.cancel_current()
        if self.sm.state == State.SPEAKING:
            if self.duplex_enabled:
                self.sm.try_transition(State.LISTENING, "interrupted")
            else:
                self.sm.try_transition(State.IDLE, "interrupted")
        if self.sm.history:
            self._emit("state", self.sm.history[-1])

    def interrupt(self) -> None:
        """Barge-in: abandon the in-flight turn and hand over the microphone.

        Called by the duplex listener when the user talks over AURA's reply:
        drains playback, cancels token generation, and moves the state
        machine straight to LISTENING so the interrupting utterance is
        processed as a fresh turn.
        """
        ev = self._turn_cancel
        if ev is not None:
            ev.set()
        if self.player:
            try:
                self.player.stop()
            except Exception:  # pragma: no cover - player already closed
                log.debug("player stop failed during interrupt")
        self._speaking.clear()
        if self.scheduler.busy:
            self.scheduler.cancel_current()
        if self.sm.state in {State.GENERATING, State.SPEAKING, State.PERCEIVING}:
            self.sm.try_transition(State.LISTENING, "barge-in")
        if self.sm.history:
            self._emit("state", self.sm.history[-1])

    @property
    def is_speaking(self) -> bool:
        return self._speaking.is_set() or bool(self.player and self.player.is_playing)

    @property
    def is_busy(self) -> bool:
        return self.sm.busy or self.scheduler.busy

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _get_vlm(self):
        with self._lock:
            if self.vlm is None:
                from src.perception.vlm.registry import create_vlm

                self.vlm = create_vlm(self.settings.vlm)
                self.ctx._vlm = self.vlm
            return self.vlm

    def submit_text(self, transcript: str) -> Job:
        """Queue a text request (bounded); returns the Job for waiting."""
        self.scheduler.start()
        return self.scheduler.submit(transcript)

    def _execute_job(self, job: Job) -> RequestRecord:
        """Scheduler callback: run one queued text request."""
        with operation_scope(Operation(event=job.cancel)):
            return self._execute_payload(job)

    def _execute_payload(self, job: Job) -> RequestRecord:
        if isinstance(job.payload, str):
            return self.handle_text(job.payload, speak=True)
        if isinstance(job.payload, dict):
            return self.handle_text(**job.payload)
        # Recordings produced elsewhere are passed pre-transcribed.
        payload = job.payload
        if hasattr(payload, "samples"):
            return self.handle_recording(payload)
        return RequestRecord(transcript=str(payload), error="unsupported payload")

    @property
    def last_record(self) -> Optional[RequestRecord]:
        return self._last_record

    @property
    def last_metrics(self) -> Optional[RequestMetrics]:
        return self._last_metrics


# ---------------------------------------------------------------------------
# module helpers
# ---------------------------------------------------------------------------


def _iter_sentences(
    stream: Iterator[str],
    cancel: threading.Event,
    metrics: Optional[RequestMetrics] = None,
) -> Iterator[str]:
    """Split a token stream into complete sentences as they arrive.

    Each pull from ``stream`` is timed into the ``generate_response`` stage
    (metrics accumulate), so streaming turns report the same stage names as
    the blocking path.  Stops early when ``cancel`` is set (barge-in).
    """
    buf = ""
    while not cancel.is_set():
        stopped = False
        chunk = ""
        if metrics is not None:
            with StageTimer(metrics, "generate_response"):
                try:
                    chunk = next(stream)
                except StopIteration:
                    stopped = True
        else:
            try:
                chunk = next(stream)
            except StopIteration:
                stopped = True
        if stopped:
            break
        if chunk:
            buf += chunk
        while True:
            m = _SENTENCE_RE.search(buf)
            if m is None and len(buf) >= _MAX_SENTENCE_BUF:
                # No punctuation for a long while — speak what we have.
                sentence, buf = buf[:_MAX_SENTENCE_BUF].strip(), buf[_MAX_SENTENCE_BUF:]
                if sentence:
                    yield sentence
                continue
            if m is None:
                break
            end = m.end()
            sentence = buf[:end].strip()
            buf = buf[end:]
            if sentence:
                yield sentence
    tail = buf.strip()
    if tail and not cancel.is_set():
        yield tail


def _is_pass_reply(response: str) -> bool:
    """True for the idle-curiosity 'nothing worth saying' sentinel."""
    cleaned = (response or "").strip().lower().strip(".!\"' ").strip()
    return cleaned in {"", "[pass]", "pass", "nothing", "nothing notable"}


#: Short, unambiguous "yes, go ahead" answers to a pending offer.
_AFFIRMATION_PATTERNS = [
    r"^(yes|yeah|yep|yup|yea|y|sure|certainly|absolutely|definitely|of course|"
    r"please do|go ahead|do it|do that|okay|ok|right|sounds good|bring it on|"
    r"yes please|yeah please|sure thing|why not|mm[- ]?hmm|uh[- ]?hmm)[.!?]?$",
]

#: A refusal must beat any affirmation ("no, thanks", "don't").
_NEGATION_PATTERNS = [
    r"\b(no|nope|nah|never|do not|don't|dont|stop|cancel|forget it|not now|"
    r"i'?m good|im good|leave it)\b",
]


def is_affirmation(text: str) -> bool:
    """True for a bare consent answer to a pending yes/no offer."""
    cleaned = " ".join((text or "").strip().lower().split())
    if not cleaned:
        return False
    if _matches_any(cleaned, _NEGATION_PATTERNS):
        return False
    return bool(_matches_any(cleaned, _AFFIRMATION_PATTERNS))


def _matches_any(text: str, patterns: list[str]) -> Optional[re.Match]:
    for pattern in patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            return m
    return None


def _mentions_own_name(transcript: str) -> bool:
    """True when the transcript states the *speaker's* own name."""
    return bool(
        re.search(
            r"\b(my name is|call me|i am|i'?m)\b",
            (transcript or ""),
            re.IGNORECASE,
        )
    )


#: Entity names the fact extractor uses for facts addressed to AURA itself.
_ROBOT_SUBJECTS = {"assistant", "self", "aura", "jerry", "my robot", "the robot"}


def _memory_error_message(result: ToolResult) -> str:
    if (result.payload or {}).get('side_effect_status')=='UNKNOWN':
        return 'The operation timed out. Its result is uncertain; check the stored memory before retrying.'
    code = str((result.payload or {}).get("error_code") or "")
    error = (result.error or "").lower()
    if "multimodal memory" in error or "not initialized" in error:
        return (
            "My memory system is not available right now, so I could not "
            "store that. Please try again in a moment."
        )
    if "multiple faces" in error or code == "MultipleFacesAmbiguous":
        return "I can see more than one face. Please select the person to enroll and confirm."
    if "consent" in error or code == "ConsentRequired":
        return "I need your explicit confirmation before storing a face. Please say: remember my face as your name."
    if "no face" in error or code == "FaceNotDetected":
        return "I could not detect a face in the camera view."
    if "not enabled" in error or code == "FaceRecognitionUnavailable":
        return "Face recognition is not enabled right now."
    if "no prior fact" in error or code == "ConflictingMemory":
        return "I could not find a previous fact to correct."
    if "camera" in error:
        return "I cannot use the camera right now, so I cannot complete that memory request."
    if result.error:
        return "I could not complete that memory request: " + result.error
    return "I could not complete that memory request."


def _evidence_from_result(result: ToolResult) -> Optional[VisualEvidence]:
    raw = (result.payload or {}).get("evidence")
    if not raw:
        return None
    try:
        return VisualEvidence.model_validate(raw)
    except Exception:  # noqa: BLE001
        return None


def _empty_transcript_message(recording, result) -> str:
    """Human-readable reason a voice turn produced no transcript."""
    error = (result.error or "").lower()
    samples = getattr(recording, "samples", None)
    if samples is None or len(samples) == 0 or recording.is_effectively_empty:
        return (
            "I did not hear anything. Please check that the microphone is "
            "connected and speak again."
        )
    if any(k in error for k in ("libcublas", "libcudart", "cuda", "failed to load")):
        return "Speech recognition could not start on this machine. Check the application log."
    if error in {"no audio", "audio too quiet"}:
        return "I could not hear that clearly — please try again, a little louder."
    return "Sorry, I could not understand what you said. Please try again."


def _friendly_error(exc: AURAError) -> str:
    text = str(exc)
    lowered = text.lower()
    if "rate limit" in lowered:
        return "I am being rate limited by the language service right now. Please try again in a moment."
    if "api key" in lowered:
        return "My cloud language model is not configured, so I can only handle simple requests."
    if "camera" in lowered:
        return "I cannot use the camera right now, so I cannot answer visual questions."
    if "microphone" in lowered:
        return "I cannot hear you: the microphone is unavailable."
    if "memory" in lowered or "out of memory" in lowered:
        return "I ran out of graphics memory. Please try again in a moment."
    return "I could not complete that request. Please try again."
