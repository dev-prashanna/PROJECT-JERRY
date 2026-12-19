"""Factory that wires a fully configured :class:`AIAgent` from settings.

Used by ``main.py``, the GUI, the benchmark runner and the tests so that
exactly one wiring path exists.
"""

from __future__ import annotations

from typing import Optional

from config.settings import Settings, get_settings
from src.orchestrator.agent import AIAgent
from src.utils.logger import get_logger, setup_logging

log = get_logger("bootstrap")


def build_agent(
    settings: Optional[Settings] = None,
    *,
    with_camera: bool = True,
    with_stt: bool = True,
    with_tts: bool = True,
    warm: bool = False,
    speak: bool = True,
) -> AIAgent:
    settings = settings or get_settings()
    setup_logging(settings.log_level)

    import sys
    from config.settings import WORKSPACE_ROOT
    if str(WORKSPACE_ROOT) not in sys.path:
        sys.path.append(str(WORKSPACE_ROOT))
    from phone_camera.control import PhoneClient
    phone_client = PhoneClient(settings.camera.url or None, url_file=settings.camera.url_file)

    camera = None
    if with_camera and settings.camera.enabled:
        from src.perception.camera_manager import CameraManager

        camera = CameraManager(settings.camera)

    stt = None
    if with_stt:
        from src.speech.whisper_engine import get_stt_engine

        stt = get_stt_engine(settings.stt)

    tts = None
    player = None
    if with_tts:
        from src.speech.audio_player import AudioPlayer
        from src.speech.kokoro_engine import get_tts_engine

        tts = get_tts_engine(settings.tts)
        player = AudioPlayer(
            device=None if settings.tts.output_device < 0 else settings.tts.output_device,
            phone_client=phone_client,
            output_target=("phone" if settings.camera.source == "phone" else "computer")
                if settings.tts.output_target == "auto" else settings.tts.output_target,
        )

    agent = AIAgent(
        settings=settings,
        camera=camera,
        stt=stt,
        tts=tts,
        player=player,
    )
    agent.phone_client = phone_client
    agent.ctx.phone_client = phone_client
    from phone_camera.lifecycle import FaceLifecycle
    agent.phone_face = FaceLifecycle(phone_client,
        lambda: agent.player is not None and agent.player.output_target == 'phone')
    agent.sm.on_transition(agent.phone_face.transition)

    # Expression inference consumes the existing camera buffer and face boxes.
    # Its model runs on a separate CPU worker and never delays the voice path.
    agent.face_emotion_enabled = bool(settings.camera.face_emotion_enabled)
    if camera is not None and settings.camera.enabled:
        from src.perception.face_emotion_service import FaceEmotionService
        face_service = getattr(agent.memory_engine, 'face_service', None)
        overlay = None
        if face_service is not None:
            from src.perception.face_overlay_service import get_face_overlay_service
            face_fps = 5. if settings.camera.source == 'phone' else 10.
            overlay = get_face_overlay_service(camera, face_service, max_fps=face_fps)
        agent.face_overlay = overlay
        agent.face_emotion = FaceEmotionService(camera, overlay=overlay,
            enabled=lambda: agent.face_emotion_enabled,
            model_dir=settings.memory.face_model_dir)

    # Full-duplex listener: one always-on microphone thread.  Wired here,
    # started by AIAgent.start() / set_duplex() so exactly one wiring path
    # exists (mirrors the camera/STT/TTS pattern above).
    if with_stt:
        from src.speech.duplex_listener import DuplexListener

        agent.duplex = DuplexListener(agent)

    if warm:
        agent.start(warm_models=True)
    return agent
