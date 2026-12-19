"""Speech unit tests: segmentation, resampling, VAD, empty transcripts."""

from __future__ import annotations

import numpy as np
import pytest

from src.speech.segmentation import split_sentences
from src.speech.vad import EnergyVAD, VADConfig, frame_iterator
from src.speech.whisper_engine import TranscriptionResult, _resample
from src.speech.audio_capture import Recording


# ---------------------------------------------------------------------------
# segmentation
# ---------------------------------------------------------------------------

class TestSegmentation:
    def test_basic_split(self):
        parts = split_sentences("Hello there. How are you? I am fine!")
        assert parts == ["Hello there.", "How are you?", "I am fine!"]

    def test_abbreviations_not_split(self):
        parts = split_sentences("Dr. Smith arrived at 5 p.m. yesterday.")
        assert len(parts) == 1

    def test_initials_not_split(self):
        parts = split_sentences("Ask J. Smith about it.")
        assert len(parts) == 1

    def test_long_sentence_is_chunked(self):
        text = " ".join(["word"] * 200)
        parts = split_sentences(text, max_chars=120)
        assert all(len(p) <= 120 for p in parts)
        assert "".join(parts).replace(" ", "") == text.replace(" ", "")

    def test_empty_and_whitespace(self):
        assert split_sentences("") == []
        assert split_sentences("   \n  ") == []

    def test_no_terminal_punctuation(self):
        parts = split_sentences("just a fragment without punctuation")
        assert parts == ["just a fragment without punctuation"]


# ---------------------------------------------------------------------------
# audio utilities
# ---------------------------------------------------------------------------

class TestAudioUtils:
    def test_resample_preserves_duration(self):
        sr_src, sr_dst = 44100, 16000
        seconds = 1.0
        tone = np.sin(2 * np.pi * 220 * np.arange(int(sr_src * seconds)) / sr_src).astype(np.float32)
        out = _resample(tone, sr_src, sr_dst)
        assert abs(len(out) / sr_dst - seconds) < 0.02

    def test_resample_identity(self):
        x = np.random.default_rng(0).standard_normal(1000).astype(np.float32)
        assert _resample(x, 16000, 16000) is x

    def test_resample_empty(self):
        assert _resample(np.zeros(0, dtype=np.float32), 44100, 16000).size == 0

    def test_recording_empty_detection(self):
        silent = Recording(samples=np.zeros(16000, dtype=np.float32), sample_rate=16000, duration_s=1.0)
        assert silent.is_effectively_empty
        loud = Recording(samples=np.ones(16000, dtype=np.float32) * 0.3,
                         sample_rate=16000, duration_s=1.0, rms=0.3)
        assert not loud.is_effectively_empty


# ---------------------------------------------------------------------------
# VAD
# ---------------------------------------------------------------------------

class TestVAD:
    def test_silence_is_not_speech(self):
        vad = EnergyVAD(VADConfig(threshold=0.02))
        for _ in range(10):
            d = vad.update(np.zeros(480, dtype=np.float32), 16000)
        assert d["speech"] is False and d["active"] is False

    def test_loud_tone_starts_and_ends(self):
        vad = EnergyVAD(VADConfig(threshold=0.02, min_speech_frames=2, silence_frames_required=3))
        sr = 16000
        tone = (np.sin(2 * np.pi * 440 * np.arange(480) / sr) * 0.5).astype(np.float32)
        silence = np.zeros(480, dtype=np.float32)

        started = ended = False
        for _ in range(4):
            d = vad.update(tone, sr)
            started |= d["started"]
        assert started and vad._active

        for _ in range(5):
            d = vad.update(silence, sr)
            ended |= d["ended"]
        assert ended and not vad._active

    def test_noise_floor_adapts_downward(self):
        vad = EnergyVAD(VADConfig(noise_floor=0.05))
        initial = vad.noise_floor
        for _ in range(50):
            vad.update(np.full(480, 1e-4, dtype=np.float32), 16000)
        assert vad.noise_floor < initial

    def test_frame_iterator_lengths(self):
        frames = list(frame_iterator(np.zeros(16000, dtype=np.float32), 16000, 30))
        assert len(frames) == 34  # 16000 / 480 rounded up
        assert all(f.size > 0 for f in frames)


# ---------------------------------------------------------------------------
# transcription validation
# ---------------------------------------------------------------------------

class TestTranscriptionValidation:
    def test_empty_audio_is_rejected_by_engine_contract(self):
        result = TranscriptionResult(text="", error="no audio")
        assert result.ok is False

    def test_whitespace_transcript_is_rejected(self):
        result = TranscriptionResult(text="   \n ")
        assert result.ok is False and result.is_empty

    def test_normal_transcript_ok(self):
        result = TranscriptionResult(text="hey robot")
        assert result.ok is True and result.is_empty is False


# ---------------------------------------------------------------------------
# CUDA backend detection (the regression that silently killed every transcript)
# ---------------------------------------------------------------------------

class TestCudaBackendHandling:
    def test_missing_cublas_is_recognised(self):
        from src.speech.whisper_engine import _is_cuda_backend_error

        exc = RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
        assert _is_cuda_backend_error(exc)

    def test_unrelated_errors_are_not_swallowed(self):
        from src.speech.whisper_engine import _is_cuda_backend_error

        assert not _is_cuda_backend_error(RuntimeError("context deadline exceeded"))
        assert not _is_cuda_backend_error(ValueError("libcublas"))

    def test_engine_exposes_close_and_cpu_override_sticks(self):
        from src.speech.whisper_engine import WhisperEngine

        engine = WhisperEngine()
        engine._device_override = "cpu"
        assert engine._resolve_device() == "cpu"
        engine.close()  # no model loaded: must be a no-op
        assert engine.is_loaded is False


def test_ct2_library_probe_is_safe_and_typed():
    from src.utils.device_manager import _ct2_library_dirs, _load_soname

    dirs = _ct2_library_dirs()
    assert isinstance(dirs, list)
    assert all(str(d) for d in dirs)
    # A soname that cannot exist on any machine must simply return False.
    assert _load_soname("libdefinitely_not_a_real_library.so.0", dirs) is False


def test_fake_stt_roundtrip():
    from tests.conftest import FakeSTT, recording

    stt = FakeSTT(text="what do you see")
    result = stt.transcribe(recording(duration_s=1.0).samples, 16000)
    assert result.ok
    assert result.text == "what do you see"

    empty = FakeSTT(text="")
    assert empty.transcribe(np.zeros(0, dtype=np.float32), 16000).ok is False


def test_duplex_ambient_noise_does_not_delay_or_interrupt_a_turn():
    from types import SimpleNamespace
    from src.speech.duplex_listener import DuplexListener

    state = SimpleNamespace(value="LISTENING")
    agent = SimpleNamespace(sm=SimpleNamespace(state=state), interrupt=lambda: None)
    recordings = []
    listener = DuplexListener(agent, source=object(), dispatch=recordings.append)
    listener._vad._webrtc = None
    listener._vad_barge._webrtc = None
    noise = np.full(480, 0.009, dtype=np.float32)
    voice = np.full(480, 0.08, dtype=np.float32)

    for _ in range(50):
        listener._on_frame(noise)
    assert listener.utterances == 0
    for _ in range(15):
        listener._on_frame(voice)
    for _ in range(50):
        listener._on_frame(noise)
    assert len(recordings) == 1
    assert recordings[0].duration_s < 3

    state.value = "GENERATING"
    for _ in range(50):
        listener._on_frame(noise)
    assert listener.barges == 0


def test_duplex_interrupts_generation_and_actual_playback():
    from types import SimpleNamespace
    from src.speech.duplex_listener import DuplexListener

    state = SimpleNamespace(value="GENERATING")
    player = SimpleNamespace(is_playing=False)
    interrupted = []
    agent = SimpleNamespace(
        sm=SimpleNamespace(state=state), player=player,
        interrupt=lambda: interrupted.append(True),
    )
    listener = DuplexListener(agent, source=object(), dispatch=lambda recording: None)
    listener._vad._webrtc = None
    listener._vad_barge._webrtc = None
    voice = np.full(480, 0.08, dtype=np.float32)
    quiet = np.zeros(480, dtype=np.float32)

    for _ in range(25):
        listener._on_frame(voice)
    assert listener.barges == 1
    assert interrupted == [True]
    for _ in range(50):
        listener._on_frame(quiet)

    state.value = "SPEAKING"
    player.is_playing = True
    for _ in range(25):
        listener._on_frame(voice)
    assert listener.barges == 2
    assert interrupted == [True, True]


def test_duplex_keeps_a_natural_pause_and_the_onset_frame():
    from types import SimpleNamespace
    from src.speech.duplex_listener import DuplexListener

    agent = SimpleNamespace(sm=SimpleNamespace(state=SimpleNamespace(value='LISTENING')))
    recordings = []
    listener = DuplexListener(agent, source=object(), dispatch=recordings.append)
    listener._vad._webrtc = None
    assert listener.status()['end_silence_s'] == listener._settings.silence_timeout_s
    voice = np.full(480, .08, dtype=np.float32)
    quiet = np.zeros(480, dtype=np.float32)
    for _ in range(12): listener._on_frame(voice)
    for _ in range(32): listener._on_frame(quiet)  # a 960 ms pause between words
    assert not recordings
    for _ in range(8): listener._on_frame(voice)
    for _ in range(50): listener._on_frame(quiet)
    assert len(recordings) == 1
    assert recordings[0].duration_s >= 2.8


def test_presegmented_clip_skips_second_vad_filter():
    from types import SimpleNamespace
    from src.speech.whisper_engine import WhisperEngine

    seen = []
    class Model:
        def transcribe(self, audio, **kwargs):
            seen.append(kwargs)
            return iter([SimpleNamespace(text='hello', start=0., end=.8,
                                         no_speech_prob=.1, avg_logprob=-.2)]), SimpleNamespace(language='en')
    engine = WhisperEngine()
    engine._model = Model()
    engine._info = {'device': 'cpu'}
    result = engine.transcribe(np.full(16000, .08, dtype=np.float32), 16000, vad_filter=False)
    assert result.text == 'hello'
    assert seen[0]['vad_filter'] is False


def test_agent_marks_microphone_recordings_as_presegmented():
    from tests.conftest import FakeSTT, make_agent, recording

    class STT(FakeSTT):
        def transcribe(self, samples, sample_rate=16000, **kwargs):
            self.options = kwargs
            return super().transcribe(samples, sample_rate, **kwargs)

    stt = STT('hello robot')
    agent = make_agent(stt=stt, router_mode='deterministic')
    agent.start(warm_models=False)
    try:
        agent.handle_recording(recording(duration_s=1.0), speak=False)
        assert stt.options['vad_filter'] is False
    finally:
        agent.shutdown()


def test_duplex_long_capture_is_bounded_before_transcription():
    from types import SimpleNamespace
    from src.speech.duplex_listener import DuplexListener

    agent = SimpleNamespace(sm=SimpleNamespace(state=SimpleNamespace(value="LISTENING")))
    recordings = []
    listener = DuplexListener(agent, source=object(), dispatch=recordings.append)
    listener._vad._webrtc = None
    voice = np.full(480, 0.08, dtype=np.float32)
    for _ in range(550):
        listener._on_frame(voice)
    assert len(recordings) == 1
    assert recordings[0].truncated is True
    assert recordings[0].duration_s <= 15.1


def test_offline_whisper_resolves_existing_hugging_face_snapshot(tmp_path, monkeypatch):
    """A cached named checkpoint must work without a fabricated <cache>/<name> folder."""
    from dataclasses import replace
    import faster_whisper
    import faster_whisper.utils
    from config.settings import STTSettings
    from src.speech.whisper_engine import WhisperEngine
    snapshot = tmp_path/'snapshots'/'revision'
    snapshot.mkdir(parents=True)
    (snapshot/'model.bin').write_bytes(b'fake-checkpoint')
    observed = {}
    def resolve(name, **kwargs):
        observed['resolve'] = (name,kwargs)
        return str(snapshot)
    def model(source, **kwargs):
        observed['load'] = (source,kwargs)
        return object()
    monkeypatch.setattr(faster_whisper.utils,'download_model',resolve)
    monkeypatch.setattr(faster_whisper,'WhisperModel',model)
    settings = replace(STTSettings(),device='cpu',allow_download=False,download_root=str(tmp_path))
    info = WhisperEngine(settings).load()
    assert info['local_path'] == str(snapshot)
    assert observed['resolve'][1]['local_files_only'] is True
    assert observed['load'][0] == str(snapshot)
    assert observed['load'][1]['local_files_only'] is True
