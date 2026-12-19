"""Facial-expression cues stay fresh, bounded and out of image-bearing prompts."""
from types import SimpleNamespace
import time

import numpy as np

from src.perception.face_emotion_service import (
    FaceEmotionService, phone_pose, prompt_hint,
)
from src.intelligence.prompt_builder import build_response_messages
from src.orchestrator.schemas import RequestRecord
from tests.conftest import make_agent


class Model:
    def __init__(self, label_index=0, score=.82):
        self.index, self.score, self.calls = label_index, score, 0

    def predict_emotions(self, crop, logits=False):
        assert crop.shape == (64, 64, 3)
        assert logits is False
        self.calls += 1
        scores = np.full(8, (1-self.score)/7, dtype=np.float32)
        scores[self.index] = self.score
        return 'ignored', scores


def overlay(faces=1, frame_id=1):
    return SimpleNamespace(age_s=0., frame_id=frame_id,
        faces=[object() for _ in range(faces)],
        face_crops_rgb=tuple(np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(faces)))


def test_fast_model_worker_produces_fresh_cue_and_drops_ambiguous_faces():
    model = Model()
    source = SimpleNamespace(latest=lambda: overlay())
    service = FaceEmotionService(None, overlay=source, model_factory=lambda: model, max_fps=10)
    service.start()
    try:
        deadline = time.monotonic() + 2
        while service.snapshot() is None and time.monotonic() < deadline:
            time.sleep(.01)
        observed = service.snapshot()
        assert observed and observed['label'] == 'anger'
        assert prompt_hint(observed) == 'The visible face appears angry.'
        assert phone_pose(observed)['emotion'] == 'angry'
        assert model.calls == 1  # one exact frame is never inferred twice
        source.latest = lambda: overlay(faces=2, frame_id=2)
        deadline = time.monotonic() + 2
        while service.snapshot() is not None and time.monotonic() < deadline:
            time.sleep(.01)
        assert service.snapshot() is None
        assert service.status()['state'] == 'multiple faces'
    finally:
        service.stop()


def test_uncertain_cue_needs_temporal_support_and_expires():
    model = Model(label_index=4, score=.55)
    service = FaceEmotionService(None, model_factory=lambda: model)
    service._model = model
    crop = np.zeros((64, 64, 3), dtype=np.uint8)
    service._process(crop, 1)
    assert service.snapshot() is None
    service._process(crop, 2)
    assert service.snapshot()['label'] == 'happiness'
    assert service.snapshot(max_age_s=-1) is None


def test_legacy_prompt_uses_only_a_short_visual_cue():
    record = RequestRecord(transcript='How are you?')
    record.metadata['face_observation'] = {'label':'sadness','confidence':.83,'frame_id':7}
    messages = build_response_messages(record)
    content = messages[-1]['content']
    assert 'The visible face appears sad.' in content
    assert 'confidence' not in content
    assert 'frame_id' not in content


def test_codex_receives_face_cue_without_image_or_extra_model_call():
    agent = make_agent(router_mode='deterministic')
    observed = {'label':'surprise','confidence':.81,'frame_id':21,'age_s':.1}
    agent.face_emotion = SimpleNamespace(snapshot=lambda: dict(observed),
        start=lambda: None, stop=lambda timeout_s=2.: None, status=lambda: {})
    calls = []
    agent._codex_bridge = SimpleNamespace(respond=lambda text, **kwargs:
        calls.append(kwargs) or 'That is surprising.')
    agent.start(warm_models=False)
    try:
        record = agent.handle_text('I have news', speak=False)
        assert record.response == 'That is surprising.'
        assert calls[0]['visual_hint'] == 'The visible face appears surprised.'
        assert record.metadata['face_observation']['label'] == 'surprise'
        assert 'observed_at' not in record.metadata['face_observation']
    finally:
        agent.shutdown()
