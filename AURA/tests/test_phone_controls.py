"""Phone playback completion, interruption and GPS grounding without hardware."""
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from src.speech.audio_player import AudioPlayer


class Phone:
    def __init__(self, fail=False):
        self.fail = fail
        self.played = threading.Event()
        self.complete = threading.Event()
        self.stopped = 0
        self.ident = 1

    def base_url(self):
        return 'http://phone/session/'

    def play_audio(self, audio, rate, **kwargs):
        if self.fail:
            raise RuntimeError('Phone unavailable')
        self.played.set()
        return {'audio_id': self.ident, 'audio_state': 'playing'}

    def status(self, **kwargs):
        return {'audio_id': self.ident, 'audio_state': 'completed' if self.complete.is_set() else 'playing',
            'audio_route': 'phone_speaker'}

    def stop_audio(self, **kwargs):
        self.stopped += 1
        self.ident += 1
        return {'audio_state': 'stopped'}


def wait_for(predicate):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if predicate(): return
        time.sleep(.01)
    assert predicate()


def test_phone_playback_waits_for_completion():
    phone = Phone()
    player = AudioPlayer(phone_client=phone, output_target='phone')
    done = []
    try:
        assert player.play(np.zeros(2400), 24000, on_done=done.append)
        assert phone.played.wait(1)
        assert player.is_playing
        assert done == []
        phone.complete.set()
        wait_for(lambda: bool(done))
        assert done == [True]
        assert player.status()['chunks_played'] == 1
    finally:
        player.close()


def test_phone_stop_cancels_remote_audio_and_pending_chunks():
    phone = Phone()
    player = AudioPlayer(phone_client=phone, output_target='phone')
    try:
        player.play(np.zeros(2400), 24000)
        assert phone.played.wait(1)
        player.play(np.zeros(2400), 24000)
        player.stop()
        assert phone.stopped >= 1
        assert not player.is_playing
        assert player.pending == 0
        assert player.status()['chunks_played'] == 0
    finally:
        player.close()


def test_phone_failure_never_reports_completed_or_plays_on_laptop(monkeypatch):
    player = AudioPlayer(phone_client=Phone(fail=True), output_target='phone')
    monkeypatch.setattr(player, '_play_via_cli', lambda *args: pytest.fail('Unexpected local fallback'))
    done = []
    try:
        player.play(np.zeros(240), 24000, on_done=done.append)
        wait_for(lambda: bool(done))
        assert done == [False]
        assert player.last_error == 'Phone unavailable'
        assert player.status()['chunks_played'] == 0
    finally:
        player.close()


def test_phone_stop_during_upload_cancels_after_ack():
    entered, release = threading.Event(), threading.Event()
    phone = Phone()
    original = phone.play_audio
    def upload(*args, **kwargs):
        entered.set()
        assert release.wait(2)
        return original(*args, **kwargs)
    phone.play_audio = upload
    player = AudioPlayer(phone_client=phone, output_target='phone')
    try:
        player.play(np.zeros(2400), 24000)
        assert entered.wait(1)
        stop = threading.Thread(target=player.stop)
        stop.start()
        wait_for(player._phone_cancel.is_set)
        release.set()
        stop.join(3)
        assert not stop.is_alive()
        assert phone.stopped >= 1
        assert not player.is_playing
        assert player.status()['chunks_played'] == 0
    finally:
        release.set()
        player.close()


@pytest.mark.parametrize('question', ['Where am I?', 'Where are you?', 'What is my GPS location?', 'Show my coordinates'])
def test_geographic_questions_use_phone_location_tool(question):
    from src.intelligence.intent_classifier import DeterministicRouter
    plan = DeterministicRouter().route(question).plan
    assert plan.tool == 'get_phone_location'
    assert not plan.requires_camera


def test_location_tool_gives_grounded_answer_offline():
    from tests.conftest import make_agent
    from config.settings import Settings
    agent = make_agent(router_mode='deterministic', settings=Settings().with_overrides(**{'orchestrator.offline': True}))
    agent.ctx.phone_client = SimpleNamespace(status=lambda: {
        'location_permission': True, 'location_enabled': True,
        'location': {'latitude': 27.7, 'longitude': 85.3, 'age_s': 2, 'accuracy_m': 5,
            'provider': 'gps', 'mock': True}})
    agent.start(warm_models=False)
    try:
        record = agent.handle_text('Where am I?', speak=False)
        assert '27.700000, 85.300000' in record.response
        assert 'MOCK' in record.response
        assert 'accuracy' in record.response
        assert record.response_strategy == 'phone_location'
    finally:
        agent.shutdown()


def test_phone_performance_is_delivered_with_its_audio():
    phone = Phone()
    metadata = {'utterance_id': 'test', 'cues': [], 'expression': {'emotion': 'happy'}}
    received = []
    def speech(audio, rate, performance, **kwargs):
        received.append((len(audio), rate, performance))
        return phone.play_audio(audio, rate, **kwargs)
    phone.play_speech = speech
    player = AudioPlayer(phone_client=phone, output_target='phone')
    done = []
    try:
        player.play(np.zeros(2400), 24000, performance=metadata, on_done=done.append)
        assert phone.played.wait(1)
        assert received == [(2400, 24000, metadata)]
        assert done == []
        phone.complete.set()
        wait_for(lambda: bool(done))
        assert done == [True]
    finally:
        player.close()


def test_normal_agent_response_retains_phone_animation(monkeypatch):
    from tests.conftest import make_agent
    agent = make_agent(router_mode='deterministic')
    agent.player.output_target = 'phone'
    metadata = {'cues': [{'start': 0, 'end': .1, 'viseme': 'open', 'open': .5}]}
    generated = []
    def performance(text):
        generated.append(text)
        return SimpleNamespace(audio=np.zeros(2400), performance=metadata)
    agent.tts.synthesize_performance = performance
    played = []
    monkeypatch.setattr(agent.player, 'play', lambda audio, rate, **kw: played.append(kw) or True)
    agent.start(warm_models=False)
    try:
        record = agent.handle_text('Hello', speak=True)
        assert generated == [record.response]
        assert played[0]['performance']['cues'] == metadata['cues']
        assert played[0]['performance']['expression_source'] == 'text_rules'
    finally:
        agent.shutdown()
