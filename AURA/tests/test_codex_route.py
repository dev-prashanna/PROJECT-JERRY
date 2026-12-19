"""STT → Codex → Kokoro/GUI event path without a network model call."""

from __future__ import annotations

import time
import json
from types import SimpleNamespace

import numpy as np

from config.settings import Settings, OrchestratorSettings
from tests.conftest import FakeSTT, make_agent
from src.orchestrator.state_machine import State
from src.speech.audio_capture import Recording
from src.orchestrator.codex_bridge import CodexBridge


def test_codex_is_primary_backend_by_default(monkeypatch):
    monkeypatch.delenv('AURA_AGENT_BACKEND', raising=False)
    assert OrchestratorSettings().agent_backend == 'codex'


def test_codex_voice_uses_low_effort_with_configured_model(tmp_path, monkeypatch):
    monkeypatch.delenv('JERRY_CODEX_VOICE_REASONING_EFFORT', raising=False)
    args_file = tmp_path / 'args.json'
    prompt_file = tmp_path / 'prompt.txt'
    cli = tmp_path / 'fake-codex'
    cli.write_text(
        '#!/usr/bin/env python3\n'
        'import json, pathlib, sys\n'
        'args = sys.argv[1:]\n'
        f'pathlib.Path({str(args_file)!r}).write_text(json.dumps(args))\n'
        'pathlib.Path(args[args.index("--output-last-message") + 1]).write_text("Okay.")\n'
        f'pathlib.Path({str(prompt_file)!r}).write_text(sys.stdin.read())\n'
    )
    cli.chmod(0o755)
    assert CodexBridge(executable=str(cli), workspace=tmp_path).respond('Hello') == 'Okay.'
    args = json.loads(args_file.read_text())
    assert 'model_reasoning_effort=low' in args
    assert '-m' not in args  # Codex keeps the model selected in its own config.
    assert '0.9 seconds is only its default' in prompt_file.read_text()


def test_voice_turn_uses_codex_and_emits_spoken_response():
    settings = Settings().with_overrides(**{
        'memory.enabled': False,
        'orchestrator.agent_backend': 'codex',
    })
    agent = make_agent(settings=settings, stt=FakeSTT('Who is in the camera?'))
    received = []
    event_order = []
    calls = []
    agent.on('partial', lambda text: event_order.append(('partial', text)))
    agent.on('response', lambda record: (received.append(record.response), event_order.append(('response', record.response))))
    agent._route = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('legacy router called'))
    agent._codex_bridge.respond = lambda text, **kwargs: (calls.append((text, kwargs)) or 'I see Alex.')
    agent.start(warm_models=False)
    try:
        recording = SimpleNamespace(samples=np.zeros(1600, dtype=np.float32),
                                    sample_rate=16000, duration_s=0.1,
                                    started_at=time.time())
        record = agent.handle_recording(recording, speak=True)
        assert record.response == 'I see Alex.'
        assert calls[0][0] == 'Who is in the camera?'
        assert received == ['I see Alex.']
        assert event_order == [('partial', 'I see Alex.'), ('response', 'I see Alex.')]
        assert agent.tts.requests == ['I see Alex.']
        assert agent.player.played
        assert agent.status()['agent_backend'] == 'codex'
    finally:
        agent.shutdown()


def test_codex_turn_persists_fact_without_cloud_memory_call(tmp_path):
    settings = Settings().with_overrides(**{
        'orchestrator.agent_backend': 'codex',
        'memory.enabled': True,
        'memory.db_path': str(tmp_path / 'memory.sqlite'),
        'memory.asset_dir': str(tmp_path / 'assets'),
        'memory.face_recognition_enabled': False,
        'memory.object_memory_enabled': False,
        'memory.background_indexing': False,
        'memory.gemini_enabled': False,
        'memory.auto_learn_facts': True,
    })
    agent = make_agent(settings=settings)
    agent._codex_bridge.respond = lambda text, **kwargs: 'Nice to meet you, Priya.'
    agent.start(warm_models=False)
    try:
        record = agent.handle_text('My name is Priya', speak=False)
        assert record.error is None
        rows = agent.memory_engine.compartments.search('knowledge', query='Priya')
        assert any(row['value'] == 'Priya' for row in rows)
        assert any(f.object_value == 'Priya' for f in agent.memory_engine.store.list_facts())
    finally:
        agent.shutdown()


def test_codex_text_turn_advances_from_duplex_listening():
    settings = Settings().with_overrides(**{
        'memory.enabled': False,
        'orchestrator.agent_backend': 'codex',
    })
    agent = make_agent(settings=settings)
    agent._codex_bridge.respond = lambda text, **kwargs: 'Hello from JERRY.'
    agent.start(warm_models=False)
    try:
        agent.duplex_enabled = True
        agent.sm.transition(State.LISTENING, 'duplex enabled')
        record = agent.handle_text('Hello', speak=False)
        assert record.response == 'Hello from JERRY.'
        assert agent.sm.state is State.LISTENING
        assert [tr.current for tr in agent.sm.history][-3:] == [
            State.INTERPRETING, State.GENERATING, State.LISTENING,
        ]
    finally:
        agent.shutdown()


def test_cancelled_codex_turn_does_not_speak_or_record():
    settings = Settings().with_overrides(**{
        'memory.enabled': False,
        'orchestrator.agent_backend': 'codex',
    })
    agent = make_agent(settings=settings)

    def interrupted_reply(text, **kwargs):
        kwargs['cancel'].set()
        return 'An obsolete reply.'

    agent._codex_bridge.respond = interrupted_reply
    agent.start(warm_models=False)
    try:
        agent.duplex_enabled = True
        agent.sm.transition(State.LISTENING, 'duplex enabled')
        record = agent.handle_text('Hello', speak=True)
        assert record.metadata['cancelled'] is True
        assert record.response == ''
        assert agent.tts.requests == []
        assert len(agent.memory) == 0
        assert agent.sm.state is State.LISTENING
    finally:
        agent.shutdown()


def test_empty_duplex_capture_does_not_show_error_after_valid_transcript():
    settings = Settings().with_overrides(**{
        'memory.enabled': False,
        'orchestrator.agent_backend': 'codex',
    })
    agent = make_agent(settings=settings, stt=FakeSTT(''))
    errors = []
    agent.on('error', errors.append)
    agent.start(warm_models=False)
    try:
        agent.duplex_enabled = True
        agent.sm.transition(State.LISTENING, 'duplex enabled')
        recording = Recording(
            samples=np.zeros(16000, dtype=np.float32),
            sample_rate=16000, duration_s=1.0, device='duplex',
        )
        result = agent.handle_recording(recording, speak=False)
        assert result.error == 'empty transcript'
        assert errors == []
        assert agent.sm.state is State.LISTENING
    finally:
        agent.shutdown()
