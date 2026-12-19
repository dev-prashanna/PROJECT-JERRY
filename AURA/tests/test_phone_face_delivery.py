"""Main-model delivery metadata stays out of chat/speech, including token splits."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.intelligence.face_delivery import FaceDeliveryDecoder
from tests.conftest import make_agent


def test_prefix_is_split_safe_at_every_character_boundary():
    raw='[face:shy:0.8:0.6]You are very kind.'
    for split in range(len(raw)+1):
        decoder=FaceDeliveryDecoder()
        text=decoder.feed(raw[:split])+decoder.feed(raw[split:])+decoder.finish()
        assert text=='You are very kind.'
        assert decoder.pose['emotion']=='shy'
        assert decoder.pose['blush']==.6
    decoder=FaceDeliveryDecoder()
    assert ''.join(decoder.feed(c) for c in raw)+decoder.finish()=='You are very kind.'


@pytest.mark.parametrize('prefix', ['[face:bogus:1:0]', '[face:happy:2:0]', '[face:happy:NaN:0]', '[face:happy:..:0]'])
def test_bad_control_metadata_is_removed_without_changing_spoken_text(prefix):
    decoder=FaceDeliveryDecoder()
    assert decoder.feed(prefix+'Hello.')+decoder.finish()=='Hello.'
    assert decoder.pose is None


def test_control_buffer_is_bounded_and_ordinary_brackets_survive():
    decoder=FaceDeliveryDecoder()
    assert decoder.feed('[PASS] [a list]')+decoder.finish()=='[PASS] [a list]'
    decoder=FaceDeliveryDecoder()
    assert decoder.feed('[face:'+'x'*500)==''
    assert len(decoder.pending)<=128
    assert decoder.feed(']Hello.')=='Hello.'
    decoder=FaceDeliveryDecoder()
    assert decoder.feed('[face:happy:0.5')+decoder.finish()==''


def phone_agent(monkeypatch, answer, streaming=False):
    agent=make_agent(router_mode='deterministic',answer=answer)
    agent.player.output_target='phone'
    generated=[];played=[]
    def performance(text):
        generated.append(text)
        return SimpleNamespace(audio=np.zeros(2400),performance={
            'cues':[dict(start=0,end=.1,viseme='rest',open=0)],
            'expression':{'emotion':'neutral'},'timing_source':'kokoro_durations'})
    agent.tts.synthesize_performance=performance
    monkeypatch.setattr(agent.player,'play',lambda audio,rate,**kw:played.append(kw) or True)
    if streaming:
        agent.duplex_enabled=True
        agent.generator.client.stream_chat=lambda *args,**kwargs: iter(answer)
    agent.start(warm_models=False)
    return agent,generated,played


@pytest.mark.parametrize('streaming',[False,True])
def test_main_llm_controls_face_in_the_same_reply_and_never_speaks_control_tokens(monkeypatch,streaming):
    answer='[face:shy:0.8:0.6]You are very kind. Thank you.'
    agent,generated,played=phone_agent(monkeypatch,answer,streaming)
    try:
        record=agent.handle_text('Tell me something nice',speak=True)
        assert record.response=='You are very kind. Thank you.'
        assert all('[face:' not in text for text in generated)
        assert played and all(job['performance']['expression']['emotion']=='shy' for job in played)
        assert record.metadata['phone_face_delivery']['source']=='main_llm'
        assert '[face:' not in agent.memory.last_response
        assert record.metadata['face_expression']['blush']==.6
        if not streaming:
            calls=agent.generator.client.calls
            assert len(calls)==1
            assert any('delivery prefix' in m['content'] for m in calls[0]['messages'])
    finally:
        agent.shutdown()


def test_disabling_llm_expressions_uses_local_expression_fallback(monkeypatch):
    agent,generated,played=phone_agent(monkeypatch,'A normal reply.')
    agent.phone_face_emotions=False
    try:
        record=agent.handle_text('Tell me something nice',speak=True)
        assert record.metadata['phone_face_enabled'] is False
        assert played[0]['performance']['expression_source']=='text_rules'
        assert not any('delivery prefix' in m['content'] for m in agent.generator.client.calls[0]['messages'])
    finally:
        agent.shutdown()


def test_codex_phone_reply_uses_contextual_face_prefix_without_speaking_it(monkeypatch):
    agent,generated,played=phone_agent(monkeypatch,'unused')
    calls=[]
    reactions=[]
    agent.phone_face=SimpleNamespace(react=reactions.append)
    agent._codex_bridge=SimpleNamespace(respond=lambda text,**kwargs:
        calls.append(kwargs) or '[face:surprised:0.8:0.0]That is shocking!')
    try:
        record=agent.handle_text('I have shocking news',speak=True)
        assert reactions==['I have shocking news']
        assert calls[0]['face_delivery'] is True
        assert record.response=='That is shocking!'
        assert record.metadata['phone_face_delivery']['source']=='main_llm'
        assert played[0]['performance']['expression']['emotion']=='surprised'
        assert generated==['That is shocking!']
    finally:
        agent.shutdown()
