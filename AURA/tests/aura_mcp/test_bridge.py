import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from aura_mcp.ipc import AuraSocketServer, call
from aura_mcp.service import AuraService, BridgeError
from src.intelligence.conversation_memory import ConversationMemory
from src.memory.models import EntityType, MemoryEntity
from src.memory.event_models import ConversationEvent, EventType
from src.memory.store import MemoryStore
from src.perception.frame_buffer import Frame
from src.perception.depth_engine import DepthFrame


class Resolver:
    def __init__(self, store):
        self.store = store

    def get_or_create(self, name, entity_type):
        found = self.store.find_entities_by_name(name)
        if found:
            return found[0]
        return self.store.upsert_entity(MemoryEntity(canonical_name=name, entity_type=EntityType.CONCEPT))


class Scheduler:
    def start(self):
        pass

    def submit(self, payload):
        self.payload = payload
        return SimpleNamespace(done=threading.Event(), error=None, dropped=False,
                               result=SimpleNamespace(request_id='r1', response='reply',
                                                      evidence_text='visual', error=None, started_at=time.time(),
                                                      model_dump=lambda mode: {'response': 'reply'}))

    def wait(self, job, timeout):
        job.done.set()

    def cancel_current(self):
        return True

    def cancel_pending(self):
        return 1


@pytest.fixture
def service(tmp_path):
    store = MemoryStore(tmp_path / 'memory.sqlite')
    store.open()
    def record_event(event_type, content, **kwargs):
        store.upsert_session('test_session')
        event = ConversationEvent(session_id='test_session', event_type=EventType(event_type),
                                  content=content, metadata=kwargs.get('metadata') or {})
        store.insert_event(event)
        return {'ok': True, 'event_id': event.event_id}
    agent = SimpleNamespace(memory_engine=SimpleNamespace(store=store, resolver=Resolver(store), record_event=record_event),
                            memory=ConversationMemory(), _lock=threading.RLock(), _pinned_context='',
                            camera=SimpleNamespace(snapshot=lambda wait_s: Frame(np.zeros((4, 6, 3), dtype=np.uint8), 3, time.time(), width=6, height=4)),
                            scheduler=Scheduler(), generator=SimpleNamespace(system_prompt='old'),
                            duplex=object(), set_duplex=lambda enabled: {'enabled': enabled},
                            stop_speaking=lambda: None,
                            status=lambda: {'camera': {'status': 'running'}, 'gpu': {}, 'vram': {}})
    depth = DepthFrame(3, time.time(), np.arange(24, dtype=np.float32).reshape(4, 6),
                       np.zeros((4, 6, 3), dtype=np.uint8), 2.0)
    result = AuraService(agent, SimpleNamespace(latest=lambda: depth))
    yield result
    store.close()


def test_memory_crud_and_context(service):
    added = service.memory_add('robot', 'color', 'blue', {'source': 'test'}, ['design'])['fact']
    memory_id = added['fact_id']
    assert added['metadata']['tags'] == ['design']
    assert service.memory_search('blue')['facts'][0]['fact_id'] == memory_id
    updated = service.memory_update(memory_id, 'red')['fact']
    assert updated['fact_id'] != memory_id
    assert updated['metadata']['source'] == 'test'
    assert service.memory_list()['facts'][0]['object_value'] == 'red'
    assert service.memory_pin_context('Prefer concise replies')['scope'] == 'next_generated_reply'
    assert service.memory_list()['pinned_context'] == 'Prefer concise replies'
    assert service.memory_clear()['cleared'] == 'short_term_context'
    assert service.memory_list()['pinned_context'] == ''
    assert service.memory_delete(updated['fact_id'])['deleted'] == updated['fact_id']
    with pytest.raises(BridgeError) as error:
        service.memory_delete(updated['fact_id'])
    assert error.value.code == 'not_found'
    directive = service.memory_add('AURA', 'instruction', 'Be brief', kind='directive')['fact']
    assert service.agent._mcp_directives == ['Be brief']
    service.memory_delete(directive['fact_id'])
    assert service.agent._mcp_directives == []
    episode = service.memory_add('', '', 'A useful past event', kind='episode')['event']
    assert service.memory_search('useful')['events'][0]['event_id'] == episode['event_id']
    changed = service.memory_update(episode['event_id'], 'A revised event')['event']
    assert changed['event_id'] != episode['event_id']
    assert service.memory_delete(changed['event_id'])['deleted'] == changed['event_id']


def test_streams_controls_and_prompts(service):
    camera = service.get_camera_frame()
    burst = service.sample_camera_stream(count=3, interval_s=.05, save_images=False)
    depth = service.get_depth_map()
    assert camera['width'] == 6
    assert burst['count'] == 3
    assert burst['unique_frames'] == 1
    assert all(frame['image_path'] is None for frame in burst['frames'])
    with pytest.raises(BridgeError):
        service.sample_camera_stream(count=9)
    assert depth['center'] == 15.0
    assert depth['unit'] == 'relative'
    assert service.get_sensor_readings()['imu']['available'] is False
    assert service.send_prompt('hello')['reply'] == 'reply'
    assert service.agent.scheduler.payload['speak'] is False
    assert service.set_system_state('set_duplex', 'off')['duplex']['enabled'] is False
    assert service.set_system_state('set_persona', 'new')['persona'] == 'updated'
    assert service.agent.generator.system_prompt == 'new'
    assert service.set_system_state('cancel_active')['cancel_requested'] is True
    assert service.set_system_state('stop_speech')['speech'] == 'stop requested'
    service.agent.memory.record(user_transcript='what is this?', final_response='a cup', visual_observation='cup on desk')
    assert service.get_recent_interactions()['interactions'][0]['visual_observation'] == 'cup on desk'


def test_socket_roundtrip_and_errors(service, tmp_path, monkeypatch):
    path = tmp_path / 'aura.sock'
    monkeypatch.setenv('AURA_MCP_SOCKET', str(path))
    server = AuraSocketServer(service, path)
    server.start()
    try:
        assert call('get_status')['bridge'] == 'connected'
        assert call('get_camera_frame', save_image=False)['image_path'] is None
        assert call('memory_add', subject='AURA', predicate='mode', value='test')['fact']['object_value'] == 'test'
        with pytest.raises(BridgeError) as error:
            call('no_such_method')
        assert error.value.code == 'unknown_method'
    finally:
        server.stop()


def test_headless_agent_restart_connects_mcp(tmp_path, monkeypatch):
    from config.settings import Settings
    from src.orchestrator.bootstrap import build_agent

    socket_file = tmp_path / 'restart.sock'
    monkeypatch.setenv('AURA_MCP_SOCKET', str(socket_file))
    settings = Settings().with_overrides(**{
        'orchestrator.agent_backend': 'codex',
        'memory.enabled': True,
        'memory.db_path': str(tmp_path / 'memory.sqlite'),
        'memory.asset_dir': str(tmp_path / 'assets'),
        'memory.face_recognition_enabled': False,
        'memory.background_indexing': False,
        'memory.object_memory_enabled': False,
    })
    for _ in range(2):
        agent = build_agent(settings, with_camera=False, with_stt=False, with_tts=False)
        agent.start(warm_models=False)
        server = AuraSocketServer(AuraService(agent), socket_file)
        server.start()
        try:
            status = call('get_status')['status']
            assert status['agent_backend'] == 'codex'
            assert status['memory']['compartments'] == {
                'persons': 0, 'objects': 0, 'places_scenes': 0, 'knowledge': 0,
            }
        finally:
            server.stop()
            agent.shutdown()
    with pytest.raises(BridgeError) as error:
        call('get_status')
    assert error.value.code == 'aura_offline'
