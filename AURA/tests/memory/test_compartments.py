"""Compartment persistence and the two pending visual teaching loops."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from aura_mcp.service import AuraService, BridgeError
from src.memory.compartments import CompartmentMemory
from src.memory.face_memory import DetectedFace, FaceMemoryService
from src.memory.models import EntityType, ForgetRequest, MemoryEntity, MemoryFact
from src.memory.object_isolation import GroundedRegion
from tests.memory.conftest import FakeFaceBackend, face_image


def test_four_compartments_survive_reopen_and_filter_vector_models(store):
    compartments = CompartmentMemory(store)
    person = compartments.upsert('persons', full_name='Alex', relationship='friend',
                                 embedding=[1.0, 0.0], embedding_model='face-model')
    obj = compartments.upsert('objects', label='custom PCB', description='motor driver',
                              embedding=[0.0, 1.0], embedding_model='clip-model')
    scene = compartments.upsert('places_scenes', label='bedroom', description='pink walls',
                                spatial_context={'near': 'desk'}, depth_summary={'unit': 'relative'})
    fact = compartments.upsert('knowledge', label='preferred voice', value='heart',
                               kind='preference')
    assert compartments.counts() == {'persons': 1, 'objects': 1, 'places_scenes': 1, 'knowledge': 1}
    assert compartments.search('persons', embedding=[1, 0], embedding_model='face-model')[0]['record_id'] == person['record_id']
    assert compartments.search('persons', embedding=[1, 0], embedding_model='different-model') == []
    assert compartments.search('objects', embedding=[0, 1], embedding_model='clip-model')[0]['record_id'] == obj['record_id']
    assert compartments.get('places_scenes', scene['record_id'])['depth_summary'] == {'unit': 'relative'}
    assert compartments.search('knowledge', query='preferred voice')[0]['record_id'] == fact['record_id']
    assert store.schema_version >= 4


def _service(engine, image):
    frame = SimpleNamespace(image=image, tag='frame_test')
    agent = SimpleNamespace(
        memory_engine=engine, camera=SimpleNamespace(snapshot=lambda wait_s: frame),
        vlm=None, _lock=threading.RLock(), _mcp_directives=[], _codex_user_text='',
    )
    return AuraService(agent)


def test_unknown_face_name_then_recall(engine):
    engine.face_service = FaceMemoryService(engine.store, FakeFaceBackend())
    service = _service(engine, face_image(seed=1))
    unknown = service.vision_identify_person()
    assert unknown['status'] == 'unknown'
    service.agent._codex_user_text = 'My name is Prashanna Tiwari'
    enrolled = service.memory_enroll_pending_person()
    assert enrolled['status'] == 'enrolled'
    assert enrolled['person']['image_path']
    assert service.vision_identify_person()['name'] == 'Prashanna Tiwari'
    assert service.vision_identify_person()['status'] == 'matched'


def test_unknown_object_label_then_recall(engine):
    class Embedder:
        model_id = 'test-visual'

        def encode(self, crop):
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    engine.embedder = Embedder()
    engine.grounder = SimpleNamespace(locate=lambda image, question: [
        GroundedRegion(bbox_xyxy=(20, 20, 90, 90), label='object', source='test')
    ])
    engine.segmenter = SimpleNamespace(segment=lambda image, bbox: image[bbox[1]:bbox[3], bbox[0]:bbox[2]])
    service = _service(engine, np.full((120, 160, 3), 120, dtype=np.uint8))
    assert service.vision_identify_object()['status'] == 'unknown'
    service.agent._codex_user_text = 'This is my custom ESP32 motor driver PCB'
    saved = service.memory_enroll_pending_object()
    assert saved['label'] == 'my custom ESP32 motor driver PCB'
    assert saved['object']['image_path']
    assert service.vision_identify_object()['status'] == 'matched'
    assert service.vision_identify_object()['label'] == saved['label']


def test_pending_person_requires_actual_self_identification(engine):
    engine.face_service = FaceMemoryService(engine.store, FakeFaceBackend())
    service = _service(engine, face_image(seed=1))
    service.vision_identify_person()
    service.agent._codex_user_text = 'That person is Alex'
    with pytest.raises(BridgeError, match='state their own name'):
        service.memory_enroll_pending_person()
    assert engine.compartments.counts()['persons'] == 0


def test_scene_upsert_keeps_private_frame_and_relative_depth(engine):
    service = _service(engine, np.full((80, 120, 3), 80, dtype=np.uint8))
    service.depth_service = SimpleNamespace(latest=lambda: SimpleNamespace(
        depth=np.ones((80, 120), dtype=np.float32), age_s=0.1, frame_id=12,
    ))
    scene = service.memory_upsert_scene('bedroom', 'pink walls')['scene']
    assert scene['depth_summary']['unit'] == 'relative'
    assert scene['depth_summary']['center'] == 1.0
    assert scene['image_path']
    from pathlib import Path
    assert Path(scene['image_path']).exists()


def test_delete_compartment_removes_record_and_owned_snapshot(engine):
    from pathlib import Path
    service = _service(engine, np.full((80, 120, 3), 80, dtype=np.uint8))
    saved = service.memory_upsert_scene('workshop', 'tools on the wall')['scene']
    image = Path(saved['image_path'])
    assert image.exists()
    result = service.memory_delete_compartment('places_scenes', saved['record_id'])
    assert result['deleted'] is True
    assert engine.compartments.get('places_scenes', saved['record_id']) is None
    assert not image.exists()


def test_knowledge_directive_reaches_codex_context_and_can_be_removed(engine):
    service = _service(engine, np.zeros((8, 8, 3), dtype=np.uint8))
    record = service.memory_upsert_knowledge('style', 'Be brief', kind='directive')['knowledge']
    assert service.agent._mcp_directives == ['Be brief']
    service.memory_delete_compartment('knowledge', record['record_id'])
    assert service.agent._mcp_directives == []


def test_scene_partial_update_preserves_context_and_visual_embedding(engine):
    service = _service(engine, np.zeros((8, 8, 3), dtype=np.uint8))
    original = service.memory_upsert_scene(
        'workshop', 'old description', spatial_context={'near': 'desk'},
        depth_summary={'unit': 'relative'}, embedding=[1, 0],
        embedding_model='scene-visual', capture_current=False,
    )['scene']
    updated = service.memory_upsert_scene(
        'workshop', 'new description', record_id=original['record_id'],
        capture_current=False,
    )['scene']
    assert updated['spatial_context'] == {'near': 'desk'}
    assert updated['depth_summary'] == {'unit': 'relative'}
    assert updated['embedding_model'] == 'scene-visual'
    assert engine.compartments.search(
        'places_scenes', embedding=[1, 0], embedding_model='scene-visual',
    )[0]['record_id'] == original['record_id']
    assert engine.compartments.search(
        'places_scenes', query='new description',
    )[0]['record_id'] == original['record_id']
    cleared = service.memory_upsert_scene(
        'workshop', 'new description', record_id=original['record_id'],
        spatial_context={}, capture_current=False,
    )['scene']
    assert cleared['spatial_context'] == {}
    assert cleared['depth_summary'] == {'unit': 'relative'}


def test_legacy_person_forget_removes_compartment_copy(engine):
    engine.face_service = FaceMemoryService(engine.store, FakeFaceBackend())
    service = _service(engine, face_image(seed=1))
    assert service.vision_identify_person()['status'] == 'unknown'
    service.agent._codex_user_text = 'My name is Prashanna Tiwari'
    person = service.memory_enroll_pending_person()['person']
    assert engine.delete_memory(ForgetRequest(
        entity_id=person['metadata']['legacy_entity_id'],
    )).ok
    assert engine.compartments.get('persons', person['record_id']) is None
    assert service.vision_identify_person()['status'] == 'unknown'


def test_legacy_object_and_fact_forget_remove_compartment_copies(engine):
    entity = engine.store.upsert_entity(MemoryEntity(
        canonical_name='driver', entity_type=EntityType.OBJECT,
    ))
    object_record = engine.compartments.upsert(
        'objects', label='driver', metadata={'legacy_entity_id': entity.entity_id},
    )
    fact = engine.store.insert_fact(MemoryFact(
        subject_entity_id=entity.entity_id, predicate='color', object_value='blue',
    ))
    engine.compartments.upsert(
        'knowledge', record_id=fact.fact_id, label='color', value='blue', kind='fact',
    )
    assert engine.delete_memory(ForgetRequest(entity_id=entity.entity_id)).ok
    assert engine.compartments.get('objects', object_record['record_id']) is None
    assert engine.compartments.get('knowledge', fact.fact_id) is None

    standalone = engine.store.insert_fact(MemoryFact(predicate='voice', object_value='heart'))
    engine.compartments.upsert(
        'knowledge', record_id=standalone.fact_id, label='voice', value='heart', kind='fact',
    )
    assert engine.delete_memory(ForgetRequest(fact_id=standalone.fact_id)).ok
    assert engine.compartments.get('knowledge', standalone.fact_id) is None


def test_object_identification_loads_vlm_on_first_use(engine):
    class Embedder:
        model_id = 'test-visual'

        def encode(self, crop):
            return np.array([1, 0], dtype=np.float32)

    calls = []
    engine.embedder = Embedder()
    service = _service(engine, np.zeros((80, 100, 3), dtype=np.uint8))
    service.agent.vlm = SimpleNamespace(
        is_loaded=False,
        ask=lambda frame, question: (calls.append(question) or
                                     SimpleNamespace(usable=True, raw_answer='A circuit board')),
    )
    result = service.vision_identify_object()
    assert calls == ['What is this object?']
    assert result['description'] == 'A circuit board'


def test_object_identification_gets_vlm_before_warmup(engine):
    class Embedder:
        model_id = 'test-visual'

        def encode(self, crop):
            return np.array([1, 0], dtype=np.float32)

    engine.embedder = Embedder()
    service = _service(engine, np.zeros((80, 100, 3), dtype=np.uint8))
    calls = []
    service.agent._get_vlm = lambda: (
        calls.append('created') or SimpleNamespace(
            ask=lambda frame, question: SimpleNamespace(
                usable=True, raw_answer='A small motor',
            ),
        )
    )
    result = service.vision_identify_object()
    assert calls == ['created']
    assert result['description'] == 'A small motor'


def test_multi_face_selection_reuses_original_frame(engine):
    class TwoFaces(FakeFaceBackend):
        def detect(self, image):
            return [DetectedFace((5, 5, 45, 45), .95),
                    DetectedFace((60, 5, 100, 45), .95)]

        def embed(self, image, face):
            return np.array([1, 0] if face.bbox_xyxy[0] < 50 else [0, 1],
                            dtype=np.float32)

    engine.face_service = FaceMemoryService(engine.store, TwoFaces())
    service = _service(engine, np.zeros((80, 120, 3), dtype=np.uint8))
    snapshots = []

    def changing_snapshot(wait_s):
        snapshots.append(1)
        return SimpleNamespace(image=np.full((80, 120, 3), len(snapshots), dtype=np.uint8),
                               tag=f'frame_{len(snapshots)}')

    service.agent.camera.snapshot = changing_snapshot
    first = service.vision_identify_person()
    assert first['status'] == 'multiple_faces'
    chosen = service.vision_identify_person(first['faces'][1]['face_id'])
    assert chosen['status'] == 'unknown'
    assert chosen['frame_id'] == first['frame_id']
    assert chosen['face_id'] == first['faces'][1]['face_id']
    assert len(snapshots) == 1


def test_demoting_directive_refreshes_codex_context(engine):
    service = _service(engine, np.zeros((8, 8, 3), dtype=np.uint8))
    directive = service.memory_upsert_knowledge('style', 'Be brief', kind='directive')['knowledge']
    assert service.agent._mcp_directives == ['Be brief']
    service.memory_upsert_knowledge(
        'style', 'A past instruction', kind='fact', record_id=directive['record_id'],
    )
    assert service.agent._mcp_directives == []


def test_scene_recapture_removes_replaced_and_failed_snapshots(engine):
    from pathlib import Path
    service = _service(engine, np.full((20, 20, 3), 50, dtype=np.uint8))
    first = service.memory_upsert_scene('desk')['scene']
    first_path = Path(first['image_path'])
    assert first_path.exists()
    second = service.memory_upsert_scene('desk', record_id=first['record_id'])['scene']
    second_path = Path(second['image_path'])
    assert second_path.exists() and second_path != first_path
    assert not first_path.exists()
    before = set(second_path.parent.glob('*.jpg'))
    with pytest.raises(BridgeError, match='label is required'):
        service.memory_upsert_scene('')
    assert set(second_path.parent.glob('*.jpg')) == before


def test_legacy_mcp_fact_update_and_delete_keep_knowledge_in_sync(engine):
    service = _service(engine, np.zeros((8, 8, 3), dtype=np.uint8))
    fact = engine.store.insert_fact(MemoryFact(predicate='color', object_value='blue'))
    engine.compartments.upsert(
        'knowledge', record_id=fact.fact_id, label='color', predicate='color',
        value='blue', kind='fact',
    )
    updated = service.memory_update(fact.fact_id, 'red')
    new_id = updated['fact']['fact_id']
    assert engine.compartments.get('knowledge', fact.fact_id) is None
    assert engine.compartments.get('knowledge', new_id)['value'] == 'red'
    assert service.memory_delete(new_id)['deleted'] == new_id
    assert engine.compartments.get('knowledge', new_id) is None


def test_codex_turn_learns_local_fact_and_retrieves_compartment_knowledge(engine):
    from dataclasses import replace
    engine.settings = replace(engine.settings, auto_learn_facts=True)
    engine.learn_codex_turn('My name is Prashanna', turn_id='turn_name')
    name_rows = engine.compartments.search('knowledge', query='Prashanna')
    assert any(row['value'] == 'Prashanna' for row in name_rows)

    engine.learn_codex_turn('Please remember that my favorite color is blue',
                            turn_id='turn_color')
    history = [{'role': 'user', 'content': 'Earlier question'}]
    engine.gemini_client = SimpleNamespace(
        chat_json=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError('cloud context selection should not run')
        )
    )
    selected_history, block = engine.prepare_conversation_context(
        'What is my favorite color?', history,
        cloud_selection=False, include_compartments=True,
    )
    assert selected_history == history
    assert 'favorite color is blue' in block
