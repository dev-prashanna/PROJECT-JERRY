"""AURA runtime operations shared by the local socket server and tests."""
from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any


class BridgeError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _dump(obj: Any) -> Any:
    if hasattr(obj, 'model_dump'):
        return obj.model_dump(mode='json')
    return obj


def compute_depth_grid(depth: Any, rows: int = 3, cols: int = 4):
    """Per-cell normalized inverse-depth scores (1 = near, 0 = far)."""
    import numpy as np
    array = np.asarray(depth, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return None
    lo, hi = float(finite.min()), float(finite.max())
    span = hi - lo
    h, w = array.shape
    scores = []
    for row_index in range(rows):
        row_scores = []
        r0 = row_index * h // rows
        r1 = (row_index + 1) * h // rows
        for col_index in range(cols):
            c0 = col_index * w // cols
            c1 = (col_index + 1) * w // cols
            cell = array[r0:r1, c0:c1]
            cell = cell[np.isfinite(cell)]
            if cell.size == 0:
                row_scores.append(None)
            elif span <= 1e-9:
                row_scores.append(0.5)
            else:
                row_scores.append(round(float((cell.mean() - lo) / span), 3))
        scores.append(row_scores)
    return {
        'rows': rows,
        'cols': cols,
        'scores': scores,
        'convention': 'normalized inverse depth per cell: 1 = near, 0 = far',
    }


class AuraService:
    def __init__(self, agent: Any, depth_service: Any = None):
        self.agent = agent
        self.depth_service = depth_service
        self._lock = threading.RLock()
        self._pending_visual: dict[str, dict] = {}
        if getattr(agent, 'memory_engine', None) is not None:
            self._refresh_directives()

    def dispatch(self, method: str, params: dict[str, Any]) -> dict:
        operations = {
            'get_status': self.get_status,
            'get_camera_frame': self.get_camera_frame,
            'sample_camera_stream': self.sample_camera_stream,
            'get_depth_map': self.get_depth_map,
            'get_sensor_readings': self.get_sensor_readings,
            'get_recent_interactions': self.get_recent_interactions,
            'send_prompt': self.send_prompt,
            'set_system_state': self.set_system_state,
            'memory_list': self.memory_list,
            'memory_search': self.memory_search,
            'memory_add': self.memory_add,
            'memory_update': self.memory_update,
            'memory_delete': self.memory_delete,
            'memory_clear': self.memory_clear,
            'memory_pin_context': self.memory_pin_context,
            'memory_search_compartment': self.memory_search_compartment,
            'memory_upsert_person': self.memory_upsert_person,
            'memory_upsert_object': self.memory_upsert_object,
            'memory_upsert_scene': self.memory_upsert_scene,
            'memory_upsert_knowledge': self.memory_upsert_knowledge,
            'memory_delete_compartment': self.memory_delete_compartment,
            'vision_identify_person': self.vision_identify_person,
            'vision_identify_object': self.vision_identify_object,
            'memory_enroll_pending_person': self.memory_enroll_pending_person,
            'memory_enroll_pending_object': self.memory_enroll_pending_object,
        }
        if method not in operations:
            raise BridgeError('unknown_method', f'Unknown AURA operation: {method}')
        return operations[method](**params)

    def _engine(self):
        engine = getattr(self.agent, 'memory_engine', None)
        if engine is None or getattr(engine, 'store', None) is None:
            raise BridgeError('memory_unavailable', 'AURA persistent memory is unavailable')
        return engine

    def _compartments(self):
        engine = self._engine()
        if engine.compartments is None:
            raise BridgeError('memory_unavailable', 'AURA memory compartments are unavailable')
        return engine.compartments

    def memory_search_compartment(self, compartment: str, query: str = '',
                                  embedding: list[float] | None = None,
                                  embedding_model: str | None = None,
                                  limit: int = 10, min_similarity: float = -1.0):
        try:
            matches = self._compartments().search(
                compartment, query=query, embedding=embedding,
                embedding_model=embedding_model, limit=limit,
                min_similarity=min_similarity,
            )
        except ValueError as exc:
            raise BridgeError('invalid_argument', str(exc)) from exc
        return {'compartment': compartment, 'matches': matches}

    def memory_upsert_person(self, full_name: str, relationship: str = '', notes: str = '',
                             embedding: list[float] | None = None,
                             embedding_model: str | None = None,
                             image_path: str | None = None, metadata: dict | None = None,
                             record_id: str | None = None, consent_token: str | None = None):
        if embedding is not None or image_path:
            from src.memory.face_memory import normalize_equal
            from src.memory.permissions import validate_consent_token
            from src.memory.exceptions import MemoryError as AuraMemoryError
            if not consent_token:
                raise BridgeError('consent_required', 'Face data requires a consent token')
            try:
                consent = validate_consent_token(self._engine().store, consent_token)
            except AuraMemoryError as exc:
                raise BridgeError('consent_required', str(exc)) from exc
            if not normalize_equal(consent.subject_description, full_name):
                raise BridgeError('consent_required', 'Consent is for a different person')
        try:
            return {'person': self._compartments().upsert(
                'persons', record_id=record_id, full_name=full_name,
                relationship=relationship, notes=notes, embedding=embedding,
                embedding_model=embedding_model, image_path=image_path, metadata=metadata,
            )}
        except ValueError as exc:
            raise BridgeError('invalid_argument', str(exc)) from exc

    def memory_upsert_object(self, label: str, description: str = '',
                             embedding: list[float] | None = None,
                             embedding_model: str | None = None,
                             image_path: str | None = None, metadata: dict | None = None,
                             record_id: str | None = None):
        try:
            return {'object': self._compartments().upsert(
                'objects', record_id=record_id, label=label,
                description=description, embedding=embedding,
                embedding_model=embedding_model, image_path=image_path, metadata=metadata,
            )}
        except ValueError as exc:
            raise BridgeError('invalid_argument', str(exc)) from exc

    def memory_upsert_scene(self, label: str, description: str = '',
                            spatial_context: dict | None = None,
                            depth_summary: dict | None = None,
                            embedding: list[float] | None = None,
                            embedding_model: str | None = None,
                            image_path: str | None = None, metadata: dict | None = None,
                            record_id: str | None = None,
                            capture_current: bool = True):
        old = self._compartments().get('places_scenes', record_id) if record_id else None
        captured_path = None
        if capture_current:
            import numpy as np
            frame = self._fresh_frame()
            depth_frame = self.depth_service.latest() if self.depth_service else None
            if depth_frame is not None and depth_frame.age_s <= 5.0:
                values = depth_frame.depth
                finite = values[np.isfinite(values)]
                if finite.size:
                    center = float(values[values.shape[0] // 2, values.shape[1] // 2])
                    depth_summary = {
                        'unit': 'relative', 'convention': 'inverse',
                        'min': float(finite.min()), 'max': float(finite.max()),
                        'center': center if np.isfinite(center) else None,
                        'frame_id': depth_frame.frame_id,
                    }
            image_path = self._save_reference(frame.image, 'places_scenes')
            captured_path = image_path
            metadata = {**(metadata or {}), 'frame_id': frame.tag}
        try:
            scene = self._compartments().upsert(
                'places_scenes', record_id=record_id, label=label,
                description=description,
                **({'spatial_context': spatial_context} if spatial_context is not None else {}),
                **({'depth_summary': depth_summary} if depth_summary is not None else {}),
                embedding=embedding,
                embedding_model=embedding_model, image_path=image_path, metadata=metadata,
            )
        except ValueError as exc:
            if captured_path:
                self._compartments().remove_unreferenced_image(
                    captured_path, asset_dir=self._engine().settings.asset_dir,
                )
            raise BridgeError('invalid_argument', str(exc)) from exc
        except Exception:
            if captured_path:
                self._compartments().remove_unreferenced_image(
                    captured_path, asset_dir=self._engine().settings.asset_dir,
                )
            raise
        if captured_path and old and old.get('image_path') != captured_path and old.get('image_path'):
            self._compartments().remove_unreferenced_image(
                old['image_path'], asset_dir=self._engine().settings.asset_dir,
            )
        return {'scene': scene}

    def memory_upsert_knowledge(self, label: str, value: str, kind: str = 'fact',
                                subject: str = '', predicate: str = '',
                                metadata: dict | None = None, record_id: str | None = None):
        try:
            old = self._compartments().get('knowledge', record_id) if record_id else None
            record = self._compartments().upsert(
                'knowledge', record_id=record_id, label=label,
                value=value, kind=kind, subject=subject, predicate=predicate,
                metadata=metadata,
            )
            if kind == 'directive' or (old and old.get('kind') == 'directive'):
                self._refresh_directives()
            return {'knowledge': record}
        except ValueError as exc:
            raise BridgeError('invalid_argument', str(exc)) from exc

    def memory_delete_compartment(self, compartment: str, record_id: str):
        from src.memory.models import ForgetRequest
        from src.memory.store import expand_path
        engine = self._engine()
        try:
            record = self._compartments().get(compartment, record_id)
        except ValueError as exc:
            raise BridgeError('invalid_argument', str(exc)) from exc
        if record is None:
            raise BridgeError('not_found', 'Memory record does not exist')
        legacy_id = record['metadata'].get('legacy_entity_id')
        if legacy_id:
            result = engine.delete_memory(ForgetRequest(entity_id=legacy_id))
            if not result.ok:
                raise BridgeError('delete_failed', result.message or 'Could not delete legacy memory')
        deleted = self._compartments().delete(
            compartment, record_id, asset_dir=expand_path(engine.settings.asset_dir),
        )
        if compartment == 'knowledge' and record.get('kind') == 'directive':
            self._refresh_directives()
        return {'deleted': bool(legacy_id) or deleted, 'compartment': compartment, 'record_id': record_id}

    def _fresh_frame(self):
        camera = getattr(self.agent, 'camera', None)
        if camera is None:
            raise BridgeError('camera_unavailable', 'AURA camera is not configured')
        try:
            return camera.snapshot(wait_s=1.0)
        except Exception as exc:
            raise BridgeError('camera_unavailable', str(exc)) from exc

    def _pending(self, kind: str) -> dict:
        with self._lock:
            pending = self._pending_visual.get(kind)
            if pending and time.monotonic() - pending['created_at'] <= 120:
                return pending
            self._pending_visual.pop(kind, None)
        raise BridgeError('pending_expired', f'No recent unknown {kind} is waiting for a label')

    def _save_reference(self, image, kind: str) -> str:
        import cv2
        from src.memory.store import ensure_private_dir, expand_path
        from uuid import uuid4
        asset_dir = ensure_private_dir(expand_path(self._engine().settings.asset_dir) / kind)
        path = asset_dir / f'{uuid4().hex}.jpg'
        if not cv2.imwrite(str(path), image):
            raise BridgeError('capture_failed', 'Could not save visual reference')
        path.chmod(0o600)
        return str(path)

    def vision_identify_person(self, selected_face_id: str | None = None):
        engine = self._engine()
        face_service = engine.face_service
        if face_service is None:
            raise BridgeError('face_unavailable', 'Face recognition is disabled')
        if selected_face_id:
            selection = self._pending('face_selection')
            frame_image = selection['image']
            frame_id = selection['frame_id']
            faces = selection['faces']
        else:
            frame = self._fresh_frame()
            frame_image = frame.image
            frame_id = frame.tag
            faces = face_service.extract_embeddings(frame_image)
        if not faces:
            return {'status': 'no_face', 'frame_id': frame_id, 'message': 'No face is visible.'}
        if len(faces) > 1 and not selected_face_id:
            with self._lock:
                self._pending_visual['face_selection'] = {
                    'created_at': time.monotonic(), 'image': frame_image.copy(),
                    'frame_id': frame_id, 'faces': faces,
                }
            return {'status': 'multiple_faces', 'frame_id': frame_id,
                    'faces': [{'face_id': f.observation_id, 'bbox_xyxy': f.bbox_xyxy}
                              for f in faces],
                    'message': 'More than one person is visible. Select one face.'}
        face = next((f for f in faces if f.observation_id == selected_face_id), None) if selected_face_id else faces[0]
        if face is None:
            raise BridgeError('invalid_argument', 'Selected face is not in the cached frame')
        matches = self._compartments().search(
            'persons', embedding=face.embedding.tolist(),
            embedding_model=face_service.backend.name, limit=2, min_similarity=0.82,
        )
        if matches and (len(matches) == 1 or matches[0]['similarity'] - matches[1]['similarity'] >= 0.04):
            return {'status': 'matched', 'name': matches[0]['full_name'],
                    'similarity': matches[0]['similarity'], 'frame_id': frame_id,
                    'person': matches[0]}
        legacy = face_service.match_face(face.embedding)
        if legacy.status.value == 'matched' and legacy.entity_name:
            return {'status': 'matched', 'name': legacy.entity_name,
                    'similarity': legacy.similarity_score, 'frame_id': frame_id,
                    'source': 'legacy_face_memory'}
        with self._lock:
            self._pending_visual['person'] = {
                'created_at': time.monotonic(), 'image': frame_image.copy(),
                'embedding': face.embedding.copy(), 'bbox_xyxy': face.bbox_xyxy,
                'face_id': face.observation_id, 'face_count': len(faces),
                'model': face_service.backend.name, 'frame_id': frame_id,
            }
            self._pending_visual.pop('face_selection', None)
        return {'status': 'unknown', 'frame_id': frame_id, 'face_id': face.observation_id,
                'message': "I see a person, but I don't recognize them yet. What is your name?"}

    def memory_enroll_pending_person(self, consent_token: str | None = None):
        from src.memory.exceptions import MemoryError as AuraMemoryError
        pending = self._pending('person')
        transcript = getattr(self.agent, '_codex_user_text', '')
        match = re.search(r"\b(?:my name is|i am|i'm|call me)\s+([\w'\-]+(?:\s+[\w'\-]+){0,5})",
                          transcript, re.IGNORECASE)
        if not match:
            raise BridgeError('consent_required', 'The speaker must state their own name')
        name = match.group(1).strip().rstrip('.,!?')[:120]
        engine = self._engine()
        try:
            entity, _, _ = engine.face_service.enroll_identity(
                name, pending['image'], transcript=transcript,
                selected_face_id=pending['face_id'] if pending['face_count'] > 1 else None,
                consent_token=consent_token, frame_id=pending['frame_id'],
            )
        except AuraMemoryError as exc:
            raise BridgeError('enrollment_failed', str(exc)) from exc
        x1, y1, x2, y2 = pending['bbox_xyxy']
        image_path = self._save_reference(pending['image'][y1:y2, x1:x2], 'persons')
        person = self._compartments().upsert(
            'persons', full_name=entity.canonical_name,
            embedding=pending['embedding'], embedding_model=pending['model'],
            image_path=image_path, metadata={'legacy_entity_id': entity.entity_id,
                                              'frame_id': pending['frame_id']},
        )
        with self._lock:
            self._pending_visual.pop('person', None)
        return {'status': 'enrolled', 'name': person['full_name'], 'person': person}

    def vision_identify_object(self, question: str = 'What is this object?'):
        engine = self._engine()
        if engine.embedder is None:
            raise BridgeError('object_unavailable', 'Object recognition is disabled')
        frame = self._fresh_frame()
        image = frame.image
        from src.memory.object_isolation import GroundedRegion
        try:
            regions = engine.grounder.locate(image, question) if engine.grounder else []
        except Exception:
            regions = []
        if not regions:
            h, w = image.shape[:2]
            regions = [GroundedRegion(bbox_xyxy=(0, 0, w, h), label='object', source='full-frame')]
        if len(regions) > 1:
            return {'status': 'multiple_objects', 'frame_id': frame.tag,
                    'regions': [r.bbox_xyxy for r in regions[:5]]}
        region = regions[0]
        crop = engine.segmenter.segment(image, region.bbox_xyxy) if engine.segmenter else image
        embedding = engine.embedder.encode(crop)
        matches = self._compartments().search(
            'objects', embedding=embedding.tolist(),
            embedding_model=engine.embedder.model_id, limit=2,
            min_similarity=engine.settings.object_novelty_threshold,
        )
        if matches and (len(matches) == 1 or matches[0]['similarity'] - matches[1]['similarity'] >= 0.04):
            return {'status': 'matched', 'label': matches[0]['label'],
                    'object': matches[0], 'frame_id': frame.tag}
        description = ''
        vlm = getattr(self.agent, 'vlm', None)
        if vlm is None:
            get_vlm = getattr(self.agent, '_get_vlm', None)
            if callable(get_vlm):
                try:
                    vlm = get_vlm()
                except Exception:
                    vlm = None
        if vlm is not None:
            try:
                evidence = vlm.ask(frame, question)
                if evidence.usable:
                    description = evidence.raw_answer
            except Exception:
                pass
        with self._lock:
            self._pending_visual['object'] = {
                'created_at': time.monotonic(), 'crop': crop.copy(),
                'embedding': embedding.copy(), 'model': engine.embedder.model_id,
                'frame_id': frame.tag, 'description': description,
                'bbox_xyxy': region.bbox_xyxy,
            }
        return {'status': 'unknown', 'frame_id': frame.tag,
                'description': description,
                'message': "I don't have this object in memory yet. What do you call it?"}

    def memory_enroll_pending_object(self):
        pending = self._pending('object')
        transcript = getattr(self.agent, '_codex_user_text', '')
        match = re.search(r"\b(?:this is|it's|it is|that is)\s+(.+)", transcript, re.IGNORECASE)
        if not match:
            raise BridgeError('label_required', 'The user must provide an object label')
        label = match.group(1).strip().rstrip('.,!?')[:120]
        if not label:
            raise BridgeError('label_required', 'The object label is empty')
        image_path = self._save_reference(pending['crop'], 'objects')
        record = self._compartments().upsert(
            'objects', label=label, description=pending['description'],
            image_path=image_path, embedding=pending['embedding'],
            embedding_model=pending['model'],
            metadata={'frame_id': pending['frame_id'], 'bbox_xyxy': pending['bbox_xyxy']},
        )
        with self._lock:
            self._pending_visual.pop('object', None)
        return {'status': 'enrolled', 'label': record['label'], 'object': record}

    def _meta_table(self, store):
        store.execute('CREATE TABLE IF NOT EXISTS aura_mcp_metadata (fact_id TEXT PRIMARY KEY, metadata_json TEXT NOT NULL)')

    def _metadata(self, store, fact_id):
        self._meta_table(store)
        row = store.execute_fetchone('SELECT metadata_json FROM aura_mcp_metadata WHERE fact_id=?', (fact_id,))
        return json.loads(row[0]) if row else {}

    def _fact(self, store, fact):
        data = _dump(fact)
        data['metadata'] = self._metadata(store, fact.fact_id)
        return data

    def _refresh_directives(self):
        engine = self._engine()
        with self._lock:
            facts = engine.store.list_facts(limit=200)
            directives = [f.object_value for f in facts
                          if self._metadata(engine.store, f.fact_id).get('kind') == 'directive']
            if getattr(engine, 'compartments', None) is not None:
                directives.extend(
                    row[0] for row in engine.store.execute_fetchall(
                        "SELECT value FROM compartment_knowledge WHERE kind = 'directive' AND value != '' "
                        "ORDER BY updated_at DESC"
                    )
                )
            with self.agent._lock:
                self.agent._mcp_directives = directives

    def get_status(self):
        return {'status': self.agent.status(), 'bridge': 'connected'}

    def _save_image(self, image, prefix):
        import cv2
        target = Path(tempfile.mkdtemp(prefix='aura-capture-')) / (prefix + '.png')
        if not cv2.imwrite(str(target), image):
            raise BridgeError('capture_failed', 'Could not encode image')
        return str(target)

    def get_camera_frame(self, save_image: bool = True):
        camera = getattr(self.agent, 'camera', None)
        if camera is None:
            raise BridgeError('camera_unavailable', 'AURA camera is not configured')
        try:
            frame = camera.snapshot(wait_s=0.0)
        except Exception as exc:
            raise BridgeError('camera_unavailable', str(exc)) from exc
        return {'frame_id': frame.frame_id, 'timestamp': frame.timestamp,
                'age_s': frame.age_s, 'source': frame.source,
                'width': frame.width, 'height': frame.height,
                'image_path': self._save_image(frame.image, 'camera') if save_image else None}

    def sample_camera_stream(self, count: int = 3, interval_s: float = 0.2,
                             save_images: bool = True):
        """Return a short, bounded sequence of fresh camera snapshots."""
        if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 8:
            raise BridgeError('invalid_argument', 'count must be between 1 and 8')
        if not isinstance(interval_s, (int, float)) or not 0.05 <= interval_s <= 1.0:
            raise BridgeError('invalid_argument', 'interval_s must be between 0.05 and 1.0')
        frames = []
        for index in range(count):
            if index:
                time.sleep(interval_s)
            frames.append(self.get_camera_frame(save_image=save_images))
        return {
            'frames': frames,
            'count': len(frames),
            'unique_frames': len({frame['frame_id'] for frame in frames}),
            'interval_s': interval_s,
        }

    def get_depth_map(self, save_image: bool = True):
        import numpy as np
        service = self.depth_service
        if service is None:
            raise BridgeError('depth_unavailable', 'AURA depth service is not active')
        frame = service.latest()
        if frame is None:
            raise BridgeError('depth_unavailable', 'No depth frame is available yet')
        if frame.age_s > 5.0:
            raise BridgeError('depth_stale', f'Newest depth frame is {frame.age_s:.1f}s old')
        depth = frame.depth
        finite = depth[np.isfinite(depth)]
        if finite.size == 0:
            raise BridgeError('depth_unavailable', 'Depth frame contains no finite values')
        h, w = depth.shape
        center = float(depth[h // 2, w // 2])
        return {'frame_id': frame.frame_id, 'timestamp': frame.timestamp,
                'age_s': frame.age_s, 'width': w, 'height': h,
                'unit': frame.unit, 'convention': frame.convention,
                'min': float(finite.min()), 'max': float(finite.max()),
                'center': center if np.isfinite(center) else None,
                'grid': compute_depth_grid(depth),
                'image_path': self._save_image(frame.viz, 'depth') if save_image else None,
                'note': 'Relative inverse depth: higher means nearer; values are not meters.'}

    def get_sensor_readings(self):
        status = self.agent.status()
        return {'timestamp': time.time(), 'imu': {'available': False},
                'ldr': {'available': False}, 'battery': {'available': False},
                'system': {'gpu': status.get('gpu'), 'vram': status.get('vram')},
                'connections': {'camera': status.get('camera'), 'player': status.get('player')},
                'note': 'AURA has no direct ESP32 telemetry bridge; IMU, LDR and battery are unavailable.'}

    def get_recent_interactions(self, limit: int = 10):
        if not 1 <= limit <= 100:
            raise BridgeError('invalid_argument', 'limit must be between 1 and 100')
        return {'interactions': [_dump(turn) for turn in self.agent.memory.turns[-limit:]]}

    def send_prompt(self, prompt: str, speak_response: bool = False, timeout_s: float = 120.0):
        if getattr(self.agent, '_codex_turn_active', False):
            raise BridgeError('recursive_turn', 'AURA is already waiting for Codex; use tools directly')
        if not prompt.strip():
            raise BridgeError('invalid_argument', 'prompt is empty')
        if not 1 <= timeout_s <= 300:
            raise BridgeError('invalid_argument', 'timeout_s must be between 1 and 300')
        self.agent.scheduler.start()
        job = self.agent.scheduler.submit({'transcript': prompt, 'speak': speak_response})
        self.agent.scheduler.wait(job, timeout=timeout_s)
        if not job.done.is_set():
            job.cancel.set()
            raise BridgeError('timeout', 'AURA prompt timed out; cancellation requested')
        if job.error:
            raise BridgeError('pipeline_failed', str(job.error))
        if job.dropped:
            raise BridgeError('pipeline_dropped', 'AURA dropped the queued prompt')
        record = job.result
        return {'request_id': record.request_id, 'reply': record.response,
                'visual_reasoning': record.evidence_text, 'error': record.error,
                'timestamp': record.started_at, 'record': _dump(record)}

    def set_system_state(self, action: str, value: str = ''):
        if action in {'pause_listening', 'resume_listening'}:
            duplex = getattr(self.agent, 'duplex', None)
            if duplex is None:
                raise BridgeError('duplex_unavailable', 'AURA duplex listener is not configured')
            if action == 'pause_listening':
                return {'duplex': self.agent.set_duplex(False)}
            return {'duplex': self.agent.set_duplex(True)}
        if action == 'set_duplex':
            if value not in {'on', 'off'}:
                raise BridgeError('invalid_argument', 'set_duplex value must be on or off')
            return {'duplex': self.agent.set_duplex(value == 'on')}
        if action == 'set_persona':
            if not value.strip():
                raise BridgeError('invalid_argument', 'persona prompt is empty')
            if len(value) > 8000:
                raise BridgeError('invalid_argument', 'persona prompt exceeds 8000 characters')
            with self._lock:
                self.agent.generator.system_prompt = value
            return {'persona': 'updated'}
        if action == 'stop_speech':
            self.agent.stop_speaking()
            return {'speech': 'stop requested'}
        if action == 'cancel_active':
            return {'cancel_requested': self.agent.scheduler.cancel_current(),
                    'pending_cancelled': self.agent.scheduler.cancel_pending()}
        raise BridgeError('invalid_argument', f'Unsupported state action: {action}')

    def memory_list(self, limit: int = 50, include_working: bool = True):
        if not 1 <= limit <= 200:
            raise BridgeError('invalid_argument', 'limit must be between 1 and 200')
        engine = self._engine()
        with self._lock:
            facts = [self._fact(engine.store, f) for f in engine.store.list_facts(limit=limit)]
            events = [_dump(e) for e in engine.store.recent_events(limit=limit)]
            working = [_dump(t) for t in self.agent.memory.turns[-limit:]] if include_working else []
            pinned = getattr(self.agent, '_pinned_context', '')
        return {'facts': facts, 'events': events, 'working_context': working, 'pinned_context': pinned}

    def memory_search(self, query: str, mode: str = 'keyword', limit: int = 20):
        if not query.strip():
            raise BridgeError('invalid_argument', 'query is empty')
        if mode not in {'keyword', 'semantic', 'recency'}:
            raise BridgeError('invalid_argument', 'mode must be keyword, semantic or recency')
        if not 1 <= limit <= 100:
            raise BridgeError('invalid_argument', 'limit must be between 1 and 100')
        engine = self._engine()
        with self._lock:
            if mode == 'semantic':
                result = engine.retrieve(query)
                return {'mode': mode, 'result': _dump(result),
                        'note': 'Semantic ranking depends on AURA memory configuration.'}
            facts = engine.store.list_facts(limit=limit) if mode == 'recency' else engine.store.search_facts(needle=query, limit=limit)
            events = (engine.store.recent_events(limit=limit) if mode == 'recency'
                      else engine.store.search_events_fts(query, limit=limit))
            return {'mode': mode, 'facts': [self._fact(engine.store, f) for f in facts],
                    'events': [_dump(e) for e in events],
                    'working_context': [_dump(t) for t in self.agent.memory.turns if query.casefold() in (t.user_transcript + ' ' + t.final_response + ' ' + (t.visual_observation or '')).casefold()][-limit:]}

    def memory_add(self, subject: str, predicate: str, value: str, metadata: dict | None = None,
                   tags: list[str] | None = None, kind: str = 'fact'):
        from src.memory.models import EntityType, MemoryFact
        if kind not in {'fact', 'episode', 'directive'}:
            raise BridgeError('invalid_argument', 'kind must be fact, episode or directive')
        if kind == 'episode':
            if not value.strip():
                raise BridgeError('invalid_argument', 'episode value is empty')
            meta = {**(metadata or {}), 'tags': tags or [], 'kind': kind, 'subject': subject}
            ack = self._engine().record_event('user_text', value, source_tool='aura_mcp', metadata=meta)
            if not ack.get('ok'):
                raise BridgeError('memory_unavailable', ack.get('error', 'Could not save episode'))
            return {'event': ack}
        if not subject.strip() or not predicate.strip() or not value.strip():
            raise BridgeError('invalid_argument', 'subject, predicate and value are required')
        engine = self._engine()
        with self._lock:
            entity = engine.resolver.get_or_create(subject.strip(), EntityType.CONCEPT)
            fact = MemoryFact(subject_entity_id=entity.entity_id, predicate=predicate.strip(),
                              object_value=value.strip(), source_transcript='Codex MCP',
                              extraction_method='aura_mcp')
            engine.store.insert_fact(fact)
            self._meta_table(engine.store)
            meta = dict(metadata or {})
            meta['tags'] = tags or meta.get('tags', [])
            meta['kind'] = kind
            engine.store.execute('INSERT INTO aura_mcp_metadata VALUES (?, ?)', (fact.fact_id, json.dumps(meta)))
            if kind == 'directive':
                self._refresh_directives()
            return {'fact': self._fact(engine.store, fact)}

    def memory_update(self, memory_id: str, value: str, metadata: dict | None = None, tags: list[str] | None = None):
        from src.memory.models import MemoryFact
        if not value.strip():
            raise BridgeError('invalid_argument', 'value is empty')
        engine = self._engine()
        with self._lock:
            old = engine.store.get_fact(memory_id)
            if old is None:
                event = engine.store.get_event(memory_id)
                if event is None:
                    raise BridgeError('not_found', f'Memory {memory_id} not found')
                meta = dict(metadata if metadata is not None else event.metadata)
                if tags is not None:
                    meta['tags'] = tags
                ack = engine.record_event('user_text', value, source_tool='aura_mcp', metadata=meta)
                if not ack.get('ok'):
                    raise BridgeError('memory_unavailable', ack.get('error', 'Could not update episode'))
                engine.store.delete_event(memory_id)
                return {'event': ack, 'supersedes': memory_id}
            new = MemoryFact(subject_entity_id=old.subject_entity_id, predicate=old.predicate,
                             object_value=value.strip(), source_transcript='Codex MCP update',
                             extraction_method='aura_mcp')
            compartments = getattr(engine, 'compartments', None)
            old_copy = compartments.get('knowledge', memory_id) if compartments else None
            engine.store.supersede_fact(memory_id, new)
            if old_copy:
                compartments.upsert(
                    'knowledge', record_id=new.fact_id, label=old_copy['label'],
                    kind=old_copy['kind'], subject=old_copy['subject'],
                    predicate=old_copy['predicate'], value=value.strip(),
                    metadata=old_copy['metadata'], image_path=old_copy['image_path'],
                )
                compartments.delete('knowledge', memory_id, asset_dir=engine.settings.asset_dir)
            meta = metadata if metadata is not None else self._metadata(engine.store, memory_id)
            meta = dict(meta)
            if tags is not None:
                meta['tags'] = tags
            self._meta_table(engine.store)
            engine.store.execute('INSERT OR REPLACE INTO aura_mcp_metadata VALUES (?, ?)', (new.fact_id, json.dumps(meta)))
            if meta.get('kind') == 'directive' or (old_copy and old_copy['kind'] == 'directive'):
                self._refresh_directives()
            return {'fact': self._fact(engine.store, new), 'supersedes': memory_id}

    def memory_delete(self, memory_id: str):
        engine = self._engine()
        with self._lock:
            if engine.store.get_fact(memory_id) is None:
                if not engine.store.delete_event(memory_id):
                    raise BridgeError('not_found', f'Memory {memory_id} not found')
                return {'deleted': memory_id}
            if hasattr(engine, 'delete_memory'):
                from src.memory.models import ForgetRequest
                result = engine.delete_memory(ForgetRequest(fact_id=memory_id))
                if not result.ok:
                    raise BridgeError('delete_failed', result.message or 'Could not delete fact')
            else:
                engine.store.delete_fact(memory_id)
            self._meta_table(engine.store)
            engine.store.execute('DELETE FROM aura_mcp_metadata WHERE fact_id=?', (memory_id,))
            self._refresh_directives()
        return {'deleted': memory_id}

    def memory_clear(self):
        self.agent.memory.clear()
        with self.agent._lock:
            self.agent._pinned_context = ''
        return {'cleared': 'short_term_context'}

    def memory_pin_context(self, text: str):
        if not text.strip():
            raise BridgeError('invalid_argument', 'text is empty')
        if len(text) > 4000:
            raise BridgeError('invalid_argument', 'text exceeds 4000 characters')
        with self.agent._lock:
            self.agent._pinned_context = text
        return {'pinned': text, 'scope': 'next_generated_reply'}
