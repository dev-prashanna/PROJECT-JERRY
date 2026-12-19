"""Atomic, versioned SLAM checkpoints without Python object deserialization."""
import json
import os
import tempfile
import hashlib
from pathlib import Path

import numpy as np


def default_memory_path(integrated=False):
    """Keep the historical default robot while isolating other domains/worlds."""
    domain=os.environ.get('ROS_DOMAIN_ID','87' if integrated else '86')
    stem='integrated-slam-memory' if integrated else 'slam-memory'
    if domain!=('87' if integrated else '86'):stem+='-domain-'+str(int(domain))
    world=os.environ.get('JERRY_WORLD_NAME','vbmd_lab')
    if world!='vbmd_lab':stem+='-world-'+hashlib.sha256(world.encode()).hexdigest()[:12]
    return Path(__file__).resolve().parents[2]/'simulation/artifacts/jerry'/(stem+'.npz')


def write_memory(path,state):
    arrays={}
    def encode(value):
        if isinstance(value,np.ndarray):
            key=f'a{len(arrays)}';arrays[key]=value
            return {'array':key}
        if isinstance(value,np.generic):return value.item()
        if isinstance(value,dict):return {'dict':[[encode(k),encode(v)] for k,v in value.items()]}
        if isinstance(value,tuple):return {'tuple':[encode(v) for v in value]}
        if isinstance(value,list):return [encode(v) for v in value]
        return value
    metadata=json.dumps({'version':1,'state':encode(state)}).encode()
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # Each writer owns its own complete archive before atomic publication.
    # Readers see one complete checkpoint even if two domains save together.
    fd, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    temporary=Path(name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez_compressed(stream,metadata=np.frombuffer(metadata,dtype=np.uint8),**arrays)
            stream.flush();os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_memory(path):
    with np.load(path,allow_pickle=False) as archive:
        metadata=json.loads(archive['metadata'].tobytes())
        if metadata['version']!=1:raise ValueError('Unsupported SLAM memory version')
        def decode(value):
            if isinstance(value,list):return [decode(v) for v in value]
            if isinstance(value,dict):
                if 'array' in value:return archive[value['array']].copy()
                if 'dict' in value:return {decode(k):decode(v) for k,v in value['dict']}
                if 'tuple' in value:return tuple(decode(v) for v in value['tuple'])
            return value
        return decode(metadata['state'])
