import threading
from types import SimpleNamespace

import pytest

from tests.conftest import make_agent
from src.memory.resource_scheduler import MemoryJobScheduler
from src.memory.exceptions import MemoryOperationCancelled
from src.memory.store import MemoryStore
from src.orchestrator.tool_registry import ToolRegistry, Tool, EmptyArgs
from src.orchestrator.schemas import ToolResult
from src.utils.cancellation import Operation, OperationCancelled, operation_scope


def test_cancellation_during_routing_prevents_generation_speech_and_memory():
    agent=make_agent()
    entered=threading.Event();release=threading.Event()
    original=agent._route
    def route(*args):
        entered.set();release.wait(3.)
        return original(*args)
    agent._route=route
    agent.start(warm_models=False)
    try:
        job=agent.submit_text('hello')
        assert entered.wait(2.)
        assert agent.scheduler.cancel_current()
        release.set()
        assert job.done.wait(3.)
        assert not job.error and job.result.metadata['cancelled']
        assert not job.result.response and not agent.player.played
        assert agent.last_record is None
    finally:
        release.set();agent.shutdown()


def test_cancellation_during_synthesis_prevents_queuing_audio():
    agent=make_agent()
    entered=threading.Event();release=threading.Event()
    original=agent.tts.synthesize
    def synthesize(*args):
        entered.set();release.wait(3.)
        return original(*args)
    agent.tts.synthesize=synthesize
    agent.start(warm_models=False)
    try:
        job=agent.submit_text('hello')
        assert entered.wait(2.)
        agent.scheduler.cancel_current();release.set()
        assert job.done.wait(3.) and not agent.player.played
        assert job.result.metadata['cancelled']
    finally:release.set();agent.shutdown()


def test_timeout_revokes_late_database_commits(tmp_path):
    store=MemoryStore(tmp_path/'memory.sqlite3')
    store.execute('CREATE TABLE audit_probe(value TEXT)')
    release=threading.Event();finished=threading.Event()
    registry=ToolRegistry()
    def delayed_write():
        try:
            release.wait(3.)
            store.execute('INSERT INTO audit_probe VALUES (?)',('late',))
            return ToolResult(tool='write')
        finally:finished.set()
    registry.register(Tool('write','probe',EmptyArgs,delayed_write,timeout_s=.03))
    try:
        result=registry.execute('write')
        assert not result.ok and result.payload['guarded_commits_revoked']
        release.set();assert finished.wait(2.)
        assert store.execute_fetchall('SELECT * FROM audit_probe')==[]
    finally:release.set();store.close()


def test_transaction_rolls_back_when_cancelled_before_commit(tmp_path):
    store=MemoryStore(tmp_path/'rollback.sqlite3')
    store.execute('CREATE TABLE audit_probe(value TEXT)')
    operation=Operation()
    try:
        with pytest.raises(OperationCancelled),operation_scope(operation):
            with store.transaction() as connection:
                connection.execute("INSERT INTO audit_probe VALUES ('pending')")
                operation.cancel()
        assert store.execute_fetchall('SELECT * FROM audit_probe')==[]
    finally:store.close()


def test_stuck_tool_workers_are_bounded():
    release=threading.Event();registry=ToolRegistry()
    registry.register(Tool('blocked','probe',EmptyArgs,lambda:release.wait(3.),timeout_s=.01))
    try:
        for _ in range(4):assert not registry.execute('blocked').ok
        result=registry.execute('blocked')
        assert not result.ok and 'capacity' in result.error
    finally:release.set()


def test_stopping_pending_memory_jobs_resolves_every_waiter():
    scheduler=MemoryJobScheduler(lambda _:None)
    jobs=[scheduler.submit('pending') for _ in range(3)]
    scheduler.stop(.1)
    assert scheduler.status()['pending']==0
    for job in jobs:
        assert job.done.is_set()
        with pytest.raises(MemoryOperationCancelled):scheduler.wait(job,.01)


def test_optional_camera_dependency_failure_is_reported_as_camera_error(monkeypatch):
    import builtins
    from config.settings import CameraSettings
    from src.perception.camera_manager import CameraManager
    from src.utils.exceptions import CameraError
    original=builtins.__import__
    def importing(name,*args,**kwargs):
        if name=='cv2':raise ImportError('optional backend absent')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',importing)
    with pytest.raises(CameraError,match='requirements-desktop'):
        CameraManager(CameraSettings(source='camera')).start()
