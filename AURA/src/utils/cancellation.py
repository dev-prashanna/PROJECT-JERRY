"""Cooperative request deadlines shared by pipeline stages and guarded commits."""
from contextlib import contextmanager
from contextvars import ContextVar
import threading
import time


class OperationCancelled(Exception):
    pass


class Operation:
    def __init__(self, event=None, deadline=None, parent=None):
        self.event = event or threading.Event()
        self.deadline = deadline
        self.parent = parent
        self.lock = threading.RLock()

    def check(self):
        if self.parent is not None:self.parent.check()
        if self.event.is_set() or (self.deadline is not None and time.monotonic() >= self.deadline):
            raise OperationCancelled('Request cancelled or deadline exceeded')

    def cancel(self):
        # Once cancellation returns, no new guarded commit can begin.
        with self.lock:self.event.set()


CURRENT_OPERATION = ContextVar('aura_operation', default=None)


def checkpoint():
    operation = CURRENT_OPERATION.get()
    if operation is not None:operation.check()


@contextmanager
def operation_scope(operation):
    token = CURRENT_OPERATION.set(operation)
    try:yield operation
    finally:CURRENT_OPERATION.reset(token)


@contextmanager
def commit_guard(operation=None):
    operation = operation or CURRENT_OPERATION.get()
    if operation is None:
        yield
        return
    # Parent authority is checked under its lock too; child work cannot commit
    # after its caller's cancellation was acknowledged.
    with commit_guard(operation.parent) if operation.parent is not None else _unguarded():
        with operation.lock:
            operation.check()
            yield


@contextmanager
def _unguarded():
    yield
