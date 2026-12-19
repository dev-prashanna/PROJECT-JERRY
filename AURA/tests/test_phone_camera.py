"""Phone adapter contract; model and hardware independent."""
import queue
import time

import numpy as np
import pytest

from config.settings import CameraSettings
from src.perception.camera_manager import CameraManager
from src.utils.exceptions import CameraError


@pytest.fixture
def phone_manager(monkeypatch):
    import phone_camera
    from phone_camera.reader import PhoneFrame

    readers = []

    class Reader:
        def __init__(self, url, **kwargs):
            self.frames = queue.Queue()
            self.diagnostics = {"connected": True}
            self.closed = False
            self.url = url
            self.url_file = kwargs["url_file"]
            readers.append(self)

        def start(self):
            return self

        def read(self, **kwargs):
            try:
                return self.frames.get(timeout=0.02)
            except queue.Empty:
                raise TimeoutError("waiting")

        def close(self):
            self.closed = True

        def send(self, frame_id=7, age=0):
            self.frames.put(PhoneFrame(np.full((24, 32, 3), 120, np.uint8),
                frame_id, time.monotonic() - age, time.time() - age))

    monkeypatch.setattr(phone_camera, "PhoneCamera", Reader)
    manager = CameraManager(CameraSettings(source="phone", url_file="test-url.txt",
        max_frame_age_s=0.1))
    manager.start()
    try:
        yield manager, readers
    finally:
        manager.close()


def wait_for(predicate):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    assert predicate()


def test_phone_enters_shared_buffer_with_provenance(phone_manager):
    manager, readers = phone_manager
    readers[0].send()
    frame = manager.snapshot(wait_s=1)
    assert frame.source == "phone"
    assert frame.meta["phone_frame_id"] == 7
    assert frame.meta["timestamp_kind"] == "local_receive"
    assert frame.image.shape == (24, 32, 3)
    frame.image[:] = 0
    assert manager.buffer.get().image.max() == 120
    assert readers[0].url is None
    assert readers[0].url_file == "test-url.txt"


def test_receive_time_is_preserved_and_stale_frames_rejected(phone_manager):
    manager, readers = phone_manager
    readers[0].send(age=5)
    wait_for(lambda: manager._frames_seen == 1)
    assert manager.buffer.latest_fresh() is None
    with pytest.raises(CameraError):
        manager.snapshot(wait_s=0.03)


def test_disconnect_clears_buffer_and_recovery_works(phone_manager):
    manager, readers = phone_manager
    readers[0].send()
    manager.snapshot(wait_s=1)
    readers[0].diagnostics["connected"] = False
    wait_for(lambda: manager.buffer.empty)
    assert manager.status == "reconnecting"
    readers[0].diagnostics["connected"] = True
    readers[0].send(frame_id=10)
    assert manager.snapshot(wait_s=1).meta["phone_frame_id"] == 10


def test_close_and_restart_releases_reader(phone_manager):
    manager, readers = phone_manager
    manager.close()
    assert readers[0].closed
    assert manager.buffer.empty
    assert not manager._thread.is_alive()
    manager.start()
    readers[1].send()
    assert manager.snapshot(wait_s=1).source == "phone"


def test_phone_cli_selects_shared_camera(monkeypatch):
    from main import build_parser, apply_overrides

    monkeypatch.setenv("CAMERA_URL", "http://old-phone:8080/expired/")
    settings = apply_overrides(build_parser().parse_args([
        "--phone-camera", "--camera-url-file", "/tmp/phone-url.txt"]))
    assert settings.camera.source == "phone"
    assert settings.camera.url_file == "/tmp/phone-url.txt"
    assert settings.camera.url == ""
