"""Exercise the dashboard's asynchronous phone controls with an explicit fake."""
import time
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication

from src.gui.phone_panel import PhonePanel


@pytest.fixture
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance


def wait_ui(app, predicate):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate(): return
        time.sleep(.005)
    assert predicate()


class Client:
    def __init__(self):
        self.state = {'api_version': 1, 'torch_available': True, 'torch_on': False,
            'location_permission': True, 'location_enabled': False,
            'audio_state': 'idle', 'media_volume': 5}
        self.calls = []

    def status(self):
        return dict(self.state)

    def set_torch(self, on):
        self.calls.append(('torch', on))
        self.state['torch_on'] = on
        return self.status()

    def set_location(self, on):
        self.calls.append(('location', on))
        self.state['location_enabled'] = on
        return self.status()


def test_dashboard_controls_apply_confirmed_phone_state(app):
    client = Client()
    player = SimpleNamespace(output_target='phone')
    player.set_output_target = lambda value: setattr(player, 'output_target', value)
    panel = PhonePanel(SimpleNamespace(phone_client=client, player=player))
    try:
        wait_ui(app, lambda: panel._worker is None and bool(panel._state))
        assert panel.torch.isEnabled()
        panel.torch.click()
        wait_ui(app, lambda: panel._worker is None and panel._state.get('torch_on'))
        assert panel.torch.text() == 'Flashlight off'
        panel.gps.click()
        wait_ui(app, lambda: panel._worker is None and panel._state.get('location_enabled'))
        assert 'waiting' in panel.location.text()
        panel.speaker.setCurrentIndex(1)
        wait_ui(app, lambda: panel._worker is None and player.output_target == 'computer')
        assert client.calls == [('torch', True), ('location', True)]
    finally:
        panel.shutdown()
        panel.close()
        panel.deleteLater()
        app.processEvents()


def test_disconnected_phone_disables_controls_and_clears_location(app):
    def unavailable():
        raise RuntimeError('Install Jerry Phone Camera 1.3')
    panel = PhonePanel(SimpleNamespace(phone_client=SimpleNamespace(status=unavailable), player=None))
    try:
        wait_ui(app, lambda: panel._worker is None and 'Install' in panel.status.text())
        assert not panel.torch.isEnabled()
        assert not panel.gps.isEnabled()
        assert 'no current' in panel.location.text()
    finally:
        panel.shutdown()
        panel.close()
        panel.deleteLater()
        app.processEvents()


class FaceClient(Client):
    def __init__(self):
        super().__init__()
        self.state.update(face_api_version=1, camera_facing='front',face={'emotion':'happy','mode':'idle'})
    def set_expression(self, emotion, **kwargs):
        self.calls.append(('face',emotion,kwargs))
        self.state['face']={'emotion':emotion,'mode':'idle'}
        return self.status()
    def gesture(self,name):
        self.calls.append(('gesture',name));return self.status()
    def reset_face(self):
        self.calls.append(('reset',));self.state['face']={'emotion':'neutral','mode':'idle'};return self.status()


def test_face_panel_controls_and_main_llm_test_action(app):
    client=FaceClient()
    player=SimpleNamespace(output_target='phone',set_output_target=lambda value:None)
    agent=SimpleNamespace(phone_client=client,player=player,phone_face_emotions=True)
    panel=PhonePanel(agent)
    requests=[]
    panel.test_reply_requested.connect(requests.append)
    try:
        wait_ui(app,lambda:panel._worker is None and bool(panel._state))
        assert panel.test_reply.isEnabled() and panel.apply_face.isEnabled()
        assert 'front camera' in panel.status.text()
        assert 'happy' in panel.face_status.text()
        panel.emotion.setCurrentIndex(panel.emotion.findData('shy'));panel.intensity.setValue(.8);panel.blush.setValue(.6)
        panel.apply_face.click()
        wait_ui(app,lambda:panel._worker is None and panel._state['face']['emotion']=='shy')
        assert client.calls[-1]==('face','shy',{'intensity':.8,'blush':.6})
        panel.wink.click();wait_ui(app,lambda:panel._worker is None)
        assert client.calls[-1]==('gesture','wink_left')
        panel.reset_face.click();wait_ui(app,lambda:panel._worker is None)
        assert client.calls[-1]==('reset',)
        panel.test_reply.click();assert len(requests)==1 and 'greeting' in requests[0]
        panel.llm_emotions.setChecked(False);assert agent.phone_face_emotions is False
        panel.show_delivery({'phone_face_delivery':{'source':'main_llm','expression':{'emotion':'shy'},'timing_source':'kokoro_durations'}})
        assert 'main LLM' in panel.delivery_status.text()
    finally:
        panel.shutdown();panel.close();panel.deleteLater();app.processEvents()


def test_old_phone_keeps_legacy_controls_but_disables_face_actions(app):
    panel=PhonePanel(SimpleNamespace(phone_client=Client(),player=SimpleNamespace(output_target='phone')))
    try:
        wait_ui(app,lambda:panel._worker is None and bool(panel._state))
        assert panel.torch.isEnabled()
        assert not panel.apply_face.isEnabled() and not panel.test_reply.isEnabled()
        assert '1.4' in panel.face_status.text()
    finally:
        panel.shutdown();panel.close();panel.deleteLater();app.processEvents()
