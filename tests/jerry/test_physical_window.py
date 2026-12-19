"""Physical controls are wired without contacting hardware."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from types import SimpleNamespace
from PySide6 import QtWidgets

from jerry.physical import PhysicalNode
from realtime_depth_app.src.camera import LatestSlot
from realtime_depth_app.robot_window import RobotWindow


def test_physical_window_has_manual_and_automatic_controls_without_sensors(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    args = SimpleNamespace(output=tmp_path, duration=0, pwm=200)
    node = PhysicalNode(LatestSlot(), LatestSlot(), None, args, None)
    node.session_ready = True
    window = RobotWindow(node, SimpleNamespace(status='Loading'), args, lambda: None)
    window.timer.stop()
    try:
        window.refresh()
        assert len(window.manual_buttons) == 4
        tabs = window.status_table.parentWidget().parentWidget()
        assert isinstance(tabs, QtWidgets.QTabWidget)
        assert 'Sensors' not in [tabs.tabText(i) for i in range(tabs.count())]
        window.manual_buttons[0].click()
        assert node.manual_request[0] == 'left'
        window.stop.click()
        assert node.manual_request is None
        node.stopping = False
        window.refresh()
        window.start.click()
        window.refresh()
        assert node.active
        assert all(not b.isEnabled() for b in window.manual_buttons)
        window.stop.click()
        assert not node.active
    finally:
        window.close()
        window.exports.shutdown(wait=True)
