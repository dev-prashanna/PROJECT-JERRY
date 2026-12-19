from concurrent.futures import Future
import threading
from types import SimpleNamespace as NS

from jerry.dashboard_control import DashboardMissionControl
from jerry_interfaces.msg import TaskState


class Client:
    def __init__(self):self.calls=[];self.futures=[]
    def service_is_ready(self):return True
    def call_async(self,request):
        self.calls.append(request);future=Future();self.futures.append(future)
        return future


def fixture():
    clients={}
    def create_client(kind,name,**kwargs):
        clients[name]=Client();return clients[name]
    node=NS(group=None,lock=threading.RLock(),active=False,start_requested=False,arming=False,
        monitor_reason='',auto_pending=False,perception_ready=lambda:True,create_client=create_client,
        create_subscription=lambda *args:None,create_timer=lambda *args:None)
    controls=DashboardMissionControl(node)
    controls.update(TaskState(session_id='session',generation=4,status='IDLE'))
    return node,controls,clients


def test_dashboard_start_submits_bounded_executive_mission():
    node,controls,clients=fixture()
    controls.request(True,'start')
    request=clients['/jerry/tasks/submit'].calls[0]
    assert request.session_id=='session' and request.expected_generation==4
    assert request.kind=='explore'
    assert (request.maximum_active_s,request.maximum_wall_s,request.maximum_distance_m)==(120.,300.,10.)
    assert node.start_requested and not node.active  # admission is not motion


def test_dashboard_stop_revokes_authority_and_invalidates_late_admission():
    node,controls,clients=fixture()
    controls.request(True,'start')
    controls.request(False,'operator stop')
    assert len(clients['/jerry/motion/stop'].calls)==1
    assert len(clients['/jerry/tasks/cancel'].calls)==1
    clients['/jerry/tasks/submit'].futures[0].set_result(NS(accepted=True))
    assert not node.active and not node.start_requested and not controls.pending


def test_uncertain_dashboard_admission_is_stopped_after_deadline():
    node,controls,clients=fixture()
    controls.request(True,'start');controls.started-=6.
    controls.check_pending()
    assert not controls.pending and clients['/jerry/motion/stop'].calls
