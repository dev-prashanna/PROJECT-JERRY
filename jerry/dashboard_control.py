"""Qt buttons submit bounded executive missions; they never publish velocity."""
from uuid import uuid4
import time
from std_srvs.srv import Trigger
from jerry_interfaces.msg import TaskState
from jerry_interfaces.srv import SubmitTask


class DashboardMissionControl:
    def __init__(self,node):
        self.node=node
        self.state=None
        self.received=-float('inf')
        self.pending=False
        self.generation=0
        self.started=0.
        self.submit=node.create_client(SubmitTask,'/jerry/tasks/submit',callback_group=node.group)
        self.stop=node.create_client(Trigger,'/jerry/motion/stop',callback_group=node.group)
        self.cancel=node.create_client(Trigger,'/jerry/tasks/cancel',callback_group=node.group)
        node.create_subscription(TaskState,'/jerry/tasks/state',self.update,1)
        node.create_timer(.1,self.check_pending)

    def check_pending(self):
        with self.node.lock:
            if self.pending and time.monotonic()-self.started>5.:
                self.request(False,'Admission deadline exceeded; stopped for reconciliation')

    def update(self,state):
        with self.node.lock:
            self.state=state;self.received=time.monotonic()
            if state.status in ('SUCCEEDED','FAILED','CANCELLED','EXPIRED') and not self.pending:
                self.node.start_requested=False
                self.node.arming=False
                self.node.monitor_reason=state.status+': '+state.reason

    def request(self,enabled,reason):
        node=self.node
        if not enabled:
            self.generation+=1;self.pending=False
            node.active=False;node.start_requested=False;node.arming=False
            node.monitor_reason=reason
            # Dispatch revocation independently of admission/model futures.
            if self.stop.service_is_ready():self.stop.call_async(Trigger.Request())
            if self.cancel.service_is_ready():self.cancel.call_async(Trigger.Request())
            return
        if node.active or self.pending:return
        state=self.state
        if (state is None or time.monotonic()-self.received>.5
                or not self.submit.service_is_ready()):
            node.monitor_reason='Executive not ready; wait for connection and press Start exploring'
            return
        if not node.perception_ready():
            node.monitor_reason='Camera/metric depth not ready; wait for fresh sensors and press Start exploring'
            return
        request=SubmitTask.Request(session_id=state.session_id,expected_generation=state.generation,
            request_id='dashboard-'+uuid4().hex,kind='explore',description='Dashboard bounded exploration',
            maximum_active_s=120.,maximum_wall_s=300.,maximum_distance_m=10.)
        self.generation+=1;generation=self.generation
        self.pending=True;self.started=time.monotonic()
        node.start_requested=True;node.arming=False;node.auto_pending=False
        future=self.submit.call_async(request)
        def done(result):
            with node.lock:
                if generation!=self.generation:return
                self.pending=False;node.arming=False
                try:
                    response=result.result()
                    if not response.accepted:
                        node.start_requested=False
                        node.monitor_reason=response.reason
                except Exception as exc:
                    node.start_requested=False
                    node.monitor_reason='Admission uncertain; Stop before retry: '+str(exc)
        future.add_done_callback(done)
