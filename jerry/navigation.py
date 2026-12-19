"""ROS mission adapter around the camera-only depth controller."""
import time
from rclpy.action import ActionServer, GoalResponse, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from jerry_interfaces.action import Mission
from jerry_interfaces.msg import MotionCommand, NavigationState, TaskState
from jerry_interfaces.srv import Authority
from builtin_interfaces.msg import Time
from .authority import Binding
from .ros_utils import authority_request, wall_timer
from realtime_depth_app.robot_live import RobotNode


class ProposalPublisher:
    def __init__(self,node):
        self.node = node
        self.pub = node.create_publisher(MotionCommand,'/jerry/motion/proposal',1)
        self.sequence = 0

    def publish(self,twist):
        node = self.node
        if not node.binding or time.monotonic() >= node.token_end:
            return
        self.sequence += 1
        v,w = twist.linear.x,twist.angular.z
        # Apply kinematic constraints after smoothing; supervisor independently checks again.
        if node.decision.state in ('ALIGN','RESCAN','LOOK_AROUND','TURN','SCAN','RELOCALIZE','REORIENT'):
            v = 0.
        if node.decision.state == 'TRACKING_BRIDGE':
            v=w=0.
        v = max(-.035,min(.08,v))
        w = max(-.4,min(.4,w))
        mode = 'HOLD' if v==w==0 else ('REVERSE' if v<0 else ('PIVOT' if v==0 else 'TRACK'))
        self.pub.publish(MotionCommand(**node.binding.__dict__,sequence=self.sequence,token=node.token,
            linear_m_s=v,angular_rad_s=w,mode=mode))


class Navigation(RobotNode):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,auto=False,mode='explore',**kwargs)
        self.destroy_publisher(self.command_pub)
        self.command_pub = ProposalPublisher(self)
        self.group = ReentrantCallbackGroup()
        self.authority = self.create_client(Authority,'/jerry/motion/authority',callback_group=self.group)
        self.binding = None
        self.session = ''
        self.epoch_id = 0
        self.token = ''
        self.token_end = 0.
        self.token_future = None
        self.current_goal = None
        self.goal_ids = set()
        self.create_subscription(TaskState,'/jerry/motion/state',self.motion_state,1)
        self.nav_pub = self.create_publisher(NavigationState,'/jerry/navigation/state',1)
        self.action = ActionServer(self,Mission,'/jerry/navigation/mission',execute_callback=self.execute,
            goal_callback=self.accept_goal,cancel_callback=lambda _:CancelResponse.ACCEPT,callback_group=self.group)
        wall_timer(self,.05,self.authorize)
        wall_timer(self,.1,self.publish_state)

    def motion_state(self,msg):
        with self.lock:
            if self.session and (msg.session_id != self.session or msg.epoch_id != self.epoch_id):
                self.active = False
                self.binding = None
                self.policy.reset()
            self.session,self.epoch_id = msg.session_id,msg.epoch_id
            if self.binding and (msg.task_id != self.binding.task_id or msg.generation != self.binding.generation or msg.status!='ARMED'):
                self.active = False
                self.binding = None

    def arm(self,enabled,why='Use the integrated task executive'):
        dashboard=getattr(self,'dashboard_control',None)
        if dashboard is not None:
            with self.lock:dashboard.request(enabled,why)
            return
        # Legacy service cannot acquire an integrated mission lease.
        if not enabled:
            self.active = False
            self.start_requested = False
            self.monitor_reason = why
        return

    def accept_goal(self,goal):
        if (self.current_goal or goal.task_id in self.goal_ids or goal.kind!='explore'
                or goal.session_id != self.session or goal.epoch_id != self.epoch_id):
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def execute(self,handle):
        goal = handle.request
        with self.lock:
            self.current_goal = handle
            self.goal_ids.add(goal.task_id)
            if len(self.goal_ids)>1024:
                handle.abort()
                self.current_goal = None
                return Mission.Result(status='FAILED',reason='Task deduplication capacity reached; restart disarmed')
            self.binding = Binding(goal.session_id,goal.epoch_id,'navigation',goal.task_id,goal.generation,goal.map_revision)
            self.active = True
            self.policy.reset()
        blocked_since = None
        started = time.monotonic()
        result = Mission.Result(status='FAILED',reason='Navigation interrupted')
        try:
            while time.monotonic()-started < min(goal.maximum_wall_s,300.):
                if handle.is_cancel_requested:
                    handle.canceled()
                    return Mission.Result(status='CANCELLED',reason='Motion task cancelled')
                with self.lock:
                    if not self.binding or not self.active:
                        handle.abort()
                        return result
                    # No pose, map frontier or coverage completion is inferred.
                    # Persistent inability to move ends the task without automatic retry.
                    if self.decision.state=='STOP':
                        if blocked_since is None:blocked_since=time.monotonic()
                        if time.monotonic()-blocked_since>15.:
                            handle.abort()
                            return Mission.Result(status='FAILED',reason='Local avoidance blocked for 15 seconds; inspect surroundings')
                    else:blocked_since=None
                    handle.publish_feedback(Mission.Feedback(phase=self.decision.state,reason=self.decision.reason))
                time.sleep(.2)
            handle.abort()
            return Mission.Result(status='EXPIRED',reason='Navigation wall budget reached')
        finally:
            with self.lock:
                self.active = False
                self.binding = None
                self.current_goal = None
                self.motion.reset()

    def authorize(self):
        with self.lock:
            if not self.binding or not self.authority.service_is_ready():
                return
            if self.token_future is None or self.token_future.done():
                started = time.monotonic()
                binding = self.binding
                future = self.authority.call_async(authority_request('TOKEN',binding))
                self.token_future = future
                def done(f):
                    with self.lock:
                        response = f.result()
                        if self.binding == binding and response.accepted:
                            self.token,self.token_end = response.token,started+response.valid_for_s
                future.add_done_callback(done)

    def publish_state(self):
        with self.lock:
            # The shared message retains legacy map fields at zero for wire
            # compatibility. sensor_stamp denotes the camera, not a pose estimate.
            sensor=self.frame.stamp if self.frame else Time()
            depth=self.prediction.packet.stamp if self.prediction else Time()
            ready=self.perception_ready()
            self.nav_pub.publish(NavigationState(session_id=self.session,epoch_id=self.epoch_id,
                map_revision=0,occupancy_revision=0,sensor_stamp=sensor,depth_stamp=depth,
                ready=ready,plan_ready=ready,capacity_reached=False,
                phase=self.decision.state,reason=self.decision.reason))
