#!/usr/bin/env python3
"""Gazebo command watchdog and protected actuator."""
import math,time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32
from rclpy.parameter import Parameter
from rclpy.clock import Clock as RosClock,ClockType
class GazeboAdapter(Node):
 def __init__(self):
  super().__init__('vbmd_gazebo_adapter')
  self.declare_parameter('protected_motion',False);self.protected_motion=self.get_parameter('protected_motion').value;self.protected=None
  self.declare_parameter('autonomy',False)
  self.command=Twist();self.last_command=-1e9;self.last_command_wall=-1e9
  self.imu_output=self.create_publisher(Imu,'/imu/data_raw',qos_profile_sensor_data)
  self.create_subscription(Imu,'/sim/imu_raw',self.imu_raw,qos_profile_sensor_data)
  self.output=self.create_publisher(Twist,'/sim/cmd_vel_safe',10)
  if self.protected_motion:
   from jerry.adapter import ProtectedActuator
   self.protected=ProtectedActuator(self)
  else:
   self.create_subscription(Twist,'/cmd_vel',self.receive,10)
   self.create_subscription(Int32,'/sim/keyboard',self.keyboard,10)
  self.create_timer(.02,self.drive,clock=RosClock(clock_type=ClockType.STEADY_TIME))
  self.get_logger().info('Gazebo adapter ready: RGB camera and protected motion; no ultrasonic or lidar topics.')
 def imu_raw(self,msg):
  # The real MPU-6050 has no absolute orientation output; do not leak simulator attitude.
  msg.orientation.x=msg.orientation.y=msg.orientation.z=0.;msg.orientation.w=1.;msg.orientation_covariance=[-1.,0.,0.,0.,0.,0.,0.,0.,0.]
  self.imu_output.publish(msg)
 def seconds(self):return self.get_clock().now().nanoseconds*1e-9
 def receive(self,msg):
  if not all(math.isfinite(v) for v in [msg.linear.x,msg.angular.z]):msg=Twist()
  msg.linear.x=max(-.22,min(.22,msg.linear.x));msg.angular.z=max(-2.,min(2.,msg.angular.z))
  self.command=msg;self.last_command=self.seconds();self.last_command_wall=time.monotonic()
 def keyboard(self,msg):
  keys={87:(.10,0.),83:(-.08,0.),65:(0.,.8),68:(0.,-.8),88:(0.,0.),32:(0.,0.),16777235:(.10,0.),16777237:(-.08,0.),16777234:(0.,.8),16777236:(0.,-.8)}
  if msg.data not in keys:return
  self.set_parameters([Parameter('autonomy',value=False)])
  v,w=keys[msg.data];m=Twist();m.linear.x=v;m.angular.z=w;self.receive(m)
 def reactive(self):
  return 0.,0.
 def drive(self):
  if getattr(self,'protected',None) is not None:
   self.output.publish(self.protected.output());return
  if self.get_parameter('autonomy').value:
   v,w=self.reactive();m=Twist();m.linear.x=v;m.angular.z=w
  else:m=self.command if 0<=self.seconds()-self.last_command<.5 and time.monotonic()-self.last_command_wall<.5 else Twist()
  self.output.publish(m)
def main():
 rclpy.init();node=GazeboAdapter()
 try:rclpy.spin(node)
 except KeyboardInterrupt:pass
 finally:
  if rclpy.ok():node.output.publish(Twist())
  node.destroy_node();rclpy.try_shutdown()
if __name__=='__main__':main()
