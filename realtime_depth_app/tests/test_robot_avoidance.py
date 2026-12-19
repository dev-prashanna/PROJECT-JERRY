"""Robot policy invariants: depth convention, conservative gates and turn selection."""
import math
import numpy as np
from realtime_depth_app.src.robot_avoidance import analyze_depth,analyze_metric_depth,AvoidancePolicy,RangeReading,SIDES,preferred_sector,uninformative_forward_image

def ranges(**changes):
 out={s:RangeReading(1.,.05,.05) for s in SIDES}
 for side,value in changes.items():out[side]=RangeReading(value,.05,.05)
 return out

def scene(center=.25,left=.15,right=.2):
 d=np.zeros((100,100),np.float32);d[80:]=1.
 d[20:70,6:34]=left;d[20:70,34:66]=center;d[20:70,66:94]=right
 return d

def decide(policy,view,rs=None,**kw):
 args=dict(now=5.,depth_age=.05,camera_age=.05,clock_age=.05);args.update(kw)
 return policy.decide(view,ranges() if rs is None else rs,**args)

def test_relative_affine_scale_does_not_change_proximity():
 d=scene(.9);a=analyze_depth(d);b=analyze_depth(d*7+23)
 assert np.allclose(a.proximity,b.proximity,atol=1e-5)
 assert np.allclose(a.fractions,b.fractions)

def test_clear_band_advances_at_bounded_speed():
 d=decide(AvoidancePolicy(),analyze_depth(scene()))
 assert 0<d.linear<=.08 and abs(d.angular)<=.35

def test_near_center_depth_turns_toward_clearer_left_sector():
 d=decide(AvoidancePolicy(),analyze_depth(scene(.95,.1,.6)))
 assert d.linear==0 and d.angular>0 and d.state=='TURN'

def test_depth_drives_forward_and_turns_without_front_ultrasound():
 d=decide(AvoidancePolicy(),analyze_depth(scene()),ranges())
 assert 0<d.linear<=.03
 d=decide(AvoidancePolicy(),analyze_depth(scene(.95,.1,.7)),ranges())
 assert d.state=='TURN' and d.linear==0 and d.angular>0

def test_stale_sources_and_invalid_depth_always_stop():
 for kw in [dict(depth_age=1.),dict(camera_age=1.),dict(clock_age=2.)]:
  d=decide(AvoidancePolicy(),analyze_depth(scene()),**kw);assert d.linear==d.angular==0
 for depth in [np.full((100,100),np.nan),np.zeros((100,100))]:
  d=decide(AvoidancePolicy(),analyze_depth(depth));assert d.linear==d.angular==0
 assert decide(AvoidancePolicy(),analyze_depth(scene()),{}).linear>0

def test_three_depth_zones_choose_clearer_side():
 assert preferred_sector(analyze_depth(scene(.45,.1,.8)))==0
 assert preferred_sector(analyze_depth(scene(.45,.8,.1)))==2
 assert preferred_sector(analyze_depth(scene(.1,.5,.5)))==1

def test_pivot_direction_is_latched():
 policy=AvoidancePolicy();a=decide(policy,analyze_depth(scene(.95,.1,.7)))
 b=decide(policy,analyze_depth(scene(.95,.8,.1)),now=5.1)
 assert a.angular==b.angular>0
 c=decide(policy,analyze_depth(scene(.95)),now=5.2)
 assert c.state=='TURN' and c.angular>0


def test_no_sensor_reading_is_required():
 view=analyze_depth(scene())
 assert decide(AvoidancePolicy(),view).linear>0
 assert decide(AvoidancePolicy(),view,{}).linear>0

def test_turn_timeout_stays_stopped_until_explicit_reset():
 policy=AvoidancePolicy();view=analyze_depth(scene(.95,.1,.7))
 assert decide(policy,view).state=='TURN'
 assert decide(policy,view,now=14.).state=='STOP'
 assert decide(policy,view,now=15.).state=='STOP'
 policy.reset()
 assert decide(policy,view,now=16.).state=='TURN'

def test_depth_only_pivot_does_not_reverse():
 policy=AvoidancePolicy()
 d=decide(policy,analyze_depth(scene(.95)),ranges(rear=.12))
 assert d.state=='TURN' and d.linear==0

def test_all_visible_sectors_blocked_scan_then_advance_on_stable_opening():
 policy=AvoidancePolicy();blocked=analyze_depth(scene(.95,.95,.95));clear=analyze_depth(scene())
 d=decide(policy,blocked)
 assert d.state=='SCAN' and d.linear==0 and d.angular>0
 assert decide(policy,blocked,now=6.).state=='SCAN'
 assert decide(policy,clear,now=7.).state=='SCAN'
 d=decide(policy,clear,now=7.8)
 assert d.state=='ADVANCE' and d.linear>0


def test_scan_exhaustion_stays_stopped_until_new_mission():
 policy=AvoidancePolicy();blocked=analyze_depth(scene(.95,.95,.95))
 assert decide(policy,blocked).state=='SCAN'
 d=decide(policy,blocked,now=29.)
 assert d.state=='STOP' and d.linear==d.angular==0
 assert 'No clear forward view' in d.reason
 assert decide(policy,analyze_depth(scene()),now=30.).state=='STOP'
 policy.reset()
 assert decide(policy,analyze_depth(scene()),now=31.).state=='ADVANCE'


def test_scan_stops_on_stale_depth_and_resumes_only_with_fresh_depth():
 policy=AvoidancePolicy();blocked=analyze_depth(scene(.95,.95,.95))
 assert decide(policy,blocked).state=='SCAN'
 stale=decide(policy,blocked,now=6.,depth_age=.6)
 assert stale.state=='STOP' and stale.linear==stale.angular==0
 assert decide(policy,blocked,now=6.1).state=='SCAN'


def test_turn_switches_to_scan_when_all_sectors_become_blocked():
 policy=AvoidancePolicy()
 assert decide(policy,analyze_depth(scene(.95,.1,.7))).state=='TURN'
 d=decide(policy,analyze_depth(scene(.95,.95,.95)),now=6.)
 assert d.state=='SCAN' and d.linear==0


def test_featureless_wall_scans_even_when_relative_depth_looks_clear():
 policy=AvoidancePolicy();clear=analyze_depth(scene())
 wall=np.full((100,100,3),96,np.uint8)
 textured=wall.copy();textured[15:75,10:90:2]=130
 assert uninformative_forward_image(wall)
 assert not uninformative_forward_image(textured)
 d=decide(policy,clear,visual_blocked=True)
 assert d.state=='SCAN' and d.linear==0
 assert decide(policy,clear,now=6.,visual_blocked=True).state=='SCAN'
 assert decide(policy,clear,now=7.,visual_blocked=False).state=='SCAN'
 assert decide(policy,clear,now=7.8,visual_blocked=False).state=='ADVANCE'


def test_metric_depth_detects_center_obstacle_missed_by_relative_depth():
 depth=np.full((240,320),3.,np.float32)
 depth[72:130,109:211]=.38
 depth[150:]=.10  # Near floor is outside the obstacle band.
 metric=analyze_metric_depth(depth)
 assert metric.usable and metric.clearance_m[1]<.5
 policy=AvoidancePolicy(require_metric=True)
 d=decide(policy,analyze_depth(scene()),metric=metric)
 assert d.state=='TURN' and d.linear==0


def test_metric_depth_scans_only_until_forward_clearance_is_stable():
 policy=AvoidancePolicy(require_metric=True);relative=analyze_depth(scene())
 near=analyze_metric_depth(np.full((240,320),.4,np.float32))
 far=analyze_metric_depth(np.full((240,320),2.,np.float32))
 assert decide(policy,relative,metric=near).state=='SCAN'
 assert decide(policy,relative,now=6.,metric=near).state=='SCAN'
 assert decide(policy,relative,now=7.,metric=far).state=='SCAN'
 assert decide(policy,relative,now=7.8,metric=far).state=='ADVANCE'


def test_metric_depth_missing_or_stale_stops_movement():
 policy=AvoidancePolicy(require_metric=True);relative=analyze_depth(scene())
 assert decide(policy,relative).state=='STOP'
 far=analyze_metric_depth(np.full((240,320),2.,np.float32))
 assert decide(policy,relative,metric=far,metric_age=.6).state=='STOP'
 assert decide(policy,relative,metric=far,metric_age=.05).state=='ADVANCE'


def test_turn_releases_from_clear_depth_without_a_front_metric_reading():
 policy=AvoidancePolicy()
 assert decide(policy,analyze_depth(scene(.95,.1,.7))).state=='TURN'
 d=decide(policy,analyze_depth(scene()),now=6.)
 assert d.state=='ADVANCE' and d.linear>0

def test_removed_front_values_do_not_act_as_observations():
 for value in [float('nan'),.01,4.]:
  d=decide(AvoidancePolicy(),analyze_depth(scene()),ranges(front=value))
  assert d.state=='ADVANCE'
